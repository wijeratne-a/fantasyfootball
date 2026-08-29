"""Historical snake-draft evaluation: DraftScore vs ADP-only at the same slot."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from itertools import product

import numpy as np
import pandas as pd

from ppr_engine.archetypes import tag_archetypes, tag_breakout_scores, tag_qb_tiers, tprr_median_by_pos, yprr_median_by_pos
from ppr_engine.availability import e_games_leave_one_year, p_plays_leave_one_year
from ppr_engine.config import (
    BACKTEST_SEASONS,
    DRAFT_BANDS,
    LEAGUE_TEAMS,
    MIN_GAMES,
    SKILL_POSITIONS,
    SUPPORTED_LEAGUE_SIZES,
)
from ppr_engine.draft_sim import board_to_players, simulate_snake
from ppr_engine.experiment_manifest import manifest_markdown, shipped_draft_manifest
from ppr_engine.ingest import load_table
from ppr_engine.league import normalize_league, replacement_ranks
from ppr_engine.lineup_ev import replacement_ppg, team_bye_table
from ppr_engine.market import eligible_history, p_market_leave_one_year
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.points import attach_e_ppg_z, e_ppg_leave_one_year, e_ppg_metrics
from ppr_engine.scoring_spec import assert_locked_scoring

GRID_EARLY_ALPHA = (0.7, 0.8, 0.9)
GRID_LATE_BETA = (0.5, 0.7, 0.9)
GRID_LATE_GAMMA = (0.2, 0.3, 0.4)

PREV_METRICS = {
    "engine_elite": 7.18,
    "adp_elite": 7.02,
    "engine_lw": 1.70,
    "adp_lw": 1.23,
    "engine_ppg": 181.0,
    "adp_ppg": 177.0,
}


def run_draft_backtest(
    matrix: pd.DataFrame | None = None,
    preds: pd.DataFrame | None = None,
    *,
    n_teams: int = LEAGUE_TEAMS,
    run_grid: bool = False,
) -> dict:
    ensure_dirs()
    assert_locked_scoring(where="draft_backtest")
    n_teams = normalize_league(n_teams)
    df = matrix if matrix is not None else load_table("feature_matrix")
    if preds is None:
        path = OUTPUT_DIR / "backtest_predictions.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run: uv run ppr-engine backtest")
        preds = pd.read_csv(path)
    hist = eligible_history(df)
    try:
        sched = load_table("schedules")
        byes = team_bye_table(sched)
    except FileNotFoundError:
        byes = pd.DataFrame()
    boards = _year_boards(df, preds, hist, byes)
    ep_hold = pd.concat(boards.values(), ignore_index=True) if boards else pd.DataFrame()
    ep_metrics = e_ppg_metrics(ep_hold)

    heuristic = _eval_all_slots(boards, weights=None, n_teams=n_teams, hist=hist)
    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "window": list(BACKTEST_SEASONS),
        "n_teams": n_teams,
        "replacement_ranks": replacement_ranks(n_teams),
        "method": (
            f"Per season, {n_teams}-team 15-round snake. Opponents always take lowest remaining ADP. "
            "Engine slot uses DraftScore + remaining-slot VORP (bye-cluster penalty) in a "
            "round-capped ADP window (r1–3: pick+8, no deep reaches; r4–7: pick+12 and "
            "mispricing≥0.15 with P_model≥0.40; r8+: pick+16 with the same reach bar; "
            "turn slots 6–8 use pick+12 late slack and mispricing≥0.20). "
            "Rounds 4–6 hard-skip a 3rd RB until 2 WR are on the roster. "
            "Second QB/TE locked until 2RB/2WR/1TE/2FLEX are filled; QB backup haircut "
            "stays ×0.15 through round 15 (SUPERFLEX=False). P_model is walk-forward spec A (frozen); "
            "P_market is leave-one-year-out smooth elite rate vs positional ADP rank; "
            "P_plays / E[games] is a separate availability model (injury weeks when present). "
            "health_factor is a ≤1 discount vs ADP-rank typical availability. "
            "e_ppg is a walk-forward ridge on lagged role + prev_ppg (not inside spec A); "
            "DraftScore adds δ × z(e_ppg). VORP is last-year PPG × health (not e_ppg). "
            "Late reaches beyond the free window also need e_ppg ≥ replacement when present. "
            "Championship: 14-week H2H (circle method), top 4 by wins then PF, "
            "week-15 bracket semis and weeks 16–17 championship (configurable PLAYOFF_FORMAT_NAME)."
        ),
        "heuristic": heuristic,
        "experiment_manifest": shipped_draft_manifest(n_teams),
        "grid": None,
        "shipped_weights": "heuristic",
        "previous": PREV_METRICS,
        "e_ppg": ep_metrics,
        "approx_note": (
            "Sim pick objective is DraftScore + round-weighted VORP × slot-need "
            "(0.03 r1–6, 0.025 r7+), minus a bye-cluster haircut when 2+ drafted "
            "players at that position share a bye. VORP uses last-year PPG × health, not e_ppg. "
            "Full 17-week lineup search is the post-draft team metric; championship EV is "
            "14-week H2H then weeks 15–17 among the top half."
        ),
    }
    if run_grid:
        print("  searching α/β/γ grid on starter EV / PPG / league-winner (elites as a floor)", flush=True)
        grid = _grid_search(boards, n_teams=n_teams, hist=hist, adp_ref=heuristic["adp"])
        payload["grid"] = grid
        best = grid["best"]
        if best and _grid_beats(best["engine"], heuristic["engine"], heuristic["adp"]):
            payload["shipped_weights"] = "grid_best"
            payload["heuristic"] = _merge_grid(heuristic, best)
    json_path = OUTPUT_DIR / "draft_backtest.json"
    if n_teams != 8:
        json_path = OUTPUT_DIR / f"draft_backtest_{n_teams}.json"
    json_path.write_text(json.dumps(payload, indent=2, default=str))
    if n_teams == 8:
        write_volume_06(payload)
    print(f"  wrote {json_path}")
    h = payload["heuristic"]
    print(
        f"  elites/team: engine {h['engine']['mean_elite']:.2f} vs ADP {h['adp']['mean_elite']:.2f} "
        f"(Δ {h['engine']['mean_elite'] - h['adp']['mean_elite']:+.2f})"
    )
    print(
        f"  starter EV: engine {h['engine'].get('mean_starter_ev')} vs ADP {h['adp'].get('mean_starter_ev')}"
    )
    print(
        f"  title rate: engine {h['engine'].get('mean_title_rate')} vs ADP {h['adp'].get('mean_title_rate')}"
    )
    print(
        f"  playoff rate: engine {h['engine'].get('mean_playoff_rate')} vs ADP {h['adp'].get('mean_playoff_rate')}"
    )
    if ep_metrics.get("n"):
        print(f"  e_ppg holdout RMSE {ep_metrics['rmse']:.2f} MAE {ep_metrics['mae']:.2f} (n={ep_metrics['n']})")
    return payload


def _merge_grid(heuristic: dict, best: dict) -> dict:
    merged_slots = {}
    for slot, orig in heuristic["by_slot"].items():
        merged_slots[slot] = {
            "engine": best["by_slot"][slot]["engine"],
            "adp": orig["adp"],
        }
    merged_years = []
    for ye, yh in zip(best["by_year"], heuristic["by_year"]):
        merged_years.append({"season": ye["season"], "engine": ye["engine"], "adp": yh["adp"]})
    return {
        "engine": best["engine"],
        "adp": heuristic["adp"],
        "delta_elite": best["engine"]["mean_elite"] - heuristic["adp"]["mean_elite"],
        "delta_league_winner": best["engine"]["mean_league_winner"] - heuristic["adp"]["mean_league_winner"],
        "delta_ppg_sum": best["engine"]["mean_ppg_sum"] - heuristic["adp"]["mean_ppg_sum"],
        "delta_starter_ev": (best["engine"].get("mean_starter_ev") or 0)
        - (heuristic["adp"].get("mean_starter_ev") or 0),
        "delta_title_rate": (best["engine"].get("mean_title_rate") or 0)
        - (heuristic["adp"].get("mean_title_rate") or 0),
        "delta_playoff_rate": (best["engine"].get("mean_playoff_rate") or 0)
        - (heuristic["adp"].get("mean_playoff_rate") or 0),
        "delta_rs_win_pct": (best["engine"].get("mean_rs_win_pct") or 0)
        - (heuristic["adp"].get("mean_rs_win_pct") or 0),
        "by_slot": merged_slots,
        "by_year": merged_years,
        "weights": best["weights"],
    }


def _year_boards(
    matrix: pd.DataFrame,
    preds: pd.DataFrame,
    hist: pd.DataFrame,
    byes: pd.DataFrame,
) -> dict[int, pd.DataFrame]:
    keep_pred = [c for c in ["player_id", "season", "p_elite_a", "flag_5_of_5"] if c in preds.columns]
    pr = preds[keep_pred].copy()
    pr["season"] = pd.to_numeric(pr["season"], errors="coerce")
    feat_cols = [
        c
        for c in [
            "season",
            "player_id",
            "player_name",
            "pos",
            "team",
            "adp",
            "elite",
            "league_winner",
            "ppg",
            "games",
            "prev_ppg",
            "prev_games",
            "years_exp",
            "prev_years_exp",
            "year_2_or_3",
            "career_year",
            "prev_rush_yards",
            "prev_rushing_qb_400",
            "prev_target_share",
            "prev_yprr",
            "prev_backfield_touch_share",
            "prev_offense_snap_pct",
            "prev_route_participation",
            "prev_air_yards_share",
            "prev_sum_targets",
            "prev_sum_carries",
            "prev_sum_receptions",
            "prev_inside5_carry_share",
            "prev_sum_passing_attempts",
            "prev_xfp_per_game",
            "prev_tprr",
            "prev_injury_out_weeks",
            "next_man_target",
            "next_man_touch",
            "vacated_target_share",
            "thin_wr_room",
            "short_sample",
        ]
        if c in matrix.columns
    ]
    boards = {}
    seasons = pd.to_numeric(matrix["season"], errors="coerce")
    for year in BACKTEST_SEASONS:
        pool = matrix[(seasons == year) & matrix["pos"].isin(SKILL_POSITIONS)].copy()
        pool = pool[pd.to_numeric(pool["adp"], errors="coerce").notna()]
        if pool.empty:
            continue
        pool = pool[feat_cols].copy()
        pool = pool.merge(pr[pr["season"] == year].drop(columns=["season"]), on="player_id", how="left")
        pool["name"] = pool["player_name"]
        pool["p_market"] = p_market_leave_one_year(pool, hist)
        pool["p_model"] = pd.to_numeric(pool.get("p_elite_a"), errors="coerce")
        pool["p_model"] = pool["p_model"].fillna(pool["p_market"])
        p_plays, hf = p_plays_leave_one_year(pool, matrix)
        pool["p_plays"] = p_plays
        pool["health_factor"] = hf
        pool["e_games"] = e_games_leave_one_year(pool, matrix)
        pool["e_ppg"] = e_ppg_leave_one_year(pool, matrix)
        pool["e_ppg_z"] = attach_e_ppg_z(pool)
        e_ppg = pd.to_numeric(pool["e_ppg"], errors="coerce")
        prev_ppg = pd.to_numeric(pool.get("prev_ppg"), errors="coerce")
        pool["exp_ppg"] = prev_ppg.fillna(0) * pool["health_factor"].fillna(1.0)
        pool["e_points"] = e_ppg.fillna(0) * pd.to_numeric(pool["e_games"], errors="coerce").fillna(0)
        pool["mispricing"] = pool["p_model"] - pool["p_market"]
        pool["archetype"] = tag_archetypes(pool)
        pool["qb_tier"] = tag_qb_tiers(pool)
        pool["checklist_badge"] = pool.get("flag_5_of_5", pd.Series(False, index=pool.index)).fillna(False).astype(bool)
        med = yprr_median_by_pos(pool)
        tmed = tprr_median_by_pos(pool)
        pool["breakout_score_wr"] = tag_breakout_scores(pool, yprr_medians=med, tprr_medians=tmed)
        pool["elite"] = pool["elite"].fillna(False).astype(bool)
        if "league_winner" in pool.columns:
            pool["league_winner"] = pool["league_winner"].fillna(False).astype(bool)
        else:
            pool["league_winner"] = False
        if byes is not None and not byes.empty and "team" in pool.columns:
            yb = byes[pd.to_numeric(byes["season"], errors="coerce") == year][["team", "bye"]]
            pool = pool.merge(yb, on="team", how="left")
        else:
            pool["bye"] = np.nan
        boards[int(year)] = pool
    return boards


def _summarize(rows: list[dict]) -> dict:
    if not rows:
        return {
            "n": 0,
            "mean_elite": None,
            "mean_league_winner": None,
            "mean_ppg_sum": None,
            "mean_starter_ev": None,
            "mean_title_rate": None,
            "mean_playoff_rate": None,
            "mean_rs_win_pct": None,
        }
    return {
        "n": len(rows),
        "mean_elite": float(np.mean([r["n_elite"] for r in rows])),
        "mean_league_winner": float(np.mean([r["n_league_winner"] for r in rows])),
        "mean_ppg_sum": float(np.mean([r["ppg_sum_eligible"] for r in rows])),
        "mean_starter_ev": float(np.mean([r.get("starter_ev") or 0.0 for r in rows])),
        "mean_title_rate": float(np.mean([1.0 if r.get("won_title") else 0.0 for r in rows])),
        "mean_playoff_rate": float(np.mean([1.0 if r.get("made_playoffs") else 0.0 for r in rows])),
        "mean_rs_win_pct": float(np.mean([r.get("rs_win_pct") or 0.0 for r in rows])),
        "total_elite": int(sum(r["n_elite"] for r in rows)),
        "total_league_winner": int(sum(r["n_league_winner"] for r in rows)),
        "total_titles": int(sum(1 for r in rows if r.get("won_title"))),
        "total_playoffs": int(sum(1 for r in rows if r.get("made_playoffs"))),
    }


def _eval_all_slots(
    boards: dict[int, pd.DataFrame],
    weights: dict | None,
    *,
    n_teams: int = LEAGUE_TEAMS,
    hist: pd.DataFrame | None = None,
    run_adp: bool = True,
) -> dict:
    n_teams = normalize_league(n_teams)
    eng_rows = []
    adp_rows = []
    by_year = []
    by_slot: dict[int, dict] = {s: {"engine": [], "adp": []} for s in range(1, n_teams + 1)}
    hist_s = pd.to_numeric(hist["season"], errors="coerce") if hist is not None and not hist.empty else None
    for year, board in boards.items():
        med = yprr_median_by_pos(board)
        players = board_to_players(board)
        train = hist[hist_s < year] if hist_s is not None else board
        repl = replacement_ppg(train if train is not None and len(train) else board, n_teams)
        ye, ya = [], []
        for slot in range(1, n_teams + 1):
            eng = simulate_snake(
                slot=slot,
                picker="engine",
                yprr_medians=med,
                weights=weights,
                players=players,
                n_teams=n_teams,
                repl=repl,
            )
            eng.pop("rosters", None)
            eng.pop("picks", None)
            eng["season"] = year
            eng_rows.append(eng)
            ye.append(eng)
            by_slot[slot]["engine"].append(eng)
            if run_adp:
                adp = simulate_snake(
                    slot=slot, picker="adp", yprr_medians=med, players=players, n_teams=n_teams, repl=repl
                )
                adp.pop("rosters", None)
                adp.pop("picks", None)
                adp["season"] = year
                adp_rows.append(adp)
                ya.append(adp)
                by_slot[slot]["adp"].append(adp)
        by_year.append(
            {
                "season": year,
                "engine": _summarize(ye),
                "adp": _summarize(ya) if run_adp else None,
            }
        )
    slot_out = {}
    for slot, d in by_slot.items():
        slot_out[str(slot)] = {
            "engine": _summarize(d["engine"]),
            "adp": _summarize(d["adp"]) if run_adp else None,
        }
    e = _summarize(eng_rows)
    a = (
        _summarize(adp_rows)
        if run_adp
        else {"mean_elite": None, "mean_league_winner": None, "mean_ppg_sum": None, "mean_starter_ev": None,
              "mean_title_rate": None, "mean_playoff_rate": None, "mean_rs_win_pct": None}
    )
    return {
        "engine": e,
        "adp": a,
        "delta_elite": (e["mean_elite"] - a["mean_elite"])
        if e["mean_elite"] is not None and a.get("mean_elite") is not None
        else None,
        "delta_league_winner": (e["mean_league_winner"] - a["mean_league_winner"])
        if e["mean_league_winner"] is not None and a.get("mean_league_winner") is not None
        else None,
        "delta_ppg_sum": (e["mean_ppg_sum"] - a["mean_ppg_sum"])
        if e["mean_ppg_sum"] is not None and a.get("mean_ppg_sum") is not None
        else None,
        "delta_starter_ev": (e["mean_starter_ev"] - a["mean_starter_ev"])
        if e.get("mean_starter_ev") is not None and a.get("mean_starter_ev") is not None
        else None,
        "delta_title_rate": (e.get("mean_title_rate") - a.get("mean_title_rate"))
        if e.get("mean_title_rate") is not None and a.get("mean_title_rate") is not None
        else None,
        "delta_playoff_rate": (e.get("mean_playoff_rate") - a.get("mean_playoff_rate"))
        if e.get("mean_playoff_rate") is not None and a.get("mean_playoff_rate") is not None
        else None,
        "delta_rs_win_pct": (e.get("mean_rs_win_pct") - a.get("mean_rs_win_pct"))
        if e.get("mean_rs_win_pct") is not None and a.get("mean_rs_win_pct") is not None
        else None,
        "by_slot": slot_out,
        "by_year": by_year,
    }


def _composite(eng: dict) -> float:
    """Primary grid objective: title rate, then playoff rate, then RS win%."""
    title = float(eng.get("mean_title_rate") or 0.0)
    po = float(eng.get("mean_playoff_rate") or 0.0)
    wp = float(eng.get("mean_rs_win_pct") or 0.0)
    return title + 0.5 * po + 0.01 * wp


def _grid_beats(cand: dict, heuristic: dict, adp: dict) -> bool:
    adp_el = float(adp.get("mean_elite") or 0.0)
    adp_lw = float(adp.get("mean_league_winner") or 0.0)
    elite = float(cand.get("mean_elite") or 0.0)
    lw = float(cand.get("mean_league_winner") or 0.0)
    if elite < adp_el - 0.50:
        return False
    if lw < adp_lw - 0.05:
        return False
    return _composite(cand) > _composite(heuristic)


def _grid_search(
    boards: dict[int, pd.DataFrame],
    n_teams: int,
    hist: pd.DataFrame | None,
    adp_ref: dict | None = None,
) -> dict:
    cells = []
    best = None
    best_obj = -1e18
    adp_el = float((adp_ref or {}).get("mean_elite") or 0.0)
    adp_lw = float((adp_ref or {}).get("mean_league_winner") or 0.0)
    for a, b, g in product(GRID_EARLY_ALPHA, GRID_LATE_BETA, GRID_LATE_GAMMA):
        weights = {
            "r1_3": {
                "alpha": a,
                "beta": DRAFT_BANDS["r1_3"]["beta"],
                "gamma": DRAFT_BANDS["r1_3"]["gamma"],
                "delta": DRAFT_BANDS["r1_3"].get("delta", 0.0),
                "pos_weight": DRAFT_BANDS["r1_3"]["pos_weight"],
            },
            "r4_6": dict(DRAFT_BANDS["r4_6"]),
            "r7_plus": {
                "alpha": DRAFT_BANDS["r7_plus"]["alpha"],
                "beta": b,
                "gamma": g,
                "delta": DRAFT_BANDS["r7_plus"].get("delta", 0.0),
                "pos_weight": DRAFT_BANDS["r7_plus"]["pos_weight"],
            },
        }
        scored = _eval_all_slots(boards, weights=weights, run_adp=False, n_teams=n_teams, hist=hist)
        eng = scored["engine"]
        elite = eng["mean_elite"] or 0.0
        lw = eng["mean_league_winner"] or 0.0
        obj = _composite(eng)
        if elite < adp_el - 0.50:
            obj -= 5.0
        if lw < adp_lw - 0.05:
            obj -= 3.0
        cell = {
            "early_alpha": a,
            "late_beta": b,
            "late_gamma": g,
            "engine": eng,
            "adp": scored["adp"],
            "by_slot": scored["by_slot"],
            "by_year": scored["by_year"],
            "weights": {"r1_3": {"alpha": a}, "r7_plus": {"beta": b, "gamma": g}},
            "objective": obj,
        }
        cells.append(
            {
                "early_alpha": a,
                "late_beta": b,
                "late_gamma": g,
                "mean_elite": eng["mean_elite"],
                "mean_league_winner": eng["mean_league_winner"],
                "mean_starter_ev": eng.get("mean_starter_ev"),
                "mean_ppg_sum": eng.get("mean_ppg_sum"),
                "mean_title_rate": eng.get("mean_title_rate"),
                "mean_playoff_rate": eng.get("mean_playoff_rate"),
                "mean_rs_win_pct": eng.get("mean_rs_win_pct"),
                "objective": obj,
            }
        )
        if obj > best_obj:
            best_obj = obj
            best = cell
    return {"n_cells": len(cells), "cells": cells, "best": best, "objective": "title_rate + 0.5*playoff_rate + 0.01*rs_win_pct"}


def write_volume_06(payload: dict) -> None:
    h = payload["heuristic"]
    e, a = h["engine"], h["adp"]
    prev = payload.get("previous") or PREV_METRICS
    n_teams = payload.get("n_teams", 8)
    lines = [
        "# Volume 6 — DraftScore snake-draft backtest",
        "",
        f"*Generated {payload['generated_utc']} · window {payload['window'][0]}–{payload['window'][-1]} · "
        f"{n_teams}-team snake · shipped weights: `{payload.get('shipped_weights')}`*",
        "",
        *manifest_markdown(payload.get("experiment_manifest")),
        payload["method"],
        "",
        "## What changed in this upgrade",
        "",
        "Spec A (P(elite | role / sample)) is frozen. All of the following live in DraftScore / sim / market:",
        "",
        "1. **Reaches.** Early rounds only consider ADP ≤ pick+8 (no deep mispricing snipes). "
        "Mid (4–7) caps ADP at pick+12; late (8+) at pick+16 (turn slots 6–8: pick+12). Mid/late reaches still need "
        "mispricing ≥ 0.15 (turn: 0.20) **and** P_model ≥ 0.40. Late names beyond the free window "
        "also need e_ppg ≥ replacement when e_ppg is present.",
        "2. **Starve extra QB/TE; force WR/FLEX.** ×0.15 QB penalty through round 15 (`SUPERFLEX=False`). "
        "Second QB and second TE are locked until 2 RB / 2 WR / 1 TE / 2 FLEX are filled "
        "(dual-threat bonus cannot override). Rounds 4–6 **hard-skip** a 3rd RB until 2 WR are rostered. "
        "Zero-WR hunger is stronger than zero-RB; extra RBs 4–6 deep are penalized in rounds 7–8 while WR is thin. "
        "Early QB unless generational dual-threat **and** value; early TE only in the McBride/Kelce P_model tier.",
        "3. **Weekly starting-lineup EV (bye-aware).** Backtest team score is the mean of "
        "weeks 1–17 best 1QB/2RB/2WR/1TE/2FLEX among non-bye players (realized PPG). "
        "Missing bye → treated as no-bye. "
        f"{payload.get('approx_note', '')}",
        "4. **Smooth P_market.** Leave-one-year-out local elite rate vs positional ADP rank, "
        "shrunk toward the position mean, then isotonic-decreasing. WR1 and WR12 no longer "
        "share a 0.89 step; late WRs are not +0.5 mispriced by construction.",
        "5. **P_plays + E[games].** Separate P(games ≥ 8) and E[games] from prior games × experience × position, "
        "with a lagged Out/IR-week multiplier when injuries are ingested. "
        "DraftScore uses `p_model * health_factor` vs unadjusted P_market, with "
        "`health_factor ≤ 1` vs ADP-rank typical availability (penalize injury-prone, "
        "do not invent breakouts). `p_plays`, `e_games`, and `e_points` are on the board.",
        "6. **e_ppg (value layer).** Walk-forward ridge on lagged role + prev_ppg + career year. "
        "Not inside spec A. DraftScore adds δ × within-position z(e_ppg). "
        "VORP / lineup EV use last-year PPG × health; VORP mix is 0.03 in rounds 1–6 and 0.025 later.",
        "7. **WR breakout + QB tiers.** Year-2/3 WR gate is unchanged (share ≥18% or YPRR ≥ median). "
        "`breakout_score_wr` (vacated targets, thin room, TPRR/YPRR, next-man) applies in rounds 4–8 only. "
        "`qb_tier` 1 = dual-threat, 2 = high-volume pocket (take from round 5 if not overpriced), 3 = rest.",
        "8. **Slot profiles + championship EV.** Early slots (1–5) keep shipped bands (r1–3 α=0.7, r7+ β=0.5 γ=0.3). "
        "Turn slots (6–8) are chalkier (r1–3 α=0.85, r7+ β=0.35 γ=0.15). "
        "Primary backtest metric is title rate + 0.5×playoff rate + 0.01×RS win% "
        "(elites ≥ ADP−0.5 and league-winners ≥ ADP−0.05 as floors). "
        "H2H is 14 games; playoff field is n_teams//2; title is weeks 15–17 among qualifiers.",
        "",
        "League size (6/8/10) changes replacement ranks, PosWeight scarcity, and hunger timing. "
        f"This volume is the {n_teams}-team run. Replacement ranks: `{payload.get('replacement_ranks')}`.",
        "",
        "## Engine vs ADP-only (same slot, ADP-greedy opponents)",
        "",
        "| Picker | Mean elites / team | Mean league-winners / team | Mean PPG sum (≥8 GP) | Mean weekly starter EV |",
        "|---|---:|---:|---:|---:|",
        f"| DraftScore | {_n(e.get('mean_elite'))} | {_n(e.get('mean_league_winner'))} | {_n(e.get('mean_ppg_sum'), 1)} | {_n(e.get('mean_starter_ev'), 1)} |",
        f"| ADP-only | {_n(a.get('mean_elite'))} | {_n(a.get('mean_league_winner'))} | {_n(a.get('mean_ppg_sum'), 1)} | {_n(a.get('mean_starter_ev'), 1)} |",
        f"| Δ | {_n(h.get('delta_elite'), 2, signed=True)} | {_n(h.get('delta_league_winner'), 2, signed=True)} | {_n(h.get('delta_ppg_sum'), 1, signed=True)} | {_n(h.get('delta_starter_ev'), 1, signed=True)} |",
        "",
        f"Totals across {e.get('n', 0)} team-seasons (15 years × {n_teams} slots): "
        f"engine {e.get('total_elite')} elites / {e.get('total_league_winner')} league-winners; "
        f"ADP {a.get('total_elite')} elites / {a.get('total_league_winner')} league-winners.",
        "",
        "| Picker | Title rate | Playoff rate | RS win% | Mean weekly starter EV |",
        "|---|---:|---:|---:|---:|",
        f"| DraftScore | {_n(e.get('mean_title_rate'))} | {_n(e.get('mean_playoff_rate'))} | {_n(e.get('mean_rs_win_pct'))} | {_n(e.get('mean_starter_ev'), 1)} |",
        f"| ADP-only | {_n(a.get('mean_title_rate'))} | {_n(a.get('mean_playoff_rate'))} | {_n(a.get('mean_rs_win_pct'))} | {_n(a.get('mean_starter_ev'), 1)} |",
        f"| Δ | {_n(h.get('delta_title_rate'), 2, signed=True)} | {_n(h.get('delta_playoff_rate'), 2, signed=True)} | {_n(h.get('delta_rs_win_pct'), 2, signed=True)} | {_n(h.get('delta_starter_ev'), 1, signed=True)} |",
        "",
        f"Titles / playoffs across {e.get('n', 0)} team-seasons: "
        f"engine {e.get('total_titles')} titles / {e.get('total_playoffs')} playoffs; "
        f"ADP {a.get('total_titles')} titles / {a.get('total_playoffs')} playoffs.",
        "",
        (
            f"e_ppg holdout RMSE {_n((payload.get('e_ppg') or {}).get('rmse'))} / "
            f"MAE {_n((payload.get('e_ppg') or {}).get('mae'))} "
            f"(n={(payload.get('e_ppg') or {}).get('n', 0)} eligible). "
            "Judge e_ppg on RMSE/MAE and snake starter EV, not top-N vs ADP."
        ),
        "",
        "## Vs previous engine (pre-upgrade, 8-team)",
        "",
        "| Metric | Previous engine | Previous ADP | New engine | New ADP |",
        "|---|---:|---:|---:|---:|",
        f"| Elites / team | {prev['engine_elite']:.2f} | {prev['adp_elite']:.2f} | {_n(e.get('mean_elite'))} | {_n(a.get('mean_elite'))} |",
        f"| League-winners / team | {prev['engine_lw']:.2f} | {prev['adp_lw']:.2f} | {_n(e.get('mean_league_winner'))} | {_n(a.get('mean_league_winner'))} |",
        f"| PPG sum | {prev['engine_ppg']:.1f} | {prev['adp_ppg']:.1f} | {_n(e.get('mean_ppg_sum'), 1)} | {_n(a.get('mean_ppg_sum'), 1)} |",
        "",
        "Success is **championship EV vs ADP** (title / playoff / RS win%) with elite and league-winner floors, "
        "and a 2026 queue that looks like a real PPR team (WR2 before a 3rd RB in rounds 4–6). "
        "Spec A is not retuned to chase elites. Starter EV / elites / LW / PPG stay as diagnostics.",
        "",
        "## By draft slot",
        "",
        "| Slot | Engine elites | ADP elites | Δ elites | Engine LW | ADP LW | Engine starter EV | ADP starter EV |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for slot in range(1, n_teams + 1):
        d = h["by_slot"][str(slot)]
        de = (d["engine"]["mean_elite"] or 0) - (d["adp"]["mean_elite"] or 0)
        lines.append(
            f"| {slot} | {_n(d['engine']['mean_elite'])} | {_n(d['adp']['mean_elite'])} | "
            f"{_n(de, 2, signed=True)} | {_n(d['engine']['mean_league_winner'])} | {_n(d['adp']['mean_league_winner'])} | "
            f"{_n(d['engine'].get('mean_starter_ev'), 1)} | {_n(d['adp'].get('mean_starter_ev'), 1)} |"
        )
    lines += [
        "",
        "## Championship EV by draft slot",
        "",
        "Regular season: 14 H2H games (circle method, each opponent twice in 8-team). "
        f"Playoffs: top {n_teams // 2} by wins then points-for; title = highest weeks 15–17 starter points among qualifiers.",
        "",
        "| Slot | Profile | Engine title% | ADP title% | Δ title | Engine playoff% | ADP playoff% | Engine RS win% | ADP RS win% | Engine starter EV | ADP starter EV |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    title_lines = []
    for slot in range(1, n_teams + 1):
        d = h["by_slot"][str(slot)]
        prof = "turn" if slot >= max(2, n_teams - 2) else "early"
        dt = (d["engine"].get("mean_title_rate") or 0) - (d["adp"].get("mean_title_rate") or 0)
        lines.append(
            f"| {slot} | {prof} | {_n(d['engine'].get('mean_title_rate'))} | {_n(d['adp'].get('mean_title_rate'))} | "
            f"{_n(dt, 2, signed=True)} | {_n(d['engine'].get('mean_playoff_rate'))} | {_n(d['adp'].get('mean_playoff_rate'))} | "
            f"{_n(d['engine'].get('mean_rs_win_pct'))} | {_n(d['adp'].get('mean_rs_win_pct'))} | "
            f"{_n(d['engine'].get('mean_starter_ev'), 1)} | {_n(d['adp'].get('mean_starter_ev'), 1)} |"
        )
        title_lines.append(
            f"slot {slot} engine {_n(d['engine'].get('mean_title_rate'))} vs ADP {_n(d['adp'].get('mean_title_rate'))}"
        )
    lines += [
        "",
        "For this slot, engine vs ADP title rate: " + "; ".join(title_lines) + ".",
        "",
        "## By holdout year",
        "",
        "| Year | Engine elites | ADP elites | Δ | Engine starter EV | ADP starter EV |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in h.get("by_year") or []:
        de = (row["engine"]["mean_elite"] or 0) - (row["adp"]["mean_elite"] or 0)
        lines.append(
            f"| {row['season']} | {_n(row['engine']['mean_elite'])} | {_n(row['adp']['mean_elite'])} | {_n(de, 2, signed=True)} | "
            f"{_n(row['engine'].get('mean_starter_ev'), 1)} | {_n(row['adp'].get('mean_starter_ev'), 1)} |"
        )
    if payload.get("grid"):
        g = payload["grid"]
        b = g.get("best") or {}
        lines += [
            "",
            "## Weight grid (title / playoff / RS win%)",
            "",
            f"Searched {g.get('n_cells')} cells: early α ∈ {list(GRID_EARLY_ALPHA)}, "
            f"late β ∈ {list(GRID_LATE_BETA)}, late γ ∈ {list(GRID_LATE_GAMMA)}. "
            f"Objective: `{g.get('objective')}`. Elites ≥ ADP−0.5 and LW ≥ ADP−0.05 as floors.",
            "",
        ]
        if b:
            lines.append(
                f"Best cell: early α={b.get('early_alpha')}, late β={b.get('late_beta')}, "
                f"late γ={b.get('late_gamma')} → mean elites {_n((b.get('engine') or {}).get('mean_elite'))}."
            )
    else:
        lines += [
            "",
            "## Weight grid",
            "",
            "Skipped (slot profiles shipped; no 27-cell grid unless `--grid`). "
            "Re-run with `uv run ppr-engine draft-backtest --grid` to search early-α / late-β / late-γ "
            "on title_rate + 0.5×playoff_rate + 0.01×RS win% (elites / league-winners as floors vs ADP).",
            "",
        ]
    qpath = OUTPUT_DIR / "queue_2026.csv"
    if qpath.exists():
        q = pd.read_csv(qpath)
        lines += [
            "",
            "## 2026 slot-1 queue (8-team)",
            "",
            "| Rd | Pick | Player | Pos | ADP |",
            "|---:|---:|---|---|---:|",
        ]
        for _, row in q.iterrows():
            lines.append(
                f"| {int(row['round'])} | {int(row['overall_pick'])} | {row['name']} | "
                f"{row['pos']} | {float(row['adp']):.1f} |"
            )
        lines.append("")
    lines += [
        "",
        "## 2026 usage",
        "",
        "Boards: `output/board_2026.csv` (8-team default) and `output/board_2026_{6,8,10}.csv`. "
        "Queues: `output/queue_2026.csv` and `output/queue_2026_{6,8,10}.csv`. "
        "Columns include `p_model`, `p_market`, `mispricing`, `p_plays`, `e_ppg`, `e_games`, "
        "`e_points`, `archetype`, `qb_tier`, `breakout_score_wr`, band DraftScores. "
        "Re-run `uv run ppr-engine apply-2026 --slot N --league 6|8|10` (uses the slot profile: early 1–5, turn 6–8).",
        "",
        "Interactive board (6/8/10 toggle): open the Cursor Canvas "
        "`ppr-draft-board.canvas.tsx` beside chat.",
        "",
        "Spec A P(elite) calibration is unchanged; see Volume 5 and `reports/audit.md`.",
        "",
    ]
    path = REPORTS_DIR / "volume_06_draft_score.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"  wrote {path}")
    _ = SUPPORTED_LEAGUE_SIZES


def _n(x, digits: int = 2, signed: bool = False) -> str:
    if x is None:
        return "—"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(float(x))
