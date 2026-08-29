"""Championship MC with swapped e_ppg only. Research-only. Does not change DraftScore."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ppr_engine.archetypes import yprr_median_by_pos
from ppr_engine.championship import bootstrap_mean_diff, evaluate_slot, get_playoff_format
from ppr_engine.championship_audit import KIND_SEED, _mc_for_slot, _strip, _sum_mc
from ppr_engine.config import (
    BACKTEST_SEASONS,
    CHAMPIONSHIP_SEED,
    LEAGUE_TEAMS,
    MC_DRAWS,
    MC_DRAWS_FAST,
    MC_OPPONENT_REPLICATES,
    PLAYOFF_FORMAT_NAME,
    SKILL_POSITIONS,
    profile_for_slot,
)
from ppr_engine.draft_backtest import _year_boards
from ppr_engine.draft_sim import board_to_players, simulate_snake
from ppr_engine.ingest import load_table
from ppr_engine.league import normalize_league
from ppr_engine.lineup_ev import replacement_ppg, team_bye_table
from ppr_engine.market import eligible_history
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.points import attach_e_ppg_z
from ppr_engine.projection_baseline import MODEL_VERSION as BASELINE_VERSION, shrink_prior_ppg
from ppr_engine.projection_v2 import MODEL_VERSION as V2_VERSION, walkforward
from ppr_engine.scoring_spec import assert_locked_scoring, scoring_hash

MODEL_VERSION = "projection_championship_2026.08.25_research"
FROZEN_COLS = ("adp", "p_model", "p_market", "mispricing", "health_factor", "p_plays", "e_games")
ENGINE_VARIANTS = ("production", "baseline", "v2")
ROBUST_OPPONENTS = ("human", "market", "adversarial")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def swap_e_ppg(board: pd.DataFrame, new_e_ppg: pd.Series) -> pd.DataFrame:
    """Replace e_ppg (and derived z / e_points). Keep Spec A, ADP, windows untouched."""
    out = board.copy()
    old = pd.to_numeric(out.get("e_ppg"), errors="coerce")
    new = pd.to_numeric(new_e_ppg, errors="coerce").reindex(out.index)
    out["e_ppg"] = new.where(new.notna(), old)
    out["e_ppg_z"] = attach_e_ppg_z(out)
    eg = pd.to_numeric(out.get("e_games"), errors="coerce")
    out["e_points"] = pd.to_numeric(out["e_ppg"], errors="coerce").fillna(0) * eg.fillna(0)
    return out


def frozen_cols_changed(before: pd.DataFrame, after: pd.DataFrame) -> list[str]:
    changed = []
    for col in FROZEN_COLS:
        if col not in before.columns or col not in after.columns:
            continue
        a = pd.to_numeric(before[col], errors="coerce")
        b = pd.to_numeric(after[col], errors="coerce")
        if not np.allclose(a.fillna(0), b.fillna(0), equal_nan=True, atol=1e-12):
            changed.append(col)
    return changed


def _reach_stats(picks: list[dict]) -> dict:
    ours = [p for p in picks or [] if p.get("overall_pick") is not None]
    n_reach = sum(1 for p in ours if p.get("is_reach"))
    adps = [float(p["adp"]) for p in ours if p.get("adp") is not None]
    return {
        "n_picks": len(ours),
        "n_reach": n_reach,
        "mean_pick_adp": float(np.mean(adps)) if adps else None,
        "names": tuple(str(p.get("name") or "") for p in ours),
    }


def _baseline_e_ppg(board: pd.DataFrame, train: pd.DataFrame) -> pd.Series:
    from ppr_engine.projection_baseline import prior_ppg_col

    pos_mean = {
        pos: float(prior_ppg_col(train)[train["pos"].eq(pos)].median())
        for pos in SKILL_POSITIONS
        if train["pos"].eq(pos).any()
    }
    return shrink_prior_ppg(board, pos_mean)


def _v2_lookup(oos: pd.DataFrame) -> dict[tuple[int, str], float]:
    out: dict[tuple[int, str], float] = {}
    if oos is None or oos.empty or "pred_v2_ppg" not in oos.columns:
        return out
    season = pd.to_numeric(oos["season"], errors="coerce")
    pid = oos["player_id"].astype(str)
    val = pd.to_numeric(oos["pred_v2_ppg"], errors="coerce")
    for s, p, v in zip(season, pid, val):
        if pd.isna(s) or pd.isna(v):
            continue
        out[(int(s), str(p))] = float(v)
    return out


def variant_boards(prod: dict[int, pd.DataFrame], hist: pd.DataFrame, v2_oos: pd.DataFrame) -> dict[str, dict[int, pd.DataFrame]]:
    """Walk-forward e_ppg swaps. Missing values keep production e_ppg (rookies)."""
    v2_map = _v2_lookup(v2_oos)
    hist_s = pd.to_numeric(hist["season"], errors="coerce")
    out: dict[str, dict[int, pd.DataFrame]] = {"production": prod, "baseline": {}, "v2": {}}
    for year, board in prod.items():
        train = hist[hist_s < year] if hist_s is not None else board
        base = _baseline_e_ppg(board, train if train is not None and len(train) else board)
        swapped_b = swap_e_ppg(board, base)
        broken = frozen_cols_changed(board, swapped_b)
        if broken:
            raise RuntimeError(f"baseline swap mutated frozen cols {broken} in {year}")
        out["baseline"][year] = swapped_b
        v2_series = pd.Series(
            [v2_map.get((int(year), str(pid))) for pid in board["player_id"].astype(str)],
            index=board.index,
            dtype=float,
        )
        swapped_v = swap_e_ppg(board, v2_series)
        broken = frozen_cols_changed(board, swapped_v)
        if broken:
            raise RuntimeError(f"v2 swap mutated frozen cols {broken} in {year}")
        out["v2"][year] = swapped_v
    return out


def _simulate_one(
    *,
    players: list[dict],
    med: dict,
    slot: int,
    picker: str,
    opponent: str,
    n_teams: int,
    repl: dict,
    snake_seed: int,
    mc_seed: int,
    n_draws: int,
    year: int,
) -> dict:
    sim = simulate_snake(
        slot=slot,
        picker=picker,
        yprr_medians=med,
        players=players,
        n_teams=n_teams,
        repl=repl,
        opponent=opponent,
        seed=snake_seed,
    )
    mc = _mc_for_slot(sim["rosters"], slot, n_draws=n_draws, seed=mc_seed)
    det = evaluate_slot(sim["rosters"], slot)
    row = _strip(sim)
    row.update(mc)
    row["season"] = year
    row["slot"] = slot
    row["picker"] = picker
    row["opponent"] = opponent
    row["det_won_title"] = det.get("won_title")
    row["det_made_playoffs"] = det.get("made_playoffs")
    reach = _reach_stats(sim.get("picks") or [])
    row["n_reach"] = reach["n_reach"]
    row["mean_pick_adp"] = reach["mean_pick_adp"]
    row["pick_names"] = "|".join(reach["names"])
    return row


def _run_adp_greedy(
    boards_by_variant: dict[str, dict[int, pd.DataFrame]],
    hist: pd.DataFrame,
    *,
    n_teams: int,
    n_draws: int,
    seed: int,
) -> dict[str, list[dict]]:
    """ADP picker once on production boards; engine picker on every e_ppg variant."""
    hist_s = pd.to_numeric(hist["season"], errors="coerce") if hist is not None and not hist.empty else None
    prod = boards_by_variant["production"]
    rows: dict[str, list[dict]] = {name: [] for name in ("adp", *ENGINE_VARIANTS)}
    years = sorted(prod)
    for year in years:
        board = prod[year]
        med = yprr_median_by_pos(board)
        adp_players = board_to_players(board)
        train = hist[hist_s < year] if hist_s is not None else board
        repl = replacement_ppg(train if train is not None and len(train) else board, n_teams)
        engine_players = {
            name: board_to_players(boards_by_variant[name][year]) for name in ENGINE_VARIANTS
        }
        for slot in range(1, n_teams + 1):
            rows["adp"].append(
                _simulate_one(
                    players=adp_players,
                    med=med,
                    slot=slot,
                    picker="adp",
                    opponent="adp",
                    n_teams=n_teams,
                    repl=repl,
                    snake_seed=seed,
                    mc_seed=seed + year * 17 + slot + 8000,
                    n_draws=n_draws,
                    year=year,
                )
            )
            for name in ENGINE_VARIANTS:
                rows[name].append(
                    _simulate_one(
                        players=engine_players[name],
                        med=med,
                        slot=slot,
                        picker="engine",
                        opponent="adp",
                        n_teams=n_teams,
                        repl=repl,
                        snake_seed=seed,
                        mc_seed=seed + year * 17 + slot,
                        n_draws=n_draws,
                        year=year,
                    )
                )
        print(f"    year {year} adp-greedy done", flush=True)
    return rows


def _run_opponents(
    boards_by_variant: dict[str, dict[int, pd.DataFrame]],
    hist: pd.DataFrame,
    *,
    n_teams: int,
    n_draws: int,
    seed: int,
) -> list[dict]:
    hist_s = pd.to_numeric(hist["season"], errors="coerce") if hist is not None and not hist.empty else None
    prod = boards_by_variant["production"]
    out: list[dict] = []
    for kind in ROBUST_OPPONENTS:
        reps = 1 if kind == "adversarial" else min(2, MC_OPPONENT_REPLICATES)
        print(f"    opponent={kind} reps={reps}", flush=True)
        for year, board in prod.items():
            med = yprr_median_by_pos(board)
            adp_players = board_to_players(board)
            train = hist[hist_s < year] if hist_s is not None else board
            repl = replacement_ppg(train if train is not None and len(train) else board, n_teams)
            engine_players = {
                name: board_to_players(boards_by_variant[name][year]) for name in ENGINE_VARIANTS
            }
            for slot in range(1, n_teams + 1):
                for rep in range(reps):
                    s0 = seed + year * 31 + slot * 7 + rep * 13 + KIND_SEED.get(kind, 9) * 100
                    out.append(
                        {
                            **_simulate_one(
                                players=adp_players,
                                med=med,
                                slot=slot,
                                picker="adp",
                                opponent=kind,
                                n_teams=n_teams,
                                repl=repl,
                                snake_seed=s0 + 1,
                                mc_seed=s0 + 4,
                                n_draws=n_draws,
                                year=year,
                            ),
                            "variant": "adp",
                            "rep": rep,
                        }
                    )
                    for name in ENGINE_VARIANTS:
                        out.append(
                            {
                                **_simulate_one(
                                    players=engine_players[name],
                                    med=med,
                                    slot=slot,
                                    picker="engine",
                                    opponent=kind,
                                    n_teams=n_teams,
                                    repl=repl,
                                    snake_seed=s0,
                                    mc_seed=s0 + 3,
                                    n_draws=n_draws,
                                    year=year,
                                ),
                                "variant": name,
                                "rep": rep,
                            }
                        )
    return out


def _year_means(rows: list[dict], key: str = "p_title") -> pd.Series:
    by: dict[int, list[float]] = {}
    for r in rows:
        by.setdefault(int(r["season"]), []).append(float(r.get(key) or 0.0))
    return pd.Series({y: float(np.mean(v)) for y, v in sorted(by.items())})


def _delta(a_rows: list[dict], b_rows: list[dict], rng: np.random.Generator) -> tuple[float, float, float]:
    a = _year_means(a_rows)
    b = _year_means(b_rows)
    years = sorted(set(a.index) & set(b.index))
    return bootstrap_mean_diff(a.loc[years].to_numpy(), b.loc[years].to_numpy(), rng)


def _slot_delta(a_rows: list[dict], b_rows: list[dict], slot: int, rng: np.random.Generator) -> tuple[float, float, float]:
    a = [r for r in a_rows if int(r["slot"]) == slot]
    b = [r for r in b_rows if int(r["slot"]) == slot]
    ya = np.array([float(r.get("p_title") or 0.0) for r in sorted(a, key=lambda x: x["season"])])
    yb = np.array([float(r.get("p_title") or 0.0) for r in sorted(b, key=lambda x: x["season"])])
    return bootstrap_mean_diff(ya, yb, rng)


def _pct_names_diff(a_rows: list[dict], b_rows: list[dict]) -> float:
    key = {(int(r["season"]), int(r["slot"])): r.get("pick_names") for r in a_rows}
    n = 0
    d = 0
    for r in b_rows:
        k = (int(r["season"]), int(r["slot"]))
        if k not in key:
            continue
        n += 1
        if key[k] != r.get("pick_names"):
            d += 1
    return float(d / n) if n else 0.0


def _summarize_main(
    rows: dict[str, list[dict]], rng: np.random.Generator, *, n_teams: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    adp = rows["adp"]
    summary = []
    slots = []
    for name in ENGINE_VARIANTS:
        eng = rows[name]
        s = _sum_mc(eng)
        a = _sum_mc(adp)
        d_adp, lo_adp, hi_adp = _delta(eng, adp, rng)
        d_prod = lo_prod = hi_prod = None
        if name != "production":
            d_prod, lo_prod, hi_prod = _delta(eng, rows["production"], rng)
        summary.append(
            {
                "variant": name,
                "n": s.get("n"),
                "p_title": s.get("mean_p_title"),
                "p_playoff": s.get("mean_p_playoff"),
                "starter_ev": s.get("mean_starter_ev"),
                "ppg_sum": s.get("mean_ppg_sum"),
                "mean_reaches": float(np.mean([r.get("n_reach") or 0 for r in eng])),
                "mean_pick_adp": float(np.nanmean([r.get("mean_pick_adp") for r in eng if r.get("mean_pick_adp") is not None])),
                "share_rosters_diff_from_production": 0.0 if name == "production" else _pct_names_diff(rows["production"], eng),
                "adp_p_title": a.get("mean_p_title"),
                "delta_vs_adp": d_adp,
                "delta_vs_adp_lo": lo_adp,
                "delta_vs_adp_hi": hi_adp,
                "delta_vs_production": d_prod,
                "delta_vs_production_lo": lo_prod,
                "delta_vs_production_hi": hi_prod,
                "ci_excludes_zero_vs_adp": bool(lo_adp > 0 or hi_adp < 0),
                "ci_excludes_zero_vs_production": bool(
                    d_prod is not None and (lo_prod > 0 or hi_prod < 0)
                ),
            }
        )
        for slot in range(1, n_teams + 1):
            se = _sum_mc([r for r in eng if int(r["slot"]) == slot])
            sa = _sum_mc([r for r in adp if int(r["slot"]) == slot])
            ds, ls, hs = _slot_delta(eng, adp, slot, rng)
            dp = lp = hp = None
            if name != "production":
                dp, lp, hp = _slot_delta(eng, rows["production"], slot, rng)
            slots.append(
                {
                    "variant": name,
                    "slot": slot,
                    "profile": profile_for_slot(slot, n_teams)["name"],
                    "p_title": se.get("mean_p_title"),
                    "adp_p_title": sa.get("mean_p_title"),
                    "delta_vs_adp": ds,
                    "delta_vs_adp_lo": ls,
                    "delta_vs_adp_hi": hs,
                    "delta_vs_production": dp,
                    "delta_vs_production_lo": lp,
                    "delta_vs_production_hi": hp,
                    "starter_ev": se.get("mean_starter_ev"),
                    "mean_reaches": float(
                        np.mean([r.get("n_reach") or 0 for r in eng if int(r["slot"]) == slot])
                    ),
                }
            )
    adp_sum = _sum_mc(adp)
    summary.append(
        {
            "variant": "adp",
            "n": adp_sum.get("n"),
            "p_title": adp_sum.get("mean_p_title"),
            "p_playoff": adp_sum.get("mean_p_playoff"),
            "starter_ev": adp_sum.get("mean_starter_ev"),
            "ppg_sum": adp_sum.get("mean_ppg_sum"),
            "mean_reaches": 0.0,
            "mean_pick_adp": float(
                np.nanmean([r.get("mean_pick_adp") for r in adp if r.get("mean_pick_adp") is not None])
            ),
            "share_rosters_diff_from_production": _pct_names_diff(rows["production"], adp),
            "adp_p_title": adp_sum.get("mean_p_title"),
            "delta_vs_adp": 0.0,
            "delta_vs_adp_lo": 0.0,
            "delta_vs_adp_hi": 0.0,
            "delta_vs_production": None,
            "delta_vs_production_lo": None,
            "delta_vs_production_hi": None,
            "ci_excludes_zero_vs_adp": False,
            "ci_excludes_zero_vs_production": False,
        }
    )
    return pd.DataFrame(summary), pd.DataFrame(slots)


def _summarize_opp(opp_rows: list[dict], rng: np.random.Generator) -> pd.DataFrame:
    if not opp_rows:
        return pd.DataFrame()
    rows = []
    for kind in ROBUST_OPPONENTS:
        adp = [r for r in opp_rows if r.get("variant") == "adp" and r.get("opponent") == kind]
        for name in ENGINE_VARIANTS:
            eng = [r for r in opp_rows if r.get("variant") == name and r.get("opponent") == kind]
            if not eng:
                continue
            s = _sum_mc(eng)
            a = _sum_mc(adp)
            d_adp, lo, hi = _delta(eng, adp, rng)
            d_prod = lo_p = hi_p = None
            if name != "production":
                prod = [r for r in opp_rows if r.get("variant") == "production" and r.get("opponent") == kind]
                d_prod, lo_p, hi_p = _delta(eng, prod, rng)
            rows.append(
                {
                    "opponent": kind,
                    "variant": name,
                    "n": s.get("n"),
                    "p_title": s.get("mean_p_title"),
                    "adp_p_title": a.get("mean_p_title"),
                    "delta_vs_adp": d_adp,
                    "delta_vs_adp_lo": lo,
                    "delta_vs_adp_hi": hi,
                    "delta_vs_production": d_prod,
                    "delta_vs_production_lo": lo_p,
                    "delta_vs_production_hi": hi_p,
                    "starter_ev": s.get("mean_starter_ev"),
                    "mean_reaches": float(np.mean([r.get("n_reach") or 0 for r in eng])),
                }
            )
    return pd.DataFrame(rows)


def _decision(summary: pd.DataFrame) -> dict:
    """Limited DraftScore role only if title CI beats production and reaches do not jump."""
    by = {str(r["variant"]): r for _, r in summary.iterrows()}
    prod = by["production"] if "production" in by else pd.Series(dtype=object)
    base = by["baseline"] if "baseline" in by else pd.Series(dtype=object)
    v2 = by["v2"] if "v2" in by else pd.Series(dtype=object)
    prod_reaches = float(prod.get("mean_reaches") or 0)
    def qualifies(row: pd.Series, label: str) -> tuple[bool, str]:
        if row.empty:
            return False, f"{label}: missing"
        lo = row.get("delta_vs_production_lo")
        hi = row.get("delta_vs_production_hi")
        reaches = float(row.get("mean_reaches") or 0)
        if lo is None or hi is None:
            return False, f"{label}: no production delta"
        if lo <= 0:
            return False, f"{label}: year-block ΔP(title) vs production CI includes 0 or is negative"
        if reaches > prod_reaches + 0.25:
            return False, f"{label}: title CI is positive but reaches rose ({reaches:.2f} vs {prod_reaches:.2f})"
        return True, f"{label}: year-block ΔP(title) vs production is positive and reaches did not jump"
    base_ok, base_why = qualifies(base, "baseline")
    v2_ok, v2_why = qualifies(v2, "v2")
    return {
        "production_unchanged": True,
        "v2_promoted": False,
        "baseline_earned_limited_role": bool(base_ok),
        "v2_earned_limited_role": bool(v2_ok),
        "baseline_reason": base_why,
        "v2_reason": v2_why,
        "verdict": (
            "LIMITED_ROLE_BASELINE"
            if base_ok and not v2_ok
            else "LIMITED_ROLE_V2"
            if v2_ok and not base_ok
            else "LIMITED_ROLE_BOTH"
            if base_ok and v2_ok
            else "DO_NOT_MIX_INTO_DRAFTSCORE"
        ),
        "promote": False,
    }


def _fmt(v, d: int = 3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    try:
        return f"{float(v):.{d}f}"
    except (TypeError, ValueError):
        return "—"


def write_report(
    summary: pd.DataFrame,
    slots: pd.DataFrame,
    opp: pd.DataFrame,
    decision: dict,
    *,
    n_teams: int,
    n_draws: int,
    n_draws_fast: int,
    fmt: dict,
) -> None:
    lines = [
        "# Projection championship Monte Carlo",
        "",
        f"*Generated {utc_now().strftime('%Y-%m-%d %H:%M UTC')} · `{MODEL_VERSION}` · scoring `{scoring_hash()}`*",
        "",
        "**Production stays unchanged.** This swaps only `e_ppg` / `e_ppg_z` on historical year boards.",
        "P(elite), ADP, roster rules, candidate windows, and slot policy stay frozen.",
        "V3 residuals are not a separate arm: no cohort cleared the residual gate, so V3 ≡ baseline.",
        "",
        f"**Verdict: `{decision.get('verdict')}`.** {decision.get('baseline_reason')}. {decision.get('v2_reason')}.",
        "",
        "## Protocol",
        "",
        f"{n_teams}-team snake, 15 rounds, skill positions only. Playoff `{fmt.get('name')}`: "
        f"SF weeks {list(fmt.get('semifinal_weeks') or [])}, championship weeks {list(fmt.get('championship_weeks') or [])}. "
        f"Main opponents ADP-greedy, {n_draws} weekly MC draws, seed {CHAMPIONSHIP_SEED}. "
        f"Robustness opponents human / market / adversarial at {n_draws_fast} draws. "
        "Year-block bootstrap on season-mean P(title).",
        "",
        "Arms:",
        "",
        "- `production` — shipped `e_ppg` ridge (δ in DraftScore).",
        "- `baseline` — shrunk prior PPG, production `e_ppg` fallback if no prior.",
        "- `v2` — V2 ridge PPG, production fallback if missing.",
        "- `adp` — ADP-greedy picker (not a points model).",
        "",
        "## Overall (ADP-greedy opponents)",
        "",
        "| Variant | P(title) | Δ vs ADP | 95% CI | Δ vs production | 95% CI | Starter EV | Mean reaches | Rosters ≠ prod |",
        "|---|---:|---:|---|---:|---|---:|---:|---:|",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| {r['variant']} | {_fmt(r.get('p_title'), 3)} | {_fmt(r.get('delta_vs_adp'), 3)} | "
            f"[{_fmt(r.get('delta_vs_adp_lo'), 3)}, {_fmt(r.get('delta_vs_adp_hi'), 3)}] | "
            f"{_fmt(r.get('delta_vs_production'), 3)} | "
            f"[{_fmt(r.get('delta_vs_production_lo'), 3)}, {_fmt(r.get('delta_vs_production_hi'), 3)}] | "
            f"{_fmt(r.get('starter_ev'), 1)} | {_fmt(r.get('mean_reaches'), 2)} | "
            f"{_fmt(r.get('share_rosters_diff_from_production'), 2)} |"
        )
    lines += [
        "",
        "## By slot vs ADP (year-block CI)",
        "",
        "| Variant | Slot | P(title) | Δ vs ADP | 95% CI | Δ vs production | 95% CI | Reaches |",
        "|---|---:|---:|---:|---|---:|---|---:|",
    ]
    for _, r in slots.sort_values(["variant", "slot"]).iterrows():
        lines.append(
            f"| {r['variant']} | {int(r['slot'])} | {_fmt(r.get('p_title'), 3)} | {_fmt(r.get('delta_vs_adp'), 3)} | "
            f"[{_fmt(r.get('delta_vs_adp_lo'), 3)}, {_fmt(r.get('delta_vs_adp_hi'), 3)}] | "
            f"{_fmt(r.get('delta_vs_production'), 3)} | "
            f"[{_fmt(r.get('delta_vs_production_lo'), 3)}, {_fmt(r.get('delta_vs_production_hi'), 3)}] | "
            f"{_fmt(r.get('mean_reaches'), 2)} |"
        )
    if opp is not None and not opp.empty:
        lines += [
            "",
            "## Opponent robustness",
            "",
            "| Opponent | Variant | P(title) | Δ vs ADP | 95% CI | Δ vs production | 95% CI | Reaches |",
            "|---|---|---:|---:|---|---:|---|---:|",
        ]
        for _, r in opp.iterrows():
            lines.append(
                f"| {r['opponent']} | {r['variant']} | {_fmt(r.get('p_title'), 3)} | {_fmt(r.get('delta_vs_adp'), 3)} | "
                f"[{_fmt(r.get('delta_vs_adp_lo'), 3)}, {_fmt(r.get('delta_vs_adp_hi'), 3)}] | "
                f"{_fmt(r.get('delta_vs_production'), 3)} | "
                f"[{_fmt(r.get('delta_vs_production_lo'), 3)}, {_fmt(r.get('delta_vs_production_hi'), 3)}] | "
                f"{_fmt(r.get('mean_reaches'), 2)} |"
            )
    lines += [
        "",
        "## Promotion rule (not met unless stated above)",
        "",
        "A swapped `e_ppg` arm earns a *limited* DraftScore discussion only if:",
        "",
        "1. Year-block ΔP(title) vs production has CI entirely above 0.",
        "2. Mean reaches do not jump by more than 0.25 picks per team-season.",
        "3. The edge is not unique to ADP-greedy opponents.",
        "",
        "Failing MAE (V2 vs prior PPG) already blocks promotion. This file answers the remaining title question.",
        "",
        "## What this is not",
        "",
        f"- Not a change to `{BASELINE_VERSION}` or `{V2_VERSION}` production status.",
        "- Not true-route TPRR/YPRR.",
        "- Not V3 residual application (gates still closed).",
        "",
        "Draft-day tool remains `ppr-engine pick`.",
        "",
    ]
    path = REPORTS_DIR / "projection_championship.md"
    path.write_text("\n".join(lines) + "\n")


def run_projection_championship(
    *,
    n_teams: int = LEAGUE_TEAMS,
    n_draws: int | None = None,
    n_draws_fast: int | None = None,
    seed: int = CHAMPIONSHIP_SEED,
    skip_opponents: bool = False,
) -> dict:
    ensure_dirs()
    assert_locked_scoring(where="projection_championship")
    n_teams = normalize_league(n_teams)
    n_draws = MC_DRAWS if n_draws is None else int(n_draws)
    n_draws_fast = MC_DRAWS_FAST if n_draws_fast is None else int(n_draws_fast)
    matrix = load_table("feature_matrix")
    pred_path = OUTPUT_DIR / "backtest_predictions.csv"
    if not pred_path.exists():
        raise SystemExit(f"missing {pred_path} — run: uv run ppr-engine backtest")
    preds = pd.read_csv(pred_path)
    hist = eligible_history(matrix)
    try:
        byes = team_bye_table(load_table("schedules"))
    except FileNotFoundError:
        byes = pd.DataFrame()
    print("  building year boards", flush=True)
    prod = _year_boards(matrix, preds, hist, byes)
    print("  walk-forward V2 ridge (research predictions only)…", flush=True)
    v2_oos, _, _ = walkforward(matrix)
    print("  swapping e_ppg on copies (Spec A / ADP frozen)…", flush=True)
    boards = variant_boards(prod, hist, v2_oos)
    fmt = get_playoff_format(PLAYOFF_FORMAT_NAME, n_teams)
    rng = np.random.default_rng(seed)
    print(
        f"  main engine variants vs ADP ({n_teams} slots × {len(prod)} years, {n_draws} MC draws)",
        flush=True,
    )
    main_rows = _run_adp_greedy(boards, hist, n_teams=n_teams, n_draws=n_draws, seed=seed)
    opp_rows: list[dict] = []
    if not skip_opponents:
        print("  opponent robustness", flush=True)
        opp_rows = _run_opponents(
            boards, hist, n_teams=n_teams, n_draws=n_draws_fast, seed=seed + 11
        )
    summary, slots = _summarize_main(main_rows, rng, n_teams=n_teams)
    opp = _summarize_opp(opp_rows, rng)
    decision = _decision(summary)
    slim_year = []
    for variant, recs in main_rows.items():
        for r in recs:
            slim_year.append(
                {
                    "variant": variant,
                    "season": r.get("season"),
                    "slot": r.get("slot"),
                    "p_title": r.get("p_title"),
                    "p_playoff": r.get("p_playoff"),
                    "starter_ev": r.get("starter_ev"),
                    "n_reach": r.get("n_reach"),
                    "mean_pick_adp": r.get("mean_pick_adp"),
                    "pick_names": r.get("pick_names"),
                    "opponent": r.get("opponent"),
                }
            )
    artifacts = {
        "projection_championship_summary.csv": summary,
        "projection_championship_by_slot.csv": slots,
        "projection_championship_opponents.csv": opp,
        "projection_championship_year_rows.csv": pd.DataFrame(slim_year),
    }
    for name, df in artifacts.items():
        p = OUTPUT_DIR / name
        df.to_csv(p, index=False)
        print(f"  wrote {p} ({len(df)} rows)")
    lineage = {
        "model_version": MODEL_VERSION,
        "scoring_hash": scoring_hash(),
        "n_teams": n_teams,
        "n_draws": n_draws,
        "n_draws_fast": n_draws_fast,
        "seed": seed,
        "window": list(BACKTEST_SEASONS),
        "frozen_cols": list(FROZEN_COLS),
        "production_untouched": True,
        "v2_promoted": False,
        "decision": decision,
        "generated_at": utc_now().isoformat(),
    }
    (OUTPUT_DIR / "projection_championship_lineage.json").write_text(json.dumps(lineage, indent=2, default=str))
    write_report(
        summary,
        slots,
        opp,
        decision,
        n_teams=n_teams,
        n_draws=n_draws,
        n_draws_fast=n_draws_fast,
        fmt=fmt,
    )
    print(f"  wrote {REPORTS_DIR / 'projection_championship.md'}")
    print(f"  verdict {decision.get('verdict')}")
    return {"summary": summary, "slots": slots, "opponents": opp, "decision": decision}
