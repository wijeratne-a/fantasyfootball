"""Historical snake pick-level regret: DraftScore engine vs matched ADP.

Research only. Does not write pick_dispatch, DraftScore weights, or apply_2026 scores.
Primary baseline is the ADP greedy pick at the same overall pick (realistically
available under the same opponent ADP policy). Hindsight-best actual PPR among
remaining names is a ceiling only.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ppr_engine.config import BACKTEST_SEASONS, LEAGUE_TEAMS, SKILL_POSITIONS
from ppr_engine.draft_backtest import _year_boards
from ppr_engine.draft_sim import board_to_players, simulate_snake
from ppr_engine.ingest import load_table
from ppr_engine.league import normalize_league
from ppr_engine.lineup_ev import replacement_ppg, team_bye_table
from ppr_engine.market import eligible_history
from ppr_engine.paths import OUTPUT_DIR, ensure_dirs
from ppr_engine.ppg_v4 import BOOT_SEED, N_BOOT
from ppr_engine.scoring_spec import assert_locked_scoring, scoring_hash
from ppr_engine.team_change_remap import flag_historical_team_change

MODEL_VERSION = "draft_decision_audit_2026.08.27"
REQUIRED_HASH = "dae0e05e986e5fe0"


def _pid(s: pd.Series) -> pd.Series:
    out = s.fillna("").astype(str).str.strip()
    return out.where(~out.str.lower().isin(["", "nan", "none", "<na>"]), other="")


def _title_ci(engine_flags: list[float], adp_flags: list[float], *, seed: int = BOOT_SEED) -> tuple[float, float, float]:
    """Year-block bootstrap on paired title indicators. Δ = engine − ADP."""
    n = len(engine_flags)
    if n < 2:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    e = np.asarray(engine_flags, dtype=float)
    a = np.asarray(adp_flags, dtype=float)
    deltas = []
    idx = np.arange(n)
    for _ in range(N_BOOT):
        draw = rng.choice(idx, size=n, replace=True)
        deltas.append(float(e[draw].mean() - a[draw].mean()))
    arr = np.asarray(deltas, dtype=float)
    return float(arr.mean()), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def _lookup_board(board: pd.DataFrame, name, pos) -> pd.Series | None:
    if board is None or board.empty:
        return None
    nm = str(name or "")
    ps = str(pos or "")
    name_col = "player_name" if "player_name" in board.columns else "name"
    hit = board[(board[name_col].astype(str) == nm) & (board["pos"].astype(str) == ps)]
    if hit.empty and "name" in board.columns:
        hit = board[(board["name"].astype(str) == nm) & (board["pos"].astype(str) == ps)]
    if hit.empty:
        return None
    return hit.iloc[0]


def _actual_ppr(row: pd.Series | dict | None) -> float:
    if row is None:
        return np.nan
    if isinstance(row, dict):
        ppg = row.get("ppg")
        games = row.get("games")
    else:
        ppg = row.get("ppg")
        games = row.get("games")
    ppg = pd.to_numeric(pd.Series([ppg]), errors="coerce").iloc[0]
    games = pd.to_numeric(pd.Series([games]), errors="coerce").iloc[0]
    if pd.isna(ppg) or pd.isna(games):
        return np.nan
    return float(ppg) * float(games)


def _vorp(ppr: float, pos: str, repl: dict[str, float], games: float) -> float:
    if not np.isfinite(ppr):
        return np.nan
    r = float(repl.get(str(pos), 0.0) or 0.0)
    g = float(games) if np.isfinite(games) else 0.0
    return ppr - r * g


def _risk_group(row: pd.Series | None) -> str:
    if row is None:
        return "unknown"
    bits = []
    if bool(row.get("team_change")):
        bits.append("team_change")
    ss = row.get("short_sample")
    if str(ss).lower() in {"true", "1", "yes"} or ss is True:
        bits.append("short_sample")
    pg = pd.to_numeric(pd.Series([row.get("prev_games")]), errors="coerce").iloc[0]
    if pd.notna(pg) and pg < 8:
        bits.append("low_completeness")
    elif "short_sample" in bits:
        bits.append("low_completeness")
    return "|".join(bits) if bits else "standard"


def run_draft_decision_audit(*, n_teams: int = LEAGUE_TEAMS) -> dict:
    ensure_dirs()
    assert_locked_scoring(where="draft_decision_audit")
    n_teams = normalize_league(n_teams)
    matrix = load_table("feature_matrix")
    matrix["player_id"] = _pid(matrix["player_id"])
    matrix["season"] = pd.to_numeric(matrix["season"], errors="coerce")
    matrix = flag_historical_team_change(matrix)
    preds_path = OUTPUT_DIR / "backtest_predictions.csv"
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing {preds_path}. Run: uv run ppr-engine backtest")
    preds = pd.read_csv(preds_path)
    hist = eligible_history(matrix)
    try:
        sched = load_table("schedules")
        byes = team_bye_table(sched)
    except FileNotFoundError:
        byes = pd.DataFrame()
    print("  build year boards (walk-forward e_ppg / e_games / P_model)…", flush=True)
    boards = _year_boards(matrix, preds, hist, byes)

    pick_rows = []
    slot1_engine_title = []
    slot1_adp_title = []
    pooled_engine_title = []
    pooled_adp_title = []
    # year → slot → titles
    for year in sorted(boards):
        board = boards[year].copy()
        if "team_change" not in board.columns:
            extra = matrix.loc[
                pd.to_numeric(matrix["season"], errors="coerce") == year,
                ["player_id", "team_change", "short_sample", "prev_games"],
            ].drop_duplicates("player_id")
            extra["player_id"] = _pid(extra["player_id"])
            board["player_id"] = _pid(board["player_id"]) if "player_id" in board.columns else ""
            board = board.merge(extra, on="player_id", how="left")
        med = None
        from ppr_engine.archetypes import yprr_median_by_pos

        med = yprr_median_by_pos(board)
        players = board_to_players(board)
        train = hist[pd.to_numeric(hist["season"], errors="coerce") < year]
        repl = replacement_ppg(train if len(train) else board, n_teams)
        print(f"    season {int(year)} slots 1–{n_teams}…", flush=True)
        for slot in range(1, n_teams + 1):
            eng = simulate_snake(
                slot=slot,
                picker="engine",
                yprr_medians=med,
                players=players,
                n_teams=n_teams,
                repl=repl,
            )
            adp = simulate_snake(
                slot=slot,
                picker="adp",
                yprr_medians=med,
                players=players,
                n_teams=n_teams,
                repl=repl,
            )
            e_title = bool(eng.get("won_title"))
            a_title = bool(adp.get("won_title"))
            pooled_engine_title.append(float(e_title))
            pooled_adp_title.append(float(a_title))
            if slot == 1:
                slot1_engine_title.append(float(e_title))
                slot1_adp_title.append(float(a_title))
            for rec in eng.get("picks") or []:
                chosen_row = _lookup_board(board, rec.get("name"), rec.get("pos"))
                alt_name = rec.get("greedy_alt_name")
                alt_pos = rec.get("greedy_alt_pos")
                alt_row = _lookup_board(board, alt_name, alt_pos)
                eng_ppr = _actual_ppr(rec)
                alt_ppr = _actual_ppr(alt_row) if alt_row is not None else _actual_ppr(
                    {"ppg": None, "games": None}
                )
                # greedy_alt on the engine pick is the ADP-available player at that
                # moment — the matched realistic alternative, not hindsight-best.
                same = str(rec.get("name")) == str(alt_name) and str(rec.get("pos")) == str(alt_pos)
                regret = (alt_ppr - eng_ppr) if (np.isfinite(alt_ppr) and np.isfinite(eng_ppr)) else np.nan
                eng_g = pd.to_numeric(pd.Series([rec.get("games")]), errors="coerce").iloc[0]
                alt_g = (
                    pd.to_numeric(pd.Series([alt_row.get("games")]), errors="coerce").iloc[0]
                    if alt_row is not None
                    else np.nan
                )
                eng_vorp = _vorp(eng_ppr, str(rec.get("pos")), repl, eng_g)
                alt_vorp = _vorp(alt_ppr, str(alt_pos or ""), repl, alt_g)
                if same:
                    better = "tie"
                elif np.isfinite(eng_ppr) and np.isfinite(alt_ppr) and eng_ppr > alt_ppr:
                    better = "yes"
                else:
                    better = "no"
                pick_rows.append(
                    {
                        "season": int(year),
                        "slot": int(slot),
                        "round": rec.get("round"),
                        "pick_number": rec.get("overall_pick"),
                        "engine_pick": rec.get("name"),
                        "engine_player_id": None if chosen_row is None else chosen_row.get("player_id"),
                        "engine_pos": rec.get("pos"),
                        "engine_adp": rec.get("adp"),
                        "engine_actual_ppr": eng_ppr,
                        "engine_actual_vorp": eng_vorp,
                        "best_available_adp_pick": alt_name,
                        "alternative_actual_ppr": alt_ppr,
                        "alternative_actual_vorp": alt_vorp,
                        "realized_regret_points": regret,
                        "realized_regret_vorp": (
                            (alt_vorp - eng_vorp)
                            if (np.isfinite(alt_vorp) and np.isfinite(eng_vorp))
                            else np.nan
                        ),
                        "engine_vs_adp_better_pick": better,
                        "roster_title": e_title,
                        "matched_adp_roster_title": a_title,
                        "risk_group": _risk_group(chosen_row),
                        "is_reach": rec.get("is_reach"),
                        "scoring_hash": scoring_hash(),
                    }
                )
            eng.pop("rosters", None)
            adp.pop("rosters", None)
            eng.pop("picks", None)
            adp.pop("picks", None)

    picks = pd.DataFrame(pick_rows)
    out_path = OUTPUT_DIR / "historical_draft_decision_audit.csv"
    required = [
        "season",
        "slot",
        "round",
        "pick_number",
        "engine_pick",
        "engine_adp",
        "engine_actual_ppr",
        "engine_actual_vorp",
        "best_available_adp_pick",
        "alternative_actual_ppr",
        "alternative_actual_vorp",
        "realized_regret_points",
        "realized_regret_vorp",
        "engine_vs_adp_better_pick",
        "roster_title",
        "matched_adp_roster_title",
    ]
    picks.to_csv(out_path, index=False)
    print(f"  wrote {out_path} ({len(picks)} picks)", flush=True)

    s1_d, s1_lo, s1_hi = _title_ci(slot1_engine_title, slot1_adp_title)
    p_d, p_lo, p_hi = _title_ci(pooled_engine_title, pooled_adp_title)
    slot1 = picks[picks["slot"].eq(1)] if not picks.empty else picks
    mean_regret = float(slot1["realized_regret_points"].mean()) if len(slot1) else np.nan

    # Avoiding low-completeness at equal ADP: among differing picks, engine
    # low_completeness vs not, mean regret.
    differ = picks[picks["engine_vs_adp_better_pick"].ne("tie")] if not picks.empty else picks
    low = differ[differ["risk_group"].astype(str).str.contains("low_completeness", na=False)]
    std = differ[~differ["risk_group"].astype(str).str.contains("low_completeness", na=False)]
    low_reg = float(low["realized_regret_points"].mean()) if len(low) else np.nan
    std_reg = float(std["realized_regret_points"].mean()) if len(std) else np.nan
    avoid_helps = bool(np.isfinite(low_reg) and np.isfinite(std_reg) and low_reg > std_reg)

    # Round-range regret
    round_summary = {}
    if not picks.empty:
        def _band(r):
            r = pd.to_numeric(r, errors="coerce")
            if r <= 3:
                return "r1-3"
            if r <= 7:
                return "r4-7"
            return "r8+"

        picks["_band"] = picks["round"].map(_band)
        for b, sub in picks.groupby("_band"):
            round_summary[str(b)] = float(sub["realized_regret_points"].mean())

    # Re-read shipped backtest for comparison, do not treat as this run.
    prior_json = {}
    jpath = OUTPUT_DIR / "draft_backtest.json"
    if jpath.exists():
        import json

        payload = json.loads(jpath.read_text())
        h = payload.get("heuristic") or {}
        prior_json = {
            "pooled_engine": (h.get("engine") or {}).get("mean_title_rate"),
            "pooled_adp": (h.get("adp") or {}).get("mean_title_rate"),
            "slot1_engine": ((h.get("by_slot") or {}).get("1") or {}).get("engine", {}).get("mean_title_rate"),
            "slot1_adp": ((h.get("by_slot") or {}).get("1") or {}).get("adp", {}).get("mean_title_rate"),
            "generated": payload.get("generated_utc"),
        }

    summary = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "n_picks": int(len(picks)),
        "slot1_engine_title": float(np.mean(slot1_engine_title)) if slot1_engine_title else np.nan,
        "slot1_adp_title": float(np.mean(slot1_adp_title)) if slot1_adp_title else np.nan,
        "slot1_title_delta": s1_d,
        "slot1_title_ci_lo": s1_lo,
        "slot1_title_ci_hi": s1_hi,
        "pooled_engine_title": float(np.mean(pooled_engine_title)) if pooled_engine_title else np.nan,
        "pooled_adp_title": float(np.mean(pooled_adp_title)) if pooled_adp_title else np.nan,
        "pooled_title_delta": p_d,
        "pooled_title_ci_lo": p_lo,
        "pooled_title_ci_hi": p_hi,
        "slot1_mean_regret_ppr": mean_regret,
        "avoid_low_completeness_helps": avoid_helps,
        "low_completeness_mean_regret": low_reg,
        "standard_mean_regret": std_reg,
        "round_regret": round_summary,
        "prior_draft_backtest_json": prior_json,
        "projection_v2_19p6_note": (
            "19.6% vs 13.7% is projection_v2 prod_e_ppg championship ranking, "
            "NOT this DraftScore snake. Do not cite as the current engine."
        ),
        "n_teams": n_teams,
        "window": list(BACKTEST_SEASONS),
        "scoring_hash": scoring_hash(),
    }
    (OUTPUT_DIR / "draft_decision_audit_summary.json").write_text(
        __import__("json").dumps(summary, indent=2, default=str)
    )
    _ = required, SKILL_POSITIONS
    return summary
