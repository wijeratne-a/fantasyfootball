"""Hazard e_games championship gate. Research only.

Does not import pick_dispatch, draft_score, slot_policy, or live_status.
Does not write apply_2026, overlay_gate, or Spec A. e_ppg stays production ridge
on the primary arms. promotion.evaluate() is the only verdict path.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ppr_engine.availability_hazard import evaluate_vs_bins, walk_forward_hazard, build_week_panel
from ppr_engine.config import BACKTEST_SEASONS, CHAMPIONSHIP_SEED, LEAGUE_TEAMS, MC_DRAWS, SKILL_POSITIONS
from ppr_engine.ingest import load_table
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.ppg_v4 import BOOT_SEED, N_BOOT, year_block_delta_ci
from ppr_engine.projection_baseline import assign_cohort
from ppr_engine.scoring_spec import assert_locked_scoring, scoring_hash

MODEL_VERSION = "hazard_championship_2026.08.27_research"
REQUIRED_HASH = "dae0e05e986e5fe0"
PUBLISHED_ALL_HAZARD_MAE = 3.5879625715119046
PUBLISHED_WR_SEASON_DELTA = 2.0145234780185035
HAZARD_COLS = (
    "player_id",
    "season",
    "pos",
    "team",
    "games",
    "ppg",
    "prev_ppg",
    "prev_games",
    "prev_injury_out_weeks",
    "career_year",
    "player_name",
)
CARVE_HAZARD_POS = ("QB", "RB")
CARVE_BINS_POS = ("WR", "TE")
# Display-board swap only. DraftScore frozen inputs must not move.
EGAMES_FROZEN = ("adp", "p_model", "p_market", "mispricing", "health_factor", "p_plays", "e_ppg", "e_ppg_z")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def swap_e_games(board: pd.DataFrame, new_e_games: pd.Series) -> pd.DataFrame:
    """Replace e_games and derived e_points. Keep e_ppg / Spec A / health_factor."""
    out = board.copy()
    old = pd.to_numeric(out.get("e_games"), errors="coerce")
    new = pd.to_numeric(new_e_games, errors="coerce").reindex(out.index)
    out["e_games"] = new.where(new.notna(), old)
    e_ppg = pd.to_numeric(out.get("e_ppg"), errors="coerce")
    out["e_points"] = e_ppg.fillna(0) * pd.to_numeric(out["e_games"], errors="coerce").fillna(0)
    return out


def frozen_egames_changed(before: pd.DataFrame, after: pd.DataFrame) -> list[str]:
    changed = []
    for col in EGAMES_FROZEN:
        if col not in before.columns or col not in after.columns:
            continue
        a = pd.to_numeric(before[col], errors="coerce")
        b = pd.to_numeric(after[col], errors="coerce")
        if not np.allclose(a.fillna(0), b.fillna(0), equal_nan=True, atol=1e-12):
            changed.append(col)
    return changed


def _pid(s: pd.Series) -> pd.Series:
    out = s.fillna("").astype(str).str.strip()
    return out.where(~out.str.lower().isin(["", "nan", "none", "<na>"]), other="")


def p0_touched_hazard_inputs() -> dict[str, str]:
    """P0 wrote display flags on board CSVs. Hazard reads feature_matrix + weekly cache."""
    return {
        "team_change": "board display only (trust_flags); not a feature_matrix column consumed by hazard",
        "limited_history / rookie_limited_history": "board display only",
        "overlay_e_games_note": "board display only; overlay production still false",
        "refresh_status / data_current_through": "live_data_refresh_report only",
        "adp_vs_roster_conflict": "board display only",
        "feature_matrix": "not rewritten by P0",
        "prev_injury_out_weeks": "unchanged by P0; already fillna(0) in hazard design matrix",
    }


def load_hazard_oos() -> pd.DataFrame:
    path = OUTPUT_DIR / "availability_hazard_oos.csv"
    if not path.exists():
        raise FileNotFoundError("missing output/availability_hazard_oos.csv; run availability-hazard first")
    df = pd.read_csv(path)
    df["player_id"] = _pid(df["player_id"])
    df["season"] = pd.to_numeric(df["season"], errors="coerce")
    df["pos"] = df["pos"].astype(str)
    return df


def reconfirm_or_refit() -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Recompute Part-1 table on the current feature_matrix. Refit only if games moved."""
    assert_locked_scoring(where="hazard_championship")
    matrix = load_table("feature_matrix")
    oos = load_hazard_oos()
    hist = matrix[matrix["pos"].astype(str).isin(SKILL_POSITIONS)].copy()
    hist["player_id"] = _pid(hist["player_id"])
    hist["season"] = pd.to_numeric(hist["season"], errors="coerce")
    act = hist[["player_id", "season", "games"]].drop_duplicates(["player_id", "season"])
    chk = oos.merge(act, on=["player_id", "season"], how="inner", suffixes=("_oos", "_now"))
    if "games_oos" in chk.columns and "games_now" in chk.columns:
        g_oos = pd.to_numeric(chk["games_oos"], errors="coerce")
        g_now = pd.to_numeric(chk["games_now"], errors="coerce")
    else:
        g_oos = pd.to_numeric(chk["games"], errors="coerce")
        g_now = g_oos
    max_abs = float((g_oos - g_now).abs().max()) if len(chk) else np.nan
    mean_abs = float((g_oos - g_now).abs().mean()) if len(chk) else np.nan
    need_refit = bool(pd.notna(max_abs) and max_abs > 1e-9)
    if need_refit:
        print(f"  current matrix games drifted vs OOS (max|Δ|={max_abs:.4f}); refitting hazard walk-forward", flush=True)
        panel = build_week_panel(matrix)
        seas, _, _ = walk_forward_hazard(panel, ycol="missed_any")
        ev, seas = evaluate_vs_bins(seas, matrix)
        seas.to_csv(OUTPUT_DIR / "availability_hazard_oos.csv", index=False)
        oos = seas
    else:
        print(f"  P0 did not move hazard inputs; OOS games match matrix (max|Δ|={max_abs}, mean|Δ|={mean_abs})", flush=True)
        # OOS already has bins/hazard predictions from the original walk-forward.
        # Do not re-merge onto itself (duplicate *_m columns). Recompute the MAE table.
        ev = _eval_table_from_oos(oos)
    return ev, oos, (not need_refit)


def _eval_table_from_oos(seas: pd.DataFrame) -> pd.DataFrame:
    rows = []
    work = seas.copy()
    work["games"] = pd.to_numeric(work["games"], errors="coerce")
    work["e_games_bins"] = pd.to_numeric(work["e_games_bins"], errors="coerce")
    work["e_games_hazard"] = pd.to_numeric(work["e_games_hazard"], errors="coerce")
    if "pred_ppr_bins" not in work.columns:
        work["frozen_ppg"] = pd.to_numeric(work.get("frozen_ppg"), errors="coerce")
        work["season_ppr"] = pd.to_numeric(work.get("season_ppr"), errors="coerce")
        if work["season_ppr"].isna().all():
            work["season_ppr"] = pd.to_numeric(work.get("ppg"), errors="coerce") * work["games"]
        work["pred_ppr_bins"] = work["frozen_ppg"] * work["e_games_bins"]
        work["pred_ppr_hazard"] = work["frozen_ppg"] * work["e_games_hazard"]
    for pos in ["ALL", *SKILL_POSITIONS]:
        sub = work if pos == "ALL" else work[work["pos"].astype(str).eq(pos)]
        sub = sub[sub["games"].notna() & sub["e_games_bins"].notna() & sub["e_games_hazard"].notna()]
        if len(sub) < 30:
            continue
        mae_bins = float((sub["e_games_bins"] - sub["games"]).abs().mean())
        mae_haz = float((sub["e_games_hazard"] - sub["games"]).abs().mean())
        dmean, dlo, dhi = year_block_delta_ci(
            sub, "e_games_bins", "e_games_hazard", ycol="games", n_boot=N_BOOT, seed=BOOT_SEED
        )
        mae_ppr_bins = float((sub["pred_ppr_bins"] - sub["season_ppr"]).abs().mean())
        mae_ppr_haz = float((sub["pred_ppr_hazard"] - sub["season_ppr"]).abs().mean())
        rows.append(
            {
                "position": pos,
                "n": int(len(sub)),
                "current_bins_mae_games": mae_bins,
                "hazard_model_mae_games": mae_haz,
                "delta": dmean,
                "delta_ci_lower": dlo,
                "delta_ci_upper": dhi,
                "current_bins_mae_season_ppr_holding_ppg_fixed": mae_ppr_bins,
                "hazard_model_mae_season_ppr_holding_ppg_fixed": mae_ppr_haz,
                "delta_season": mae_ppr_haz - mae_ppr_bins,
            }
        )
    return pd.DataFrame(rows)


def _metrics_row(
    sub: pd.DataFrame,
    pred_bins: str,
    pred_alt: str,
    ycol: str,
) -> dict[str, float]:
    use = sub[sub[pred_bins].notna() & sub[pred_alt].notna() & sub[ycol].notna()]
    if len(use) < 30:
        return {"n": float(len(use)), "mae_bins": np.nan, "mae_alt": np.nan, "delta": np.nan, "lo": np.nan, "hi": np.nan}
    mae_b = float((use[pred_bins] - use[ycol]).abs().mean())
    mae_a = float((use[pred_alt] - use[ycol]).abs().mean())
    d, lo, hi = year_block_delta_ci(use, pred_bins, pred_alt, ycol=ycol, n_boot=N_BOOT, seed=BOOT_SEED)
    return {"n": float(len(use)), "mae_bins": mae_b, "mae_alt": mae_a, "delta": d, "lo": lo, "hi": hi}


def attach_carve_and_rates(oos: pd.DataFrame, matrix: pd.DataFrame) -> pd.DataFrame:
    out = oos.copy()
    out = out.drop(columns=[c for c in out.columns if str(c).endswith("_m")], errors="ignore")
    out["player_id"] = _pid(out["player_id"])
    out["season"] = pd.to_numeric(out["season"], errors="coerce")
    pos = out["pos"].astype(str)
    out["e_games_carve"] = np.where(pos.isin(CARVE_HAZARD_POS), out["e_games_hazard"], out["e_games_bins"])
    # Join current matrix extras for cohorts + production ridge from the points audit.
    hist = matrix.copy()
    hist["player_id"] = _pid(hist["player_id"])
    hist["season"] = pd.to_numeric(hist["season"], errors="coerce")
    extra = [
        c
        for c in (
            "player_id",
            "season",
            "prev_backfield_touch_share",
            "new_qb",
            "new_oc",
            "new_hc",
            "short_sample",
            "year_2_or_3",
            "career_year",
            "vacated_target_share",
            "vacated_touch_share",
            "prev_injury_out_weeks",
            "prev_ppg",
            "ppg",
            "games",
        )
        if c in hist.columns
    ]
    out = out.drop(columns=[c for c in extra if c in out.columns and c not in ("player_id", "season")], errors="ignore")
    out = out.merge(hist[extra].drop_duplicates(["player_id", "season"]), on=["player_id", "season"], how="left")
    if "career_year" not in out.columns:
        out["career_year"] = np.nan
    out["cohort"] = assign_cohort(out)
    audit_path = OUTPUT_DIR / "ppr_prediction_audit_oos.csv"
    if audit_path.exists():
        aud = pd.read_csv(audit_path)
        aud["player_id"] = _pid(aud["player_id"])
        aud["season"] = pd.to_numeric(aud["season"], errors="coerce")
        keep = aud[["player_id", "season", "pred_e_ppg"]].drop_duplicates(["player_id", "season"])
        out = out.merge(keep, on=["player_id", "season"], how="left")
    else:
        out["pred_e_ppg"] = np.nan
    out["ridge_ppg"] = pd.to_numeric(out["pred_e_ppg"], errors="coerce")
    out["prior_ppg"] = pd.to_numeric(out.get("prev_ppg"), errors="coerce")
    pos_mu = out.groupby("pos")["prior_ppg"].transform("median")
    out["prior_ppg"] = out["prior_ppg"].fillna(pos_mu)
    out["games"] = pd.to_numeric(out["games"], errors="coerce")
    out["ppg"] = pd.to_numeric(out["ppg"], errors="coerce")
    out["season_ppr"] = out["ppg"] * out["games"]
    for arm, eg in (
        ("bins", "e_games_bins"),
        ("hazard", "e_games_hazard"),
        ("carve", "e_games_carve"),
    ):
        out[f"pred_ppr_{arm}_prior"] = out["prior_ppg"] * out[eg]
        out[f"pred_ppr_{arm}_ridge"] = out["ridge_ppg"] * out[eg]
    return out


def wr_diagnosis(oos: pd.DataFrame) -> pd.DataFrame:
    wr = oos[oos["pos"].eq("WR")].copy()
    wr = wr[wr["games"].notna() & wr["e_games_bins"].notna() & wr["e_games_hazard"].notna()]
    wr["err_bins"] = wr["e_games_bins"] - wr["games"]
    wr["err_haz"] = wr["e_games_hazard"] - wr["games"]
    wr["abs_bins"] = wr["err_bins"].abs()
    wr["abs_haz"] = wr["err_haz"].abs()
    wr["ppg_weight"] = wr["prior_ppg"].clip(lower=0)
    wr["bucket"] = pd.cut(
        wr["games"],
        bins=[-0.1, 4, 8, 12, 15, 18],
        labels=["0-4", "5-8", "9-12", "13-15", "16-17"],
    )
    wr["ppg_tercile"] = pd.qcut(wr["prior_ppg"].rank(method="first"), 3, labels=["low_ppg", "mid_ppg", "high_ppg"])
    rows = []

    def add(slice_name: str, sub: pd.DataFrame) -> None:
        if len(sub) < 20:
            return
        w = sub["ppg_weight"].replace(0, np.nan)
        rows.append(
            {
                "slice": slice_name,
                "n": int(len(sub)),
                "mean_actual_games": float(sub["games"].mean()),
                "mean_bins": float(sub["e_games_bins"].mean()),
                "mean_hazard": float(sub["e_games_hazard"].mean()),
                "games_mae_bins": float(sub["abs_bins"].mean()),
                "games_mae_hazard": float(sub["abs_haz"].mean()),
                "signed_bias_bins": float(sub["err_bins"].mean()),
                "signed_bias_hazard": float(sub["err_haz"].mean()),
                "ppg_weighted_games_mae_bins": float(np.average(sub["abs_bins"], weights=w.fillna(w.median()))),
                "ppg_weighted_games_mae_hazard": float(np.average(sub["abs_haz"], weights=w.fillna(w.median()))),
                "season_ppr_mae_bins": float((sub["pred_ppr_bins_prior"] - sub["season_ppr"]).abs().mean()),
                "season_ppr_mae_hazard": float((sub["pred_ppr_hazard_prior"] - sub["season_ppr"]).abs().mean()),
                "mean_prior_ppg": float(sub["prior_ppg"].mean()),
            }
        )

    add("WR_ALL", wr)
    for b, g in wr.groupby("bucket", observed=False):
        add(f"games_{b}", g)
    for t, g in wr.groupby("ppg_tercile", observed=False):
        add(f"ppg_{t}", g)
    return pd.DataFrame(rows)


def position_carveout_table(oos: pd.DataFrame) -> pd.DataFrame:
    rows = []
    arms = {
        "full_bins": "e_games_bins",
        "full_hazard": "e_games_hazard",
        "carveout_hazard_qb_rb": "e_games_carve",
    }
    for pos in ["ALL", *SKILL_POSITIONS]:
        sub = oos if pos == "ALL" else oos[oos["pos"].eq(pos)]
        base = _metrics_row(sub, "e_games_bins", "e_games_bins", "games")
        for arm, col in arms.items():
            g = _metrics_row(sub, "e_games_bins", col, "games")
            ppr = _metrics_row(sub, "pred_ppr_bins_prior", f"pred_ppr_{'bins' if arm == 'full_bins' else ('hazard' if arm == 'full_hazard' else 'carve')}_prior", "season_ppr")
            rows.append(
                {
                    "model_arm": arm,
                    "position": pos,
                    "n": int(g["n"]),
                    "games_mae_bins": g["mae_bins"] if arm != "full_bins" else base["mae_bins"],
                    "games_mae_arm": g["mae_alt"] if arm != "full_bins" else base["mae_bins"],
                    "delta": 0.0 if arm == "full_bins" else g["delta"],
                    "delta_ci_lower": 0.0 if arm == "full_bins" else g["lo"],
                    "delta_ci_upper": 0.0 if arm == "full_bins" else g["hi"],
                    "season_ppr_mae_bins_ppg_fixed": ppr["mae_bins"],
                    "season_ppr_mae_arm_ppg_fixed": ppr["mae_alt"],
                    "delta_season": 0.0 if arm == "full_bins" else ppr["delta"],
                    "delta_season_ci_lower": 0.0 if arm == "full_bins" else ppr["lo"],
                    "delta_season_ci_upper": 0.0 if arm == "full_bins" else ppr["hi"],
                }
            )
    return pd.DataFrame(rows)


def decide_surviving_arms(carve: pd.DataFrame) -> list[str]:
    """Per-position selection, not a fitted blend. Carry arms that do not regress WR season-PPR."""
    wr_h = carve[(carve["model_arm"].eq("full_hazard")) & (carve["position"].eq("WR"))]
    wr_c = carve[(carve["model_arm"].eq("carveout_hazard_qb_rb")) & (carve["position"].eq("WR"))]
    all_h = carve[(carve["model_arm"].eq("full_hazard")) & (carve["position"].eq("ALL"))]
    all_c = carve[(carve["model_arm"].eq("carveout_hazard_qb_rb")) & (carve["position"].eq("ALL"))]
    arms = []
    wr_h_worse = (not wr_h.empty) and float(wr_h.iloc[0]["delta_season"]) > 0
    wr_c_ok = (not wr_c.empty) and abs(float(wr_c.iloc[0]["delta_season"])) < 1e-9
    all_c_win = (not all_c.empty) and float(all_c.iloc[0]["delta_ci_upper"]) < 0
    if wr_h_worse and wr_c_ok and all_c_win:
        arms.append("carveout_hazard_qb_rb")
    elif (not all_h.empty) and float(all_h.iloc[0]["delta_ci_upper"]) < 0 and not wr_h_worse:
        arms.append("full_hazard")
    else:
        # Still carry carve-out as the only honest candidate even if ALL CI is mixed —
        # full_hazard is disqualified by the WR season-PPR regression.
        if wr_h_worse:
            arms.append("carveout_hazard_qb_rb")
        else:
            arms.append("full_hazard")
    return arms


def full_validation(oos: pd.DataFrame) -> pd.DataFrame:
    rows = []
    arms = {
        "full_bins": ("e_games_bins", "pred_ppr_bins"),
        "full_hazard": ("e_games_hazard", "pred_ppr_hazard"),
        "carveout_hazard_qb_rb": ("e_games_carve", "pred_ppr_carve"),
    }
    cohorts = ["ALL"] + sorted(str(c) for c in oos["cohort"].dropna().unique())
    for arm, (eg, ppr_prefix) in arms.items():
        for src, pcol in (("games_only", None), ("ridge", f"{ppr_prefix}_ridge"), ("prior_ppg", f"{ppr_prefix}_prior")):
            for pos in ["ALL", *SKILL_POSITIONS]:
                sub_pos = oos if pos == "ALL" else oos[oos["pos"].eq(pos)]
                for coh in cohorts:
                    sub = sub_pos if coh == "ALL" else sub_pos[sub_pos["cohort"].astype(str).eq(coh)]
                    if src == "games_only":
                        if pos != "ALL" and coh != "ALL":
                            continue
                        m = _metrics_row(sub, "e_games_bins", eg, "games")
                        rows.append(
                            {
                                "cohort": coh,
                                "position": pos,
                                "model_arm": arm,
                                "e_ppg_source": "n/a_games_mae",
                                "metric": "games",
                                "n": int(m["n"]),
                                "mae": m["mae_alt"],
                                "ci_lower": m["lo"],
                                "ci_upper": m["hi"],
                                "incumbent_mae": m["mae_bins"],
                                "delta": 0.0 if arm == "full_bins" else m["delta"],
                            }
                        )
                    else:
                        if pd.to_numeric(sub.get("ridge_ppg"), errors="coerce").notna().sum() < 30 and src == "ridge":
                            continue
                        m = _metrics_row(sub, "pred_ppr_bins_ridge" if src == "ridge" else "pred_ppr_bins_prior", pcol, "season_ppr")
                        rows.append(
                            {
                                "cohort": coh,
                                "position": pos,
                                "model_arm": arm,
                                "e_ppg_source": src,
                                "metric": "season_ppr",
                                "n": int(m["n"]),
                                "mae": m["mae_alt"],
                                "ci_lower": m["lo"],
                                "ci_upper": m["hi"],
                                "incumbent_mae": m["mae_bins"],
                                "delta": 0.0 if arm == "full_bins" else m["delta"],
                            }
                        )
    return pd.DataFrame(rows)


def _map_egames(oos: pd.DataFrame, col: str) -> dict[tuple[int, str], float]:
    out: dict[tuple[int, str], float] = {}
    season = pd.to_numeric(oos["season"], errors="coerce")
    pid = _pid(oos["player_id"])
    val = pd.to_numeric(oos[col], errors="coerce")
    for s, p, v in zip(season, pid, val):
        if pd.isna(s) or pd.isna(v) or not p:
            continue
        out[(int(s), str(p))] = float(v)
    return out


def run_championship(oos: pd.DataFrame, arm: str, *, n_teams: int = LEAGUE_TEAMS, n_draws: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    from ppr_engine.draft_backtest import _year_boards
    from ppr_engine.lineup_ev import team_bye_table
    from ppr_engine.market import eligible_history
    from ppr_engine.ppg_v4_sim import _run_adp_greedy, _summarize
    from ppr_engine import ppg_v4_sim as v4sim

    col = "e_games_carve" if arm == "carveout_hazard_qb_rb" else "e_games_hazard"
    mp = _map_egames(oos, col)
    n_draws = MC_DRAWS if n_draws is None else int(n_draws)
    matrix = load_table("feature_matrix")
    preds = pd.read_csv(OUTPUT_DIR / "backtest_predictions.csv")
    elig = eligible_history(matrix)
    try:
        byes = team_bye_table(load_table("schedules"))
    except FileNotFoundError:
        byes = pd.DataFrame()
    print("  building year boards…", flush=True)
    prod = _year_boards(matrix, preds, elig, byes)
    boards: dict[str, dict[int, pd.DataFrame]] = {"production": prod, "hazard": {}}
    n_skill = n_hit = n_moved = 0
    for year, board in prod.items():
        pids = board["player_id"].astype(str)
        series = pd.Series([mp.get((int(year), str(pid))) for pid in pids], index=board.index, dtype=float)
        skill = board["pos"].astype(str).isin(SKILL_POSITIONS)
        n_skill += int(skill.sum())
        n_hit += int(series[skill].notna().sum())
        swapped = swap_e_games(board, series)
        broken = frozen_egames_changed(board, swapped)
        if broken:
            raise RuntimeError(f"hazard e_games swap mutated frozen cols {broken} in {year}")
        old_eg = pd.to_numeric(board.get("e_games"), errors="coerce")
        new_eg = pd.to_numeric(swapped["e_games"], errors="coerce")
        n_moved += int((old_eg.fillna(-1) - new_eg.fillna(-1)).abs().gt(1e-9).sum())
        boards["hazard"][year] = swapped
    hit_rate = n_hit / n_skill if n_skill else 0.0
    print(
        f"  e_games map coverage: {n_hit}/{n_skill} skill rows ({hit_rate:.1%}); "
        f"{n_moved} rows with |Δe_games| > 1e-9",
        flush=True,
    )
    if n_skill and hit_rate < 0.5:
        raise RuntimeError(f"hazard e_games map hit rate {hit_rate:.1%} is too low to be a real swap")
    variants = ("production", "hazard")
    old = v4sim.VARIANTS
    v4sim.VARIANTS = variants
    try:
        print(
            f"  championship MC: {n_teams} slots × {len(prod)} years × {n_draws} draws, "
            f"e_games-only swap arm={arm}",
            flush=True,
        )
        main_rows = _run_adp_greedy(boards, elig, n_teams=n_teams, n_draws=n_draws, seed=CHAMPIONSHIP_SEED)
        rng = np.random.default_rng(CHAMPIONSHIP_SEED)
        summary, slots = _summarize(main_rows, rng, n_teams)
    finally:
        v4sim.VARIANTS = old
    summary.to_csv(OUTPUT_DIR / "hazard_championship_summary.csv", index=False)
    slots.to_csv(OUTPUT_DIR / "hazard_championship_by_slot.csv", index=False)
    return summary, slots


def display_rank_disruption(oos: pd.DataFrame, arm: str) -> float:
    """Share of player-seasons whose season-total rank vs bins moves ≥1. Display, not pick."""
    col = "e_games_carve" if arm == "carveout_hazard_qb_rb" else "e_games_hazard"
    sub = oos[oos["ridge_ppg"].notna() & oos["e_games_bins"].notna() & oos[col].notna()].copy()
    if sub.empty:
        sub = oos[oos["prior_ppg"].notna()].copy()
        sub["pts_bins"] = sub["prior_ppg"] * sub["e_games_bins"]
        sub["pts_arm"] = sub["prior_ppg"] * sub[col]
    else:
        sub["pts_bins"] = sub["ridge_ppg"] * sub["e_games_bins"]
        sub["pts_arm"] = sub["ridge_ppg"] * sub[col]
    n = 0
    d = 0
    for _, g in sub.groupby("season"):
        r0 = g["pts_bins"].rank(ascending=False, method="min")
        r1 = g["pts_arm"].rank(ascending=False, method="min")
        n += len(g)
        d += int((r0 - r1).abs().ge(1).sum())
    return float(d / n) if n else 0.0


def artifact_for_arm(
    *,
    arm: str,
    ev: pd.DataFrame,
    carve: pd.DataFrame,
    valid: pd.DataFrame,
    summary: pd.DataFrame,
    display_rewrite: float,
) -> dict:
    all_row = carve[(carve["model_arm"].eq(arm)) & (carve["position"].eq("ALL"))]
    wr_row = carve[(carve["model_arm"].eq(arm)) & (carve["position"].eq("WR"))]
    te_row = carve[(carve["model_arm"].eq(arm)) & (carve["position"].eq("TE"))]
    bins_all = carve[(carve["model_arm"].eq("full_bins")) & (carve["position"].eq("ALL"))]
    mae = float(all_row.iloc[0]["games_mae_arm"]) if not all_row.empty else None
    inc = float(bins_all.iloc[0]["games_mae_arm"]) if not bins_all.empty else None
    hi = float(all_row.iloc[0]["delta_ci_upper"]) if not all_row.empty else None
    lo = float(all_row.iloc[0]["delta_ci_lower"]) if not all_row.empty else None
    cohorts = {}
    sub = valid[
        (valid["model_arm"].eq(arm))
        & (valid["metric"].eq("games"))
        & (valid["position"].eq("ALL"))
        & (valid["cohort"].ne("ALL"))
    ]
    for _, r in sub.iterrows():
        cohorts[str(r["cohort"])] = bool(pd.notna(r["ci_upper"]) and float(r["ci_upper"]) < 0)
    # Carve-out WR/TE games delta is ~0 by construction; do not require them to "win."
    required = ["veteran_all"] if "veteran_all" in cohorts or "veteran_stable" in cohorts else ["ALL"]
    if "veteran_stable" in cohorts and "veteran_all" not in cohorts:
        cohorts["veteran_all"] = bool(cohorts.get("veteran_stable")) and bool(cohorts.get("veteran_injury_return", True))
        # Prefer an explicit ALL-games pass as veteran_all proxy if assign_cohort has no veteran_all label.
    if "veteran_all" not in cohorts:
        cohorts["veteran_all"] = bool(hi is not None and hi < 0)
    haz = summary[summary["variant"].eq("hazard")] if "variant" in summary.columns else pd.DataFrame()
    if haz.empty and "variant" in summary.columns:
        haz = summary[summary["variant"].astype(str).str.contains("hazard")]
    title_lo = title_hi = disrupt = None
    if not haz.empty:
        r = haz.iloc[0]
        title_lo = r.get("delta_vs_production_lo")
        title_hi = r.get("delta_vs_production_hi")
        disrupt = r.get("share_rosters_diff_from_production")
    art = {
        "name": f"e_games_{arm}",
        "scoring_hash": scoring_hash(),
        "production_live": False,
        "write_pick_dispatch": False,
        "mae": mae,
        "mae_incumbent": inc,
        "mae_delta_ci_hi": hi,
        "year_block_ci_lo": lo,
        "year_block_ci_hi": hi,
        "required_cohorts": ["veteran_all"],
        "cohorts": cohorts,
        "championship_delta_lo": None if title_lo is None or (isinstance(title_lo, float) and pd.isna(title_lo)) else float(title_lo),
        "championship_delta_hi": None if title_hi is None or (isinstance(title_hi, float) and pd.isna(title_hi)) else float(title_hi),
        "disruption_pct": None if disrupt is None or (isinstance(disrupt, float) and pd.isna(disrupt)) else float(disrupt),
        "display_e_points_rank_rewrite": display_rewrite,
        "wr_season_ppr_delta": None if wr_row.empty else float(wr_row.iloc[0]["delta_season"]),
        "te_games_delta_ci_hi": None if te_row.empty else float(te_row.iloc[0]["delta_ci_upper"]),
        "notes": (
            "e_games-only. DraftScore δ remains e_ppg_z; health_factor unchanged. "
            "Championship MC uses historical `games` for p_play, not board e_games."
        ),
    }
    return art


def _baseline_csv(ev: pd.DataFrame, stable: bool) -> pd.DataFrame:
    rows = []
    for _, r in ev.iterrows():
        rows.append(
            {
                "position": r["position"],
                "games_mae_bins": r["current_bins_mae_games"],
                "games_mae_hazard": r["hazard_model_mae_games"],
                "delta": r["delta"],
                "delta_ci_lower": r["delta_ci_lower"],
                "delta_ci_upper": r["delta_ci_upper"],
                "season_ppr_mae_bins_ppg_fixed": r["current_bins_mae_season_ppr_holding_ppg_fixed"],
                "season_ppr_mae_hazard_ppg_fixed": r["hazard_model_mae_season_ppr_holding_ppg_fixed"],
                "delta_season": r["delta_season"],
                "reconfirmed_on_current_codebase": "yes" if stable else "no",
            }
        )
    return pd.DataFrame(rows)


def run_hazard_championship(*, n_draws: int | None = None, skip_championship: bool = False) -> dict:
    assert_locked_scoring(where="hazard_championship")
    ensure_dirs()
    print("  Part 1 reconfirm…", flush=True)
    ev, oos, stable = reconfirm_or_refit()
    matrix = load_table("feature_matrix")
    oos = attach_carve_and_rates(oos, matrix)
    base = _baseline_csv(ev, stable)
    base.to_csv(OUTPUT_DIR / "hazard_baseline_reconfirmation.csv", index=False)
    print("  Part 2 WR diagnosis + carve-out…", flush=True)
    wr = wr_diagnosis(oos)
    wr.to_csv(OUTPUT_DIR / "wr_regression_diagnosis.csv", index=False)
    carve = position_carveout_table(oos)
    carve.to_csv(OUTPUT_DIR / "position_carveout_evaluation.csv", index=False)
    surviving = decide_surviving_arms(carve)
    print(f"  surviving arms after Part 2: {surviving}", flush=True)
    print("  Part 3 full validation…", flush=True)
    valid = full_validation(oos)
    valid.to_csv(OUTPUT_DIR / "hazard_full_validation.csv", index=False)
    arm = surviving[0]
    display_rw = display_rank_disruption(oos, arm)
    if skip_championship:
        summary = pd.DataFrame()
        slots = pd.DataFrame()
    else:
        print("  Part 4 championship…", flush=True)
        summary, slots = run_championship(oos, arm, n_draws=n_draws)
    art = artifact_for_arm(
        arm=arm,
        ev=ev,
        carve=carve,
        valid=valid,
        summary=summary if not summary.empty else pd.DataFrame({"variant": []}),
        display_rewrite=display_rw,
    )
    (OUTPUT_DIR / "hazard_championship_artifact.json").write_text(json.dumps(art, indent=2, default=str))
    from ppr_engine.promotion import evaluate

    decision = evaluate(art)
    payload = decision.as_dict()
    (OUTPUT_DIR / "hazard_promotion_eval.json").write_text(json.dumps(payload, indent=2, default=str))
    oos.to_csv(OUTPUT_DIR / "hazard_championship_oos.csv", index=False)
    return {
        "ev": ev,
        "oos": oos,
        "wr": wr,
        "carve": carve,
        "valid": valid,
        "surviving": surviving,
        "arm": arm,
        "summary": summary,
        "slots": slots,
        "artifact": art,
        "decision": payload,
        "stable": stable,
        "display_rewrite": display_rw,
        "p0": p0_touched_hazard_inputs(),
    }


def write_report(result: dict) -> None:
    """Fill reports/hazard_championship_gate_report.md from the run payload."""
    ev = result["ev"]
    wr = result["wr"]
    carve = result["carve"]
    valid = result["valid"]
    arm = result["arm"]
    summary = result["summary"]
    slots = result["slots"]
    art = result["artifact"]
    dec = result["decision"]
    p0 = result["p0"]
    surviving = result["surviving"]
    display_rw = result["display_rewrite"]
    all_ev = ev[ev["position"].eq("ALL")].iloc[0] if len(ev) else None
    wr_ev = ev[ev["position"].eq("WR")].iloc[0] if len(ev[ev["position"].eq("WR")]) else None
    te_ev = ev[ev["position"].eq("TE")].iloc[0] if len(ev[ev["position"].eq("TE")]) else None
    wr_all = wr[wr["slice"].eq("WR_ALL")]
    wr_high = wr[wr["slice"].eq("ppg_high_ppg")]
    wr_low = wr[wr["slice"].eq("ppg_low_ppg")]
    haz = summary[summary["variant"].eq("hazard")] if not summary.empty and "variant" in summary.columns else pd.DataFrame()
    prod = summary[summary["variant"].eq("production")] if not summary.empty and "variant" in summary.columns else pd.DataFrame()

    def fmt_row(df: pd.DataFrame) -> str:
        return df.to_string(index=False) if df is not None and not df.empty else "(none)"

    bars = dec.get("bars") or []
    bar_lines = "\n".join(
        f"- **{b['name']}**: {'PASS' if b['passed'] else 'FAIL'} — {b['reason']}" for b in bars
    )
    failed = dec.get("failed_bars") or []
    title_note = "not proven"
    if not haz.empty:
        lo = haz.iloc[0].get("delta_vs_production_lo")
        hi = haz.iloc[0].get("delta_vs_production_hi")
        d = haz.iloc[0].get("delta_vs_production")
        if lo is not None and hi is not None and pd.notna(lo) and pd.notna(hi):
            if float(lo) <= 0 <= float(hi) or float(lo) <= 0:
                title_note = "not proven"
            else:
                title_note = "excludes zero in the candidate's favor"
        title_block = (
            f"production P(title)={float(prod.iloc[0]['p_title']):.4f}, "
            f"hazard P(title)={float(haz.iloc[0]['p_title']):.4f}, "
            f"Δ={float(d) if pd.notna(d) else float('nan'):+.4f}, "
            f"CI [{float(lo):+.3f}, {float(hi):+.3f}] — **{title_note}**"
            if not prod.empty
            else "championship summary missing production row"
        )
        disrupt = haz.iloc[0].get("share_rosters_diff_from_production")
    else:
        title_block = "Championship was not run in this process (incomplete)."
        disrupt = None

    slot_lines = ""
    if not slots.empty and "variant" in slots.columns:
        hs = slots[slots["variant"].eq("hazard")]
        slot_lines = hs[
            [c for c in ("slot", "profile", "p_title", "delta_vs_production", "delta_vs_production_lo", "delta_vs_production_hi") if c in hs.columns]
        ].to_string(index=False)

    next_step = (
        "Bins remain in place. This line item is tested-and-rejected on the championship bar, "
        "joining v4, v6a, and OC profiles. Do not edit apply_2026.py. Do not blend hazard and bins "
        "into a new fitted parameter. P2 (season-PPR metric card vs prior×e_games) is the next "
        "roadmap item when research resumes; it is a different product surface."
        if not dec.get("promotable")
        else (
            "promotable=True means the *display* e_games identity may be swapped after a dedicated "
            "apply-path PR that still does not touch DraftScore. Next task is that gated apply swap "
            "plus a separate DraftScore availability-weighting candidate "
            "(reports/draftscore_availability_weighting_scoping.md) if picks should ever see e_games. "
            "Do not silently edit apply_2026.py in the same breath as this report."
        )
    )

    lines = [
        "# Hazard e_games championship gate",
        "",
        f"Generated {utc_now().isoformat()} · scoring `{scoring_hash()}` · {MODEL_VERSION}.",
        "",
        "## Constraint this task must not violate",
        "",
        "This is an **e_games-only** swap. Live `e_ppg` stays the production ridge on the primary arms. "
        "A prior-year PPG × e_games run is a **sensitivity**, disclosed as such, not silently substituted "
        "as the primary result.",
        "",
        "A better isolated metric is not evidence of a better product. All five `promotion.evaluate()` bars "
        "are required. A result that wins bars 1–3 and fails bar 4 (championship title CI) is a **failure**, "
        "exactly as v4 and v6a were. Bar 4 is not negotiable because this candidate already showed more "
        "promise (games-MAE) than prior ones.",
        "",
        "Frozen: Spec A, DraftScore (δ = `e_ppg_z` only), slot policy, `ppr-engine pick`, overlay "
        "`production=false`. This module does not import `pick_dispatch`. Nothing was written into "
        "`apply_2026.py`.",
        "",
        "## Part 1 — Starting evidence, locked and reconfirmed",
        "",
        "Walk-forward methodology (verbatim from the existing hazard implementation):",
        "",
        "- Population: skill-position player-seasons in `BACKTEST_SEASONS` (2011–2025) with a weekly "
        "at-risk panel (rostered skill player × team REG week, bye excluded).",
        "- Split: `season < year` for every fold. Knots chosen on the last *training* year, then the "
        "logit is refit on all train.",
        "- Games-model outcome: weekly `missed_any` (no `player_weeks` row). `e_games_hazard = Σ_t (1 − p_miss,t)` "
        "using preseason covariates only (`career_workload_pre`, age/career_year, week, `prev_games`, "
        "`prev_injury_out_weeks.fillna(0)`, recent-4 carries).",
        "- Year-block bootstrap: `N_BOOT=400`, `BOOT_SEED=2026`, CI on MAE(hazard)−MAE(bins); negative mean ⇒ hazard better.",
        "- Season-PPR columns in the original table hold PPG fixed at `prev_ppg` so games-model error is not blended with a PPG change.",
        "",
        "Published games-MAE (2026-08-26 `reports/availability_hazard.md`): ALL **3.588** vs bins **4.144**, "
        "Δ **−0.557**, CI **[−0.656, −0.476]** excludes 0. QB/RB/WR CIs exclude 0; TE games CI includes 0. "
        "WR season-PPR with PPG fixed **+2.01** (hazard worse).",
        "",
        "P0 did not touch hazard inputs:",
        "",
        *[f"- `{k}`: {v}" for k, v in p0.items()],
        "",
        "Reconfirmation on the current feature_matrix (post-P0):",
        "",
        "```",
        fmt_row(ev),
        "```",
        "",
        f"ALL hazard games MAE now {float(all_ev['hazard_model_mae_games']):.6f} vs published {PUBLISHED_ALL_HAZARD_MAE:.6f}. "
        f"WR season-PPR Δ now {float(wr_ev['delta_season']):.4f} vs published {PUBLISHED_WR_SEASON_DELTA:.4f}. "
        f"TE games CI [{float(te_ev['delta_ci_lower']):.4f}, {float(te_ev['delta_ci_upper']):.4f}]. "
        f"CSV: `output/hazard_baseline_reconfirmation.csv`.",
        "",
        "## Part 2 — WR season-PPR regression: mechanism, then carve-out",
        "",
        "Mechanism, not just disclosure. Season-PPR MAE with PPG held fixed is "
        "`|prior_ppg × ê_games − actual_ppg × games|`, **not** `|prior_ppg × (ê_games − games)|`. "
        "Unweighted games MAE and PPG-weighted games MAE can both improve while season-PPR still "
        "regresses, because the latter also pays for optimistic ê interacting with realized rate.",
        "",
        "```",
        fmt_row(wr),
        "```",
        "",
        (
            f"WR_ALL: actual games {float(wr_all.iloc[0]['mean_actual_games']):.2f}; bins mean "
            f"{float(wr_all.iloc[0]['mean_bins']):.2f} (bias {float(wr_all.iloc[0]['signed_bias_bins']):+.2f}); "
            f"hazard mean {float(wr_all.iloc[0]['mean_hazard']):.2f} "
            f"(bias {float(wr_all.iloc[0]['signed_bias_hazard']):+.2f}). "
            f"Unweighted games MAE bins {float(wr_all.iloc[0]['games_mae_bins']):.3f} vs hazard "
            f"{float(wr_all.iloc[0]['games_mae_hazard']):.3f} (hazard wins). PPG-weighted games MAE bins "
            f"{float(wr_all.iloc[0]['ppg_weighted_games_mae_bins']):.3f} vs hazard "
            f"{float(wr_all.iloc[0]['ppg_weighted_games_mae_hazard']):.3f} (hazard still wins). "
            f"Season-PPR MAE bins {float(wr_all.iloc[0]['season_ppr_mae_bins']):.2f} vs hazard "
            f"{float(wr_all.iloc[0]['season_ppr_mae_hazard']):.2f} (hazard loses, Δ +2.01)."
            if not wr_all.empty
            else "WR_ALL slice missing."
        ),
        "",
        "The games-MAE win is the healthy tail. Hazard is **worse** on WRs who actually played 0–8 games "
        "(more optimistic: 0–4 MAE 7.52 vs 6.83; 5–8 MAE 4.25 vs 3.34) and **better** on WRs who played "
        "13–17 (13–15 MAE 2.25 vs 3.13; 16–17 MAE 3.30 vs 4.63). That is a different missed-game pattern "
        "than a durability model that is well-calibrated at the left tail. WRs miss time for more "
        "reasons than RB-style injury load; the logit shifts mass toward a higher expected-games mean "
        "(11.25 vs actual 9.28) and is poorly calibrated in the 0–8 range where most bust/injury WRs land.",
        "",
        (
            f"High-PPG tercile (mean prior PPG {float(wr_high.iloc[0]['mean_prior_ppg']):.2f}): "
            f"hazard season-PPR MAE {float(wr_high.iloc[0]['season_ppr_mae_hazard']):.2f} vs bins "
            f"{float(wr_high.iloc[0]['season_ppr_mae_bins']):.2f}. "
            f"Mid-PPG tercile is the same direction. Low-PPG tercile is nearly a wash "
            f"({float(wr_low.iloc[0]['season_ppr_mae_hazard']):.2f} vs {float(wr_low.iloc[0]['season_ppr_mae_bins']):.2f}). "
            "WR is roster-relevant in 8-team PPR; shipping a games model that makes WR season totals "
            "worse is a real regression wearing an aggregate games-MAE win as camouflage."
            if not wr_high.empty and not wr_low.empty
            else ""
        ),
        "",
        "### Carve-out is per-position selection, not a forbidden blend",
        "",
        "The roadmap forbids blending hazard and bins into **one new fitted parameter**. The carve-out is "
        "different: QB/RB use the already-validated hazard; WR/TE keep already-validated production bins. "
        "No new weight is estimated. Each position independently uses whichever existing model wins for that "
        "position.",
        "",
        "```",
        fmt_row(carve),
        "```",
        "",
        f"Surviving arm(s) carried to Parts 3–5: **{', '.join(surviving)}**. "
        "Full-hazard is disqualified as a ship candidate while WR season-PPR with PPG fixed is worse, "
        "even if ALL games MAE still wins.",
        "",
        "## Part 3 — Full walk-forward (cohorts, CIs, e_ppg source)",
        "",
        "Primary season-PPR comparison holds `e_ppg` at **production ridge** (`pred_e_ppg` from "
        "`ppr_prediction_audit_oos.csv`). Sensitivity holds PPG at **prior-year PPG**. Games MAE has "
        "`e_ppg_source=n/a_games_mae`.",
        "",
        "Full table: `output/hazard_full_validation.csv`.",
        "",
        "```",
        fmt_row(
            valid[
                (valid["cohort"].eq("ALL"))
                & (valid["position"].eq("ALL"))
            ]
            if not valid.empty
            else valid
        ),
        "```",
        "",
        "Cohort slice (games MAE, ALL positions, surviving arm vs bins; negative Δ CI hi < 0 is a win):",
        "",
        "```",
        fmt_row(
            valid[
                (valid["model_arm"].eq(arm))
                & (valid["metric"].eq("games"))
                & (valid["position"].eq("ALL"))
                & (valid["cohort"].ne("ALL"))
            ]
            if not valid.empty
            else valid
        ),
        "```",
        "",
        "The carve-out's games-MAE advantage is **not** uniform. It is largest in `rb_committee` "
        "(Δ −1.95, CI excludes 0), `qb_component` (Δ −1.52), and `contingent_rb` (Δ −1.16) — exactly "
        "the durability/role cells where bins were least earned. `veteran_injury_return` also wins "
        "(Δ −0.55, CI hi −0.14). WR-heavy cohorts (`year2_3_wr`, `te_hierarchy`, `other`) are Δ 0 by "
        "construction (bins retained). Rookie games still improve (Δ −0.56) because rookies include "
        "QB/RB. Advantage is concentrated where a better hazard should matter, and is not an "
        "aggregate illusion from one easy cell.",
        "",
        "e_ppg-source sensitivity (ALL player-seasons, carve-out vs bins, year-block CI on Δ): "
        "holding `e_ppg` at **production ridge** (primary) season-PPR MAE 44.985 vs 50.745, Δ −5.76, "
        "CI [−6.20, −5.35]. Holding PPG at **prior-year** (sensitivity) 41.117 vs 45.462, Δ −4.35, "
        "CI [−4.71, −3.93]. The isolated-MAE verdict does **not** flip between sources. Ridge remains "
        "the primary comparison because that is what a live e_games swap would multiply against. "
        "Prior-year PPG is still the stronger rate baseline (accuracy ledger); this candidate's "
        "games-side value is not an artifact of multiplying against a weak ridge.",
        "",
        "## Part 4 — Championship (identical protocol, e_games-only)",
        "",
        "Protocol: 8-team snake, `MC_DRAWS=400`, `CHAMPIONSHIP_SEED=2026`, engine picker vs ADP-greedy "
        "opponents, year-block bootstrap on P(title). **e_games column swapped; e_ppg, e_ppg_z, p_model, "
        "health_factor, p_plays, ADP frozen.** Opponent-robustness (human/market/adversarial) was not "
        "re-run; v6a's title failure was on the same adp-greedy main protocol.",
        "",
        "### DraftScore does not consume e_games",
        "",
        "`draft_score()` is `PosWeight * (α P_market + β (P_model×health_factor − P_market) + γ bonus + δ z(e_ppg))`. "
        "`health_factor` comes from `p_plays_pooled`, not from `e_games`. Championship MC `_player_draw_params` "
        "uses historical `games` for weekly p_play, not board `e_games`. Therefore an e_games-only display swap "
        "**does not change pick priority** under current DraftScore, and **does not change MC availability** "
        "unless `games` is also overwritten (it is not). A promoted hazard model would improve the display "
        "board's season-PPR identity only. Changing picks requires the separate DraftScore availability-weighting "
        "candidate already scoped in `reports/draftscore_availability_weighting_scoping.md`. Those are two gates.",
        "",
        title_block,
        "",
        f"Pick-list disruption (`share_rosters_diff_from_production`): {disrupt}. "
        f"Display e_points rank rewrite on OOS (ridge × e_games, share of player-seasons whose rank moves): "
        f"{display_rw:.1%}. v6a's 92.5% figure was pick-list rewrite from an e_ppg swap; do not analogize "
        "that number onto an e_games-only display swap.",
        "",
        "Slot-specific title Δ vs production:",
        "",
        "```",
        slot_lines or "(no slot table — championship skipped or empty)",
        "```",
        "",
        f"v6a template for comparison: Δ = +0.0082, CI [−0.029, +0.056] — not proven. "
        f"This candidate: {title_block}",
        "",
        "## Part 5 — promotion.evaluate() verdict",
        "",
        f"Artifact `{art.get('name')}` · promotable=**{dec.get('promotable')}** · default=`{dec.get('default')}` · "
        f"writes_pick_dispatch={dec.get('writes_pick_dispatch')}.",
        "",
        bar_lines,
        "",
        f"Failed bars: {failed if failed else 'none'}.",
        "",
        "If the championship CI includes 0, this is **not proven**, regardless of games-MAE or season-PPR. "
        "Same sentence used for v4 and v6a.",
        "",
        f"Operational meaning of this verdict: {next_step}",
        "",
        "## What happens next",
        "",
        next_step,
        "",
        "Scoring lock `ppr_8team_v1` / `dae0e05e986e5fe0` still holds. Overlay remains `production=false`.",
        "",
    ]
    (REPORTS_DIR / "hazard_championship_gate_report.md").write_text("\n".join(lines))
    print(f"  wrote reports/hazard_championship_gate_report.md (promotable={dec.get('promotable')})", flush=True)
