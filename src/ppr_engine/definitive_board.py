"""Display/reporting board: e_ppg × e_games with walk-forward residual ranges.

Does not write Spec A, DraftScore, slot policy, overlay, or pick. Does not refit
ridge/hazard/v6a. Residual quantiles come from the already-run walk-forward OOS
file (ppr_prediction_audit_oos.csv).
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ppr_engine.config import MIN_GAMES
from ppr_engine.paths import OUTPUT_DIR, ensure_dirs
from ppr_engine.projection_baseline import assign_cohort

REQUIRED_COLS = [
    "player_id",
    "player_name",
    "position",
    "adp",
    "e_ppg",
    "e_games",
    "e_points",
    "p10_e_points",
    "p50_e_points",
    "p90_e_points",
    "data_completeness_tier",
    "dominant_uncertainty_driver",
    "data_completeness_flags",
    "last_refreshed",
]

DRIVER_MAP = {
    "volume": "volume",
    "role_change": "role_availability",
    "role_rz_gap": "role_availability",
    "efficiency_under": "efficiency_vs_expected",
    "efficiency_over": "efficiency_vs_expected",
    "normal_variance": "efficiency_vs_expected",
}

MIN_Q_N = 80


def _num(s) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def residual_quantiles(oos: pd.DataFrame | None = None) -> pd.DataFrame:
    """Walk-forward residual P10/P50/P90 by cohort, then pos, then ALL.

    Residuals are actual − production prediction (ridge e_ppg × bins e_games).
    Eligible PPG residuals require games ≥ MIN_GAMES so a 2-game fluke does not
    set the range for a starter.
    """
    if oos is None:
        oos = pd.read_csv(OUTPUT_DIR / "ppr_prediction_audit_oos.csv")
    df = oos.copy()
    df["cohort"] = df["cohort"].astype(str)
    df["pos"] = df["pos"].astype(str)
    ppg = _num(df["ppg"])
    pred_ppg = _num(df["pred_e_ppg"])
    games = _num(df["games"])
    pred_g = _num(df["pred_e_games"])
    pts = _num(df["season_ppr"])
    pred_pts = _num(df["pred_prod_points"])
    elig = games.ge(MIN_GAMES) & ppg.notna() & pred_ppg.notna()
    df["resid_ppg"] = np.where(elig, ppg - pred_ppg, np.nan)
    df["resid_games"] = games - pred_g
    df["resid_points"] = pts - pred_pts

    rows = []

    def add(key_kind: str, key: str, sub: pd.DataFrame) -> None:
        for col, name in (
            ("resid_ppg", "e_ppg"),
            ("resid_games", "e_games"),
            ("resid_points", "e_points"),
        ):
            x = _num(sub[col]).dropna()
            if len(x) < (30 if key_kind == "ALL" else MIN_Q_N) and key_kind != "ALL":
                continue
            if len(x) < 30:
                continue
            rows.append(
                {
                    "key_kind": key_kind,
                    "key": key,
                    "quantity": name,
                    "n": int(len(x)),
                    "q10": float(np.quantile(x, 0.10)),
                    "q50": float(np.quantile(x, 0.50)),
                    "q90": float(np.quantile(x, 0.90)),
                }
            )

    add("ALL", "ALL", df)
    for pos, g in df.groupby("pos"):
        add("pos", str(pos), g)
    for coh, g in df.groupby("cohort"):
        add("cohort", str(coh), g)
    return pd.DataFrame(rows)


def _lookup_q(table: pd.DataFrame, quantity: str, cohort: str, pos: str) -> tuple[float, float, float, str]:
    """Return (q10, q50, q90, source_key) with fallback cohort → pos → ALL."""
    sub = table[table["quantity"].eq(quantity)]
    for kind, key in (("cohort", cohort), ("pos", pos), ("ALL", "ALL")):
        hit = sub[sub["key_kind"].eq(kind) & sub["key"].eq(key)]
        if len(hit):
            r = hit.iloc[0]
            return float(r["q10"]), float(r["q50"]), float(r["q90"]), f"{kind}:{key}"
    return 0.0, 0.0, 0.0, "none"


def last_year_explainability() -> pd.DataFrame:
    path = OUTPUT_DIR / "player_explainability_summary.csv"
    if not path.exists():
        return pd.DataFrame(columns=["player_id", "dominant_driver", "catchable_attribution", "cohort"])
    h = pd.read_csv(path)
    h["season"] = _num(h["season"])
    latest = h[h["season"].eq(h["season"].max())].copy()
    latest["player_id"] = latest["player_id"].astype(str)
    keep = [
        c
        for c in (
            "player_id",
            "dominant_driver",
            "catchable_attribution",
            "delta_actual_vs_expected",
            "cohort",
        )
        if c in latest.columns
    ]
    return latest[keep].drop_duplicates("player_id")


def _flag(v) -> bool:
    if v is True:
        return True
    if v is False or v is None:
        return False
    try:
        if pd.isna(v):
            return False
    except (TypeError, ValueError):
        pass
    return str(v).strip().lower() in ("true", "1", "yes")


def completeness_flags(row: pd.Series) -> str:
    bits = []
    if pd.isna(row.get("player_id")) or str(row.get("player_id")).strip() in ("", "nan"):
        bits.append("unmatched_gsis")
    mh = row.get("matched_history")
    if mh is False or str(mh).strip().lower() in ("false", "0"):
        bits.append("unmatched_history")
    if _flag(row.get("short_sample")):
        bits.append("short_sample")
    if _flag(row.get("limited_history")):
        bits.append("limited_history")
    if _flag(row.get("rookie_limited_history")):
        bits.append("rookie_limited_history")
    if _flag(row.get("team_change")):
        bits.append("team_change")
    if _flag(row.get("adp_vs_roster_conflict")):
        bits.append("adp_vs_roster_conflict")
    inj = _num(pd.Series([row.get("prev_injury_out_weeks")])).iloc[0]
    if pd.isna(inj) and str(row.get("matched_history")).lower() in ("true", "1"):
        bits.append("injury_unk")
    elif pd.isna(inj):
        bits.append("injury_uncovered")
    pos = str(row.get("pos") or "")
    if pos in ("WR", "TE") and pd.isna(row.get("prev_target_share")):
        bits.append("missing_target_share")
    if pos == "RB" and pd.isna(row.get("prev_backfield_touch_share")):
        bits.append("missing_touch_share")
    if pd.isna(row.get("prev_games")):
        bits.append("missing_prev_games")
    if row.get("data_completeness") == "low" or row.get("information_confidence") == "low":
        bits.append("info_low")
    return ";".join(bits) if bits else "complete"


def dominant_uncertainty(row: pd.Series, exp: pd.Series | None) -> str:
    conf = str(row.get("data_completeness") or row.get("information_confidence") or "")
    flags = str(row.get("data_completeness_flags") or "")
    if "unmatched_gsis" in flags or "rookie_limited_history" in flags or conf == "low":
        return "role_availability"
    if "adp_vs_roster_conflict" in flags or "team_change" in flags:
        return "role_availability"
    if exp is not None and pd.notna(exp.get("dominant_driver")):
        d = DRIVER_MAP.get(str(exp.get("dominant_driver")), str(exp.get("dominant_driver")))
        attr = str(exp.get("catchable_attribution") or "")
        if d == "efficiency_vs_expected" and "quarterback_or_scheme" in attr:
            return "efficiency_vs_expected"
        if d == "efficiency_vs_expected":
            return "efficiency_vs_expected"
        if d == "role_availability":
            return "role_availability"
        if d == "volume":
            # Volume was last year's driver; uncertainty may still be games.
            if pd.notna(row.get("prev_injury_out_weeks")) and float(row.get("prev_injury_out_weeks") or 0) >= 4:
                return "role_availability"
            return "volume"
        return d
    if str(row.get("year_2_or_3")).lower() in ("true", "1") or bool(row.get("new_qb_context")):
        return "role_availability"
    return "volume"


def build_definitive_board(
    board: pd.DataFrame | None = None,
    *,
    refreshed_at: str | None = None,
) -> pd.DataFrame:
    ensure_dirs()
    if board is None:
        board = pd.read_csv(OUTPUT_DIR / "board_2026_8.csv")
    qtab = residual_quantiles()
    qtab.to_csv(OUTPUT_DIR / "e_points_residual_quantiles.csv", index=False)
    from ppr_engine.calibrated_intervals import apply_board_intervals, calibration_quantiles_for_board, load_interval_panel

    try:
        cq = calibration_quantiles_for_board(load_interval_panel())
        interval_src = "walk_forward_split_conformal"
    except (OSError, FileNotFoundError, KeyError, ValueError):
        cq = None
        interval_src = "cohort_residual_fallback"
    exp = last_year_explainability()
    exp_map = exp.set_index("player_id") if len(exp) and "player_id" in exp.columns else None

    work = board.copy()
    if "career_year" not in work.columns:
        work["career_year"] = _num(work.get("years_exp"))
    work["cohort"] = assign_cohort(work)
    if cq is not None:
        work = apply_board_intervals(work, cq)

    now = refreshed_at or datetime.now(timezone.utc).isoformat()
    rows = []
    for _, r in work.iterrows():
        pos = str(r.get("pos") or "")
        coh = str(r.get("cohort") or "other")
        e_ppg = float(_num(pd.Series([r.get("e_ppg")])).iloc[0]) if pd.notna(r.get("e_ppg")) else np.nan
        e_games = float(_num(pd.Series([r.get("e_games")])).iloc[0]) if pd.notna(r.get("e_games")) else np.nan
        e_points = e_ppg * e_games if pd.notna(e_ppg) and pd.notna(e_games) else np.nan
        q10p, _, q90p, src_p = _lookup_q(qtab, "e_ppg", coh, pos)
        q10g, _, q90g, src_g = _lookup_q(qtab, "e_games", coh, pos)
        q10t, _, q90t, src_t = _lookup_q(qtab, "e_points", coh, pos)
        p10_ppg = e_ppg + q10p if pd.notna(e_ppg) else np.nan
        p90_ppg = e_ppg + q90p if pd.notna(e_ppg) else np.nan
        p10_g = float(np.clip(e_games + q10g, 2.0, 17.0)) if pd.notna(e_games) else np.nan
        p90_g = float(np.clip(e_games + q90g, 2.0, 17.0)) if pd.notna(e_games) else np.nan
        if cq is not None and pd.notna(r.get("p10_e_points")):
            p10_pts = float(r.get("p10_e_points"))
            p90_pts = float(r.get("p90_e_points"))
            src_t = interval_src
        else:
            p10_pts = max(0.0, e_points + q10t) if pd.notna(e_points) else np.nan
            p90_pts = max(0.0, e_points + q90t) if pd.notna(e_points) else np.nan
        pid = r.get("player_id")
        pid_s = None if pd.isna(pid) or str(pid).strip() in ("", "nan") else str(pid)
        erow = exp_map.loc[pid_s] if exp_map is not None and pid_s in exp_map.index else None
        if isinstance(erow, pd.DataFrame):
            erow = erow.iloc[0]
        flags = completeness_flags(r)
        tmp = r.copy()
        tmp["data_completeness_flags"] = flags
        driver = dominant_uncertainty(tmp, erow)
        dc_tier = r.get("data_completeness")
        if dc_tier is None or (isinstance(dc_tier, float) and pd.isna(dc_tier)):
            dc_tier = r.get("information_confidence")
        rows.append(
            {
                "player_id": pid_s or "",
                "player_name": r.get("name"),
                "position": pos,
                "adp": r.get("adp"),
                "e_ppg": None if pd.isna(e_ppg) else round(e_ppg, 3),
                "e_games": None if pd.isna(e_games) else round(e_games, 3),
                "e_points": None if pd.isna(e_points) else round(e_points, 1),
                "p10_e_ppg": None if pd.isna(p10_ppg) else round(p10_ppg, 3),
                "p90_e_ppg": None if pd.isna(p90_ppg) else round(p90_ppg, 3),
                "p10_e_games": None if pd.isna(p10_g) else round(p10_g, 3),
                "p90_e_games": None if pd.isna(p90_g) else round(p90_g, 3),
                "p10_e_points": None if pd.isna(p10_pts) else round(p10_pts, 1),
                "p50_e_points": None if pd.isna(e_points) else round(e_points, 1),
                "p90_e_points": None if pd.isna(p90_pts) else round(p90_pts, 1),
                "data_completeness_tier": dc_tier,
                "dominant_uncertainty_driver": driver,
                "data_completeness_flags": flags,
                "residual_cohort": coh,
                "residual_source": src_t,
                "team_change": bool(r.get("team_change")),
                "adp_vs_roster_conflict": bool(r.get("adp_vs_roster_conflict")),
                "n1_team": r.get("n1_team") or "",
                "roster26_team": r.get("roster26_team") or "",
                "overlay_applied_to_e_games": bool(r.get("overlay_applied_to_e_games")),
                "overlay_stated_e_games": r.get("overlay_stated_e_games"),
                "overlay_e_games_note": r.get("overlay_e_games_note") or "",
                "last_refreshed": now,
            }
        )
    out = pd.DataFrame(rows)
    extra = [c for c in out.columns if c not in REQUIRED_COLS]
    out = out[REQUIRED_COLS + extra]
    out.to_csv(OUTPUT_DIR / "definitive_player_board.csv", index=False)
    return out
