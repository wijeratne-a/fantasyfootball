"""Rookie feature store. Separate from veteran prior_ppg persistence.

Does not import pick_dispatch. Does not write apply_2026 scores.
College box-score production is not in this repository; lineage records that as blocked.
The rookie incumbent is position × draft-round mean of historical first-year NFL
season PPR (walk-forward by draft class) — not prior_ppg, which rookies do not have.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ppr_engine.config import APPLY_SEASON, BACKTEST_SEASONS, SKILL_POSITIONS
from ppr_engine.ingest import load_table
from ppr_engine.org_features import draft_capital
from ppr_engine.paths import OUTPUT_DIR, ensure_dirs
from ppr_engine.scoring_spec import scoring_hash

MODEL_VERSION = "rookie_features_2026.08.28"
REQUIRED_HASH = "dae0e05e986e5fe0"

LINEAGE = [
    ("college_player_seasons.production", "cfbd/ncaa box", "player-season", "blocked", "not ingested"),
    ("draft_capital.draft_round", "nflverse draft_picks", "player", "yes_preseason", "available"),
    ("draft_capital.draft_overall", "nflverse draft_picks", "player", "yes_preseason", "available"),
    ("draft_capital.college_name", "nflverse draft_picks", "player", "yes_preseason", "name_only_not_production"),
    ("athletic_profile", "combine/pro day", "player", "blocked", "timing/coverage not documented in repo"),
    ("rookie_landing_context.team", "rosters/ADP", "player-season", "yes_preseason", "available as label"),
    ("rookie_landing_context.official_depth_chart", "nflverse depth_charts", "player-week", "stale_2026", "cache max historically 2024"),
    ("college_to_nfl_crosswalk", "draft_picks.gsis_id", "player", "yes_if_gsis", "unmatched remain missing"),
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _pid(s: pd.Series) -> pd.Series:
    out = s.fillna("").astype(str).str.strip()
    return out.where(~out.str.lower().isin(["", "nan", "none", "<na>"]), other="")


def round_bucket(rnd) -> str:
    r = pd.to_numeric(pd.Series([rnd]), errors="coerce").iloc[0]
    if pd.isna(r):
        return "udfa_or_unknown"
    r = int(r)
    if r <= 1:
        return "r1"
    if r == 2:
        return "r2"
    if r == 3:
        return "r3"
    return "r4plus_or_udfa"


def write_lineage() -> pd.DataFrame:
    rows = [
        {
            "field": a,
            "raw_source": b,
            "grain": c,
            "point_in_time_valid_for_forecast": d,
            "status": e,
            "scoring_hash": scoring_hash(),
        }
        for a, b, c, d, e in LINEAGE
    ]
    df = pd.DataFrame(rows)
    path = OUTPUT_DIR / "rookie_feature_lineage.csv"
    df.to_csv(path, index=False)
    return df


def load_draft() -> pd.DataFrame:
    try:
        raw = load_table("draft_picks")
    except FileNotFoundError:
        return pd.DataFrame()
    cap = draft_capital(raw)
    cap["player_id"] = _pid(cap["player_id"])
    return cap


def historical_first_year(matrix: pd.DataFrame, cap: pd.DataFrame) -> pd.DataFrame:
    """NFL seasons that are a player's first observed season / draft year."""
    m = matrix.copy()
    m["player_id"] = _pid(m["player_id"])
    m["season"] = pd.to_numeric(m["season"], errors="coerce")
    ye = pd.to_numeric(m.get("years_exp"), errors="coerce") if "years_exp" in m.columns else pd.Series(np.nan, index=m.index)
    first = m[ye.fillna(99).eq(0) | m.get("cohort", pd.Series("", index=m.index)).astype(str).eq("rookie")].copy()
    if cap is not None and not cap.empty and "player_id" in cap.columns:
        keep_cap = [c for c in ["player_id", "draft_year", "draft_round", "draft_overall"] if c in cap.columns]
        first = first.merge(cap[keep_cap], on="player_id", how="left")
    for col in ("draft_round", "draft_overall", "draft_year"):
        if col not in first.columns:
            first[col] = np.nan
    first["round_bucket"] = first["draft_round"].map(round_bucket)
    first["season_ppr"] = pd.to_numeric(first.get("ppg"), errors="coerce") * pd.to_numeric(first.get("games"), errors="coerce")
    return first


def walkforward_draft_capital_incumbent(first: pd.DataFrame) -> dict:
    """Rookie incumbent: pos × round_bucket mean season PPR from earlier draft classes."""
    if first.empty or "season" not in first.columns:
        return {"n": 0, "mae": None, "note": "no first-year rows"}
    seasons = pd.to_numeric(first["season"], errors="coerce")
    y = pd.to_numeric(first["season_ppr"], errors="coerce")
    pos = first["pos"].astype(str) if "pos" in first.columns else pd.Series("UNK", index=first.index)
    bucket = first["round_bucket"].astype(str)
    pred = pd.Series(np.nan, index=first.index, dtype=float)
    for year in sorted(seasons.dropna().unique()):
        train = first[(seasons < year) & y.notna()]
        hold = first[seasons == year]
        if train.empty or hold.empty:
            continue
        mu = train.groupby([train["pos"].astype(str), train["round_bucket"].astype(str)])["season_ppr"].mean()
        pos_mu = train.groupby(train["pos"].astype(str))["season_ppr"].mean()
        keys = list(zip(hold["pos"].astype(str), hold["round_bucket"].astype(str)))
        vals = []
        for p, b in keys:
            if (p, b) in mu.index and pd.notna(mu.loc[(p, b)]):
                vals.append(float(mu.loc[(p, b)]))
            elif p in pos_mu.index:
                vals.append(float(pos_mu.loc[p]))
            else:
                vals.append(np.nan)
        pred.loc[hold.index] = vals
    m = y.notna() & pred.notna() & first["pos"].isin(SKILL_POSITIONS)
    n = int(m.sum())
    mae = float((pred[m] - y[m]).abs().mean()) if n else None
    return {
        "n": n,
        "mae": mae,
        "note": "walk-forward pos×draft-round mean of first-year season PPR; not prior_ppg",
        "scoring_hash": scoring_hash(),
    }


def build_2026_rookie_board(board: pd.DataFrame, cap: pd.DataFrame, first: pd.DataFrame) -> pd.DataFrame:
    b = board.copy()
    b["player_id"] = _pid(b.get("player_id", pd.Series(dtype=str)))
    ye = pd.to_numeric(b.get("years_exp"), errors="coerce")
    matched = b.get("matched_history", pd.Series(True, index=b.index))
    if matched.dtype == object:
        matched = matched.astype(str).str.lower().isin(["true", "1", "yes"])
    prev = pd.to_numeric(b.get("prev_ppg", b.get("ppg_prior")), errors="coerce")
    is_rook = ye.fillna(99).eq(0) | (~matched.astype(bool)) | prev.isna()
    rook = b.loc[is_rook].copy()
    if cap is not None and not cap.empty and "player_id" in cap.columns:
        keep_cap = [c for c in ["player_id", "draft_year", "draft_round", "draft_overall"] if c in cap.columns]
        rook = rook.merge(cap[keep_cap], on="player_id", how="left")
    for col in ("draft_round", "draft_overall", "draft_year"):
        if col not in rook.columns:
            rook[col] = np.nan
    rook["round_bucket"] = rook["draft_round"].map(round_bucket)
    hist = first[pd.to_numeric(first["season"], errors="coerce").isin(list(BACKTEST_SEASONS))]
    mu = (
        hist.groupby([hist["pos"].astype(str), hist["round_bucket"].astype(str)])["season_ppr"].mean()
        if not hist.empty
        else pd.Series(dtype=float)
    )
    pos_mu = hist.groupby(hist["pos"].astype(str))["season_ppr"].mean() if not hist.empty else pd.Series(dtype=float)
    inc = []
    for _, r in rook.iterrows():
        key = (str(r.get("pos")), str(r.get("round_bucket")))
        if key in mu.index and pd.notna(mu.loc[key]):
            inc.append(float(mu.loc[key]))
        elif str(r.get("pos")) in pos_mu.index:
            inc.append(float(pos_mu.loc[str(r.get("pos"))]))
        else:
            inc.append(np.nan)
    rook["rookie_incumbent_season_ppr"] = inc
    rook["college_production_status"] = "missing_not_ingested"
    rook["role_scenario_conservative"] = "backup_or_limited_unknown"
    rook["role_scenario_central"] = "draft_capital_plus_landing_unknown"
    rook["role_scenario_opportunity"] = "not_an_arbitrary_ceiling"
    rook["scenario_weights_source"] = "unweighted_labels_only; no post-week-1 leakage"
    rook["forecast_as_of"] = f"{APPLY_SEASON}-preseason"
    rook["model_version"] = MODEL_VERSION
    rook["scoring_hash"] = scoring_hash()
    keep = [
        c
        for c in [
            "player_id",
            "name",
            "player_name",
            "pos",
            "team",
            "adp",
            "years_exp",
            "draft_year",
            "draft_round",
            "draft_overall",
            "round_bucket",
            "e_ppg",
            "e_games",
            "e_points",
            "rookie_incumbent_season_ppr",
            "college_production_status",
            "role_scenario_conservative",
            "role_scenario_central",
            "role_scenario_opportunity",
            "scenario_weights_source",
            "matched_history",
            "data_completeness",
            "forecast_as_of",
            "model_version",
            "scoring_hash",
        ]
        if c in rook.columns
    ]
    out = rook[keep].copy()
    if "player_name" not in out.columns and "name" in out.columns:
        out["player_name"] = out["name"]
    return out


def run_rookie_foundation(board: pd.DataFrame | None = None) -> dict:
    ensure_dirs()
    lin = write_lineage()
    cap = load_draft()
    try:
        matrix = load_table("feature_matrix")
    except FileNotFoundError:
        matrix = pd.DataFrame()
    first = historical_first_year(matrix, cap) if not matrix.empty else pd.DataFrame()
    inc = walkforward_draft_capital_incumbent(first) if not first.empty else {"n": 0, "mae": None, "note": "no matrix"}
    if board is None:
        bpath = OUTPUT_DIR / "board_2026_8.csv"
        board = pd.read_csv(bpath) if bpath.exists() else pd.DataFrame()
    rook_board = build_2026_rookie_board(board, cap, first) if not board.empty else pd.DataFrame()
    rook_path = OUTPUT_DIR / "rookie_forecast_board.csv"
    rook_board.to_csv(rook_path, index=False)
    return {
        "lineage_n": int(len(lin)),
        "incumbent": inc,
        "n_2026_rookies": int(len(rook_board)),
        "college_ingested": False,
        "generated_utc": utc_now().strftime("%Y-%m-%d %H:%M UTC"),
        "path": str(rook_path),
    }
