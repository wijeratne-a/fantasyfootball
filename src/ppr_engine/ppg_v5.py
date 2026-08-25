"""PPG v5: play-level xFP (weekly rollup) Stage 1 + data-truth audit. Research-only."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ppr_engine.config import (
    APPLY_SEASON,
    BACKTEST_SEASONS,
    FUM_LOST_PTS,
    INT_PTS,
    PASS_TD_PTS,
    PASS_YD_PTS,
    REC_PTS,
    REC_TD_PTS,
    REC_YD_PTS,
    RUSH_TD_PTS,
    RUSH_YD_PTS,
    SKILL_POSITIONS,
    TWO_PT_PTS,
)
from ppr_engine.ingest import load_table
from ppr_engine.names import norm_name
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.ppg_v4 import (
    K_VOL_GRID,
    REQUIRED_HASH,
    W_GRID,
    _choose_w,
    _metrics,
    _n,
    _pos_means,
    _rookie_volume_lookup,
    component_ppg,
    prepare_table,
    shrink_series,
    year_block_delta_ci,
)
from ppr_engine.scoring_spec import scoring_hash, scoring_spec

MODEL_VERSION = "ppg_v5_xfp_2026.08.24_research"
AIR_YARDS_COLS = ("pass_air_yards", "rec_air_yards")
# League hash dae0e05e986e5fe0 — completions/air yards are NOT scored.
XFP_COMPONENT_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("receptions_exp", REC_PTS),
    ("rec_yards_gained_exp", REC_YD_PTS),
    ("rec_touchdown_exp", REC_TD_PTS),
    ("rush_yards_gained_exp", RUSH_YD_PTS),
    ("rush_touchdown_exp", RUSH_TD_PTS),
    ("pass_yards_gained_exp", PASS_YD_PTS),
    ("pass_touchdown_exp", PASS_TD_PTS),
    ("pass_interception_exp", INT_PTS),
    ("pass_two_point_conv_exp", TWO_PT_PTS),
    ("rec_two_point_conv_exp", TWO_PT_PTS),
    ("rush_two_point_conv_exp", TWO_PT_PTS),
)
REQUIRED_WEEKLY_COLS = (
    "season",
    "week",
    "posteam",
    "player_id",
    "position",
    "pass_completions_exp",
    "pass_yards_gained_exp",
    "pass_touchdown_exp",
    "receptions_exp",
    "rec_yards_gained_exp",
    "rec_touchdown_exp",
    "rush_yards_gained_exp",
    "rush_touchdown_exp",
    "pass_air_yards",
    "rec_air_yards",
)
BROKEN_2026_NAMES = [
    "Jeremiyah Love",
    "Carnell Tate",
    "Jadarian Price",
    "Jonathon Brooks",
    "Jordyn Tyson",
    "Makai Lemon",
    "KC Concepcion",
    "Denzel Boston",
    "Jordan James",
    "De'Zhaun Stribling",
    "Cyrus Allen",
    "Kaelon Black",
    "Mike Washington Jr.",
    "Jonah Coleman",
    "Malachi Fields",
    "Tank Dell",
    "Fernando Mendoza",
    "Travis Hunter",
    "MarShawn Lloyd",
    "Omar Cooper Jr.",
    "Brandon Aiyuk",
    "Kenyon Sadiq",
    "Antonio Williams",
    "Emmett Johnson",
    "Germie Bernard",
    "Kaden Wetjen",
    "Caleb Douglas",
]
ELITE_VETERAN_NAMES = (
    "Derrick Henry",
    "Jonathan Taylor",
    "Christian McCaffrey",
    "Trey McBride",
)
SMALL_SAMPLE_PLAYS = 20


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def confirm_scoring() -> str:
    h = scoring_hash()
    if h != REQUIRED_HASH:
        raise SystemExit(f"Scoring hash mismatch: code={h} required={REQUIRED_HASH}. spec={scoring_spec()}")
    return h


def _pid(s: pd.Series) -> pd.Series:
    out = s.fillna("").astype(str).str.strip()
    return out.where(~out.str.lower().isin(["", "nan", "none", "<na>"]), other="")


def is_nfl_gsis(val: object) -> bool:
    s = str(val or "").strip()
    return bool(pd.Series([s]).str.fullmatch(r"00-\d{7}").iloc[0])


def league_xfp_from_components(df: pd.DataFrame) -> pd.Series:
    """Score weekly _exp fields with this league's weights. Air yards excluded."""
    total = pd.Series(0.0, index=df.index, dtype=float)
    for col, weight in XFP_COMPONENT_WEIGHTS:
        total = total + weight * _n(df, col).fillna(0.0)
    return total


def load_weekly_xfp() -> pd.DataFrame:
    opp = load_table("ff_opportunity").copy()
    opp["season"] = pd.to_numeric(opp["season"], errors="coerce")
    opp["week"] = pd.to_numeric(opp["week"], errors="coerce")
    opp["player_id"] = _pid(opp["player_id"])
    opp = opp[opp["player_id"].ne("")].copy()
    opp["xfp_league"] = league_xfp_from_components(opp)
    opp["plays_proxy"] = (
        _n(opp, "pass_attempt").fillna(0)
        + _n(opp, "rush_attempt").fillna(0)
        + _n(opp, "rec_attempt").fillna(0)
    )
    opp["rec_exp_pts"] = (
        REC_PTS * _n(opp, "receptions_exp").fillna(0)
        + REC_YD_PTS * _n(opp, "rec_yards_gained_exp").fillna(0)
        + REC_TD_PTS * _n(opp, "rec_touchdown_exp").fillna(0)
    )
    return opp


def season_xfp_table() -> pd.DataFrame:
    """Player-season xFP using the same REG weeks as player_weeks (v4 games source)."""
    opp = load_weekly_xfp()
    weeks = load_table("player_weeks").copy()
    weeks["season"] = pd.to_numeric(weeks["season"], errors="coerce")
    weeks["week"] = pd.to_numeric(weeks["week"], errors="coerce")
    weeks["player_id"] = _pid(weeks["player_id"])
    keys = weeks.loc[weeks["player_id"].ne(""), ["season", "week", "player_id"]].drop_duplicates()
    keep = [
        "season",
        "week",
        "player_id",
        "xfp_league",
        "plays_proxy",
        "rec_exp_pts",
        "total_fantasy_points_exp",
        "pass_air_yards",
        "rec_air_yards",
    ]
    keep = [c for c in keep if c in opp.columns or c in ("xfp_league", "plays_proxy", "rec_exp_pts")]
    j = keys.merge(opp[keep], on=["season", "week", "player_id"], how="left")
    j["xfp_present"] = j["xfp_league"].notna()
    g = j.groupby(["season", "player_id"], dropna=False)
    out = g.agg(
        xfp_sum=("xfp_league", "sum"),
        xfp_weeks=("xfp_present", "sum"),
        xfp_plays=("plays_proxy", "sum"),
        rec_exp_pts_sum=("rec_exp_pts", "sum"),
        src_exp_sum=("total_fantasy_points_exp", "sum"),
        rec_air_sum=("rec_air_yards", "sum"),
        pass_air_sum=("pass_air_yards", "sum"),
        player_weeks=("week", "size"),
    ).reset_index()
    out["xfp_status"] = np.where(out["xfp_weeks"].eq(0), "missing", "observed")
    out.loc[out["xfp_status"].eq("observed") & out["xfp_sum"].fillna(0).abs().lt(1e-9), "xfp_status"] = "zero_opportunity"
    out.loc[out["xfp_status"].eq("missing"), "xfp_sum"] = np.nan
    out.loc[out["xfp_status"].eq("missing"), "xfp_plays"] = np.nan
    return out


def attach_xfp(hist: pd.DataFrame) -> pd.DataFrame:
    out = hist.copy()
    out["player_id"] = _pid(out["player_id"])
    out["season"] = pd.to_numeric(out["season"], errors="coerce")
    xfp = season_xfp_table()
    out = out.merge(xfp, on=["season", "player_id"], how="left")
    games = _n(out, "games").replace(0, np.nan)
    out["xfp_ppg"] = _n(out, "xfp_sum") / games
    out["fpoe_ppg"] = _n(out, "ppg") - out["xfp_ppg"]
    out["xfp_small_sample"] = _n(out, "xfp_plays").fillna(0).lt(SMALL_SAMPLE_PLAYS) & out["xfp_status"].eq("observed")
    out = out.sort_values(["player_id", "season"])
    for c in ("xfp_ppg", "fpoe_ppg", "xfp_plays", "xfp_sum", "xfp_weeks", "xfp_small_sample"):
        out[f"lag_{c}"] = out.groupby("player_id")[c].shift(1)
    out["lag_xfp_status"] = out.groupby("player_id")["xfp_status"].shift(1)
    return out


def _table_info(name: str) -> dict:
    try:
        df = load_table(name)
    except FileNotFoundError:
        return {"name": name, "exists": False, "n": 0, "seasons": [], "cols": []}
    seasons: list[int] = []
    if not df.empty and "season" in df.columns:
        seasons = sorted(pd.to_numeric(df["season"], errors="coerce").dropna().astype(int).unique().tolist())
    return {"name": name, "exists": True, "n": int(len(df)), "seasons": seasons, "cols": list(df.columns)}


def run_cache_audit() -> dict:
    """Part A.1 / B.1 cache grain, coverage, scoring-match. No model code."""
    ensure_dirs()
    opp = load_table("ff_opportunity")
    info = {
        "n_rows": int(len(opp)),
        "n_cols": int(opp.shape[1]),
        "has_play_id": "play_id" in opp.columns,
        "grain": "player-team-week" if "week" in opp.columns and "play_id" not in opp.columns else "unknown",
        "seasons": sorted(pd.to_numeric(opp.get("season"), errors="coerce").dropna().astype(int).unique().tolist()) if not opp.empty else [],
        "required_present": [c for c in REQUIRED_WEEKLY_COLS if c in opp.columns],
        "required_missing": [c for c in REQUIRED_WEEKLY_COLS if c not in opp.columns],
        "null_player_id": int(opp["player_id"].isna().sum()) if "player_id" in opp.columns else None,
        "week_max": float(pd.to_numeric(opp["week"], errors="coerce").max()) if "week" in opp.columns else None,
        "ingest": 'nfl.load_ff_opportunity([season], stat_type="weekly") only; pbp_pass/pbp_rush not cached',
    }
    weekly = load_weekly_xfp()
    src = _n(weekly, "total_fantasy_points_exp")
    diff = (weekly["xfp_league"] - src).abs()
    info["scoring_mean_abs_diff"] = float(diff.mean())
    info["scoring_p99_abs_diff"] = float(diff.quantile(0.99))
    info["scoring_corr"] = float(weekly["xfp_league"].corr(src))
    info["scoring_share_lt_0_05"] = float((diff < 0.05).mean())
    qb = weekly[weekly.get("position", pd.Series(index=weekly.index)).eq("QB")]
    info["qb_weeks"] = int(len(qb))
    info["qb_pass_and_rush_frac"] = float(
        ((_n(qb, "pass_attempt") > 0) & (_n(qb, "rush_attempt") > 0)).mean()
    ) if len(qb) else np.nan
    info["qb_mean_pass_fp_exp"] = float(_n(qb, "pass_fantasy_points_exp").mean()) if len(qb) else np.nan
    info["qb_mean_rush_fp_exp"] = float(_n(qb, "rush_fantasy_points_exp").mean()) if len(qb) else np.nan
    others = {n: _table_info(n) for n in (
        "player_weeks", "pbp_slim", "ngs", "depth_charts", "pfr_advstats",
        "snap_counts", "draft_picks", "draft_capital", "adp_8team_ppr",
        "feature_matrix", "participation_dropbacks",
    )}
    info["other_tables"] = others
    v4_last = max(BACKTEST_SEASONS)
    cache_last = max(info["seasons"]) if info["seasons"] else None
    info["coverage_gap_vs_v4"] = None if cache_last is not None and cache_last >= v4_last else {
        "v4_last": v4_last, "cache_last": cache_last
    }
    lines = [
        "# ff_opportunity cache audit",
        "",
        f"Generated {utc_now().isoformat()} for `{MODEL_VERSION}`.",
        "This file is a data-truth document. No PPG-v5 model numbers live here.",
        "",
        "## Grain",
        f"- Cached table: `data/cache/ff_opportunity.parquet` via `load_table('ff_opportunity')`.",
        f"- Shape: **{info['n_rows']:,} × {info['n_cols']}**.",
        f"- Grain: **{info['grain']}**. `play_id` present: **{info['has_play_id']}**.",
        f"- Ingest path: `{info['ingest']}`.",
        "- Play-level `pbp_pass` / `pbp_rush` (`ep_pbp_pass` / `ep_pbp_rush`) are **not cached**. xfp_ppg cannot be rebuilt finer than weekly.",
        "- Do not reverse-engineer play-level detail from weekly aggregates.",
        "",
        "## Required weekly columns",
        f"- Present: {', '.join(info['required_present']) or '(none)'}.",
        f"- Missing: {', '.join(info['required_missing']) or '(none)'}.",
        f"- Null `player_id` rows (dropped before scoring): {info['null_player_id']:,}.",
        "",
        "## Date range",
        f"- Cached seasons: **{info['seasons'][0] if info['seasons'] else 'n/a'}–{info['seasons'][-1] if info['seasons'] else 'n/a'}** (inclusive).",
        "- Reference XGBoost training window in ffopportunity docs is 2006–2020; weekly *releases* extend further. Trust the cache, not the doc.",
        "- 2006–2009 weekly exists upstream but is **not in this cache** (ingest `SEASONS` starts 2010). Harmless for v4/v5 folds (2011–2025).",
        f"- Walk-forward last season is {v4_last}. Coverage gap vs v4: **{'none' if info['coverage_gap_vs_v4'] is None else info['coverage_gap_vs_v4']}**.",
        f"- `week` max in cache is {info['week_max']:.0f} (includes postseason). v5 scores only weeks that exist in `player_weeks` (REG; week≤17 through 2020, week≤18 from 2021).",
        "",
        "## Scoring system match (hash `dae0e05e986e5fe0`)",
        "Recomputed `xfp_league` from raw `_exp` components × this league's weights vs source `total_fantasy_points_exp`:",
        f"- mean |diff| = {info['scoring_mean_abs_diff']:.5f}; p99 = {info['scoring_p99_abs_diff']:.5f}; corr = {info['scoring_corr']:.6f}; share |diff|<0.05 = {info['scoring_share_lt_0_05']:.4f}.",
        "- Match is rounding-level. v5 still **recomputes from components** and does not treat the pre-scored column as the sole source.",
        "- Air yards (`pass_air_yards`, `rec_air_yards`) are excluded from the point sum. They feed the source yards-exp model internally; adding them again would double-count.",
        f"- `pass_completions_exp` is **not** a PPR-scoring input (completions do not score).",
        "",
        "## QB dual-role",
        f"- QB weekly rows: {info['qb_weeks']:,}. Fraction with both pass and rush attempts: {info['qb_pass_and_rush_frac']:.3f}.",
        f"- Mean `pass_fantasy_points_exp` = {info['qb_mean_pass_fp_exp']:.2f}; mean `rush_fantasy_points_exp` = {info['qb_mean_rush_fp_exp']:.2f}.",
        "- Weekly rollup already stores pass-model and rush-model expectations on the same player-week. A rushing QB's xfp_ppg sums both.",
        "",
        "## Other caches touched by this build",
    ]
    for n, t in others.items():
        if not t["exists"]:
            lines.append(f"- `{n}`: **missing**.")
            continue
        rng = f"{t['seasons'][0]}–{t['seasons'][-1]}" if t["seasons"] else "no season col"
        lines.append(f"- `{n}`: {t['n']:,} rows, seasons {rng}.")
    pfr = others["pfr_advstats"]
    if pfr["n"] == 0:
        lines.append("- **Defect:** `pfr_advstats` is an empty parquet (0 rows). v5 does not use it; still a cache lie if any later model assumes PFR advanced stats exist.")
    dc = others["depth_charts"]
    if dc["seasons"] and max(dc["seasons"]) < 2025:
        lines.append(f"- **Defect:** `depth_charts` last season is {max(dc['seasons'])} (no 2025). 2026 depth-chart wiring cannot use a current chart from this cache.")
    lines += [
        "",
        "## Safe date range for xfp_ppg",
        "**2010–2025 regular-season player-weeks that exist in `player_weeks`.** No interpolation or forward-fill for uncovered seasons. None required for the v4 walk-forward window.",
        "",
        "## Limitation",
        "Play-level expected-points tables are absent. Blocking-snap contamination cannot be proven at the snap; it is inferred from weekly presence/absence and rec_exp on high-snap / zero-target weeks (Part B.2).",
    ]
    path = OUTPUT_DIR / "ffopportunity_cache_audit.md"
    path.write_text("\n".join(lines) + "\n")
    info["path"] = str(path)
    return info


def run_field_truth(cache_info: dict) -> pd.DataFrame:
    rows = [
        {
            "field_name": "ff_opportunity grain",
            "source_table": "ff_opportunity",
            "claimed_meaning": "may be play-level ep_pbp_pass/rush or weekly ep_weekly",
            "verified_meaning": "weekly player-team-week rollup only; no play_id; ingest stat_type=weekly",
            "scoring_system_match": "n/a",
            "coverage_verified": f"{cache_info['seasons'][0]}-{cache_info['seasons'][-1]}" if cache_info["seasons"] else "empty",
            "denominator_verified": "week includes 19-22 postseason in raw cache; v5 filters to player_weeks REG",
            "mismatch_found": True,
            "severity": "material",
            "fix_required": "document limitation; do not reverse-engineer play-level; filter to REG weeks",
        },
        {
            "field_name": "total_fantasy_points_exp",
            "source_table": "ff_opportunity",
            "claimed_meaning": "source pre-scored expected fantasy points",
            "verified_meaning": "PPR 1/0.1/6 rec, 0.1/6 rush, 0.04/4/-2 pass, +2 two-point; rush exp omits fumble expectation",
            "scoring_system_match": f"yes (mean|diff|={cache_info['scoring_mean_abs_diff']:.4f} vs league recompute); still recompute",
            "coverage_verified": f"n={cache_info['n_rows']}",
            "denominator_verified": "weekly sum, not per-game",
            "mismatch_found": False,
            "severity": "cosmetic",
            "fix_required": "v5 uses component recompute; production _join_opportunity still overwrites homemade xfp with this sum including extra weeks",
        },
        {
            "field_name": "pass_air_yards / rec_air_yards",
            "source_table": "ff_opportunity",
            "claimed_meaning": "air yards context",
            "verified_meaning": "informational; already inside rec_yards_gained_exp via complete_pass_exp*(yac_exp+air_yards); NOT a scoring addend",
            "scoring_system_match": "n/a (excluded from xfp_ppg)",
            "coverage_verified": "present",
            "denominator_verified": "n/a",
            "mismatch_found": False,
            "severity": "cosmetic",
            "fix_required": "keep excluded from the scoring sum",
        },
        {
            "field_name": "*_exp fields",
            "source_table": "ff_opportunity",
            "claimed_meaning": "model-predicted expectations from ffopportunity XGBoost (trained 2006-2020)",
            "verified_meaning": "weekly sums of play-level XGBoost expectations; not realized stats. Source models stale vs 2021-2025 usage (see bias audit)",
            "scoring_system_match": "components are in stat units (receptions, yards, TDs), not pre-weighted except total_fantasy_points_exp",
            "coverage_verified": "2010-2025 weekly in cache",
            "denominator_verified": "n/a",
            "mismatch_found": False,
            "severity": "material",
            "fix_required": "treat as someone else's precomputed predictions, not a model we trained",
        },
        {
            "field_name": "games / games_active",
            "source_table": "player_seasons via scoring.aggregate_seasons",
            "claimed_meaning": "weeks with attempts+carries+targets>0, else snap weeks",
            "verified_meaning": "confirmed in scoring.aggregate_seasons; v4 lag_games uses this; v5 xfp_ppg uses the same games column",
            "scoring_system_match": "n/a",
            "coverage_verified": "2010-2025",
            "denominator_verified": True,
            "mismatch_found": False,
            "severity": "cosmetic",
            "fix_required": "none if v5 divides by hist.games and numerators from player_weeks keys",
        },
        {
            "field_name": "xfp (production)",
            "source_table": "feature_matrix / features._join_opportunity",
            "claimed_meaning": "often read as PFF or ffopportunity xFP",
            "verified_meaning": "homemade pbp_features._xfp_* curve, overwritten by sum(total_fantasy_points_exp) including postseason weeks when cache exists",
            "scoring_system_match": "source total matches league within rounding, but week filter does not match v4 games",
            "coverage_verified": "2010-2025",
            "denominator_verified": False,
            "mismatch_found": True,
            "severity": "material",
            "fix_required": "do not reuse production xfp for v5; new fields xfp_ppg/fpoe_ppg. Production frozen — do not patch _join_opportunity in this branch",
        },
        {
            "field_name": "route_participation",
            "source_table": "feature_matrix",
            "claimed_meaning": "routes",
            "verified_meaning": "snap% × team dropbacks (relabeled snap_proxy in v4); not true routes",
            "scoring_system_match": "n/a",
            "coverage_verified": "see v4 route_field_relabel_map.csv",
            "denominator_verified": True,
            "mismatch_found": True,
            "severity": "cosmetic",
            "fix_required": "already tagged in v4; v5 Stage 1 does not use it",
        },
        {
            "field_name": "pfr_advstats",
            "source_table": "pfr_advstats",
            "claimed_meaning": "PFR advanced season stats",
            "verified_meaning": "empty parquet (0 rows)",
            "scoring_system_match": "n/a",
            "coverage_verified": "none",
            "denominator_verified": "n/a",
            "mismatch_found": True,
            "severity": "material",
            "fix_required": "do not use; re-ingest if a later model needs PFR",
        },
        {
            "field_name": "depth_charts",
            "source_table": "depth_charts",
            "claimed_meaning": "weekly depth charts through current season",
            "verified_meaning": f"seasons {cache_info['other_tables']['depth_charts']['seasons'][:1]}-{cache_info['other_tables']['depth_charts']['seasons'][-1:]}" if cache_info["other_tables"]["depth_charts"]["seasons"] else "empty",
            "scoring_system_match": "n/a",
            "coverage_verified": "ends 2024; 2025 missing",
            "denominator_verified": "n/a",
            "mismatch_found": True,
            "severity": "material",
            "fix_required": "2026 rookie wiring uses draft_picks, not depth charts",
        },
        {
            "field_name": "ngs",
            "source_table": "ngs",
            "claimed_meaning": "Next Gen Stats tracking",
            "verified_meaning": "passing/receiving/rushing NGS; not is_true_route; 2016-2025",
            "scoring_system_match": "n/a",
            "coverage_verified": str(cache_info["other_tables"]["ngs"]["seasons"][:1] + cache_info["other_tables"]["ngs"]["seasons"][-1:] if cache_info["other_tables"]["ngs"]["seasons"] else []),
            "denominator_verified": "n/a",
            "mismatch_found": False,
            "severity": "cosmetic",
            "fix_required": "v5 does not use NGS",
        },
        {
            "field_name": "adp_8team_ppr",
            "source_table": "adp_8team_ppr",
            "claimed_meaning": "8-team PPR ADP",
            "verified_meaning": "ADP snapshot used by board_2026; not a PPG label",
            "scoring_system_match": "n/a",
            "coverage_verified": "present",
            "denominator_verified": "n/a",
            "mismatch_found": False,
            "severity": "cosmetic",
            "fix_required": "none",
        },
    ]
    tab = pd.DataFrame(rows)
    tab.to_csv(OUTPUT_DIR / "ppg_v5_field_truth_table.csv", index=False)
    return tab


def run_bias_audit(hist: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # Era drift of fpoe_ppg
    use = hist[hist["xfp_status"].eq("observed") & hist["fpoe_ppg"].notna() & hist["pos"].isin(SKILL_POSITIONS)]
    by_s = use.groupby(pd.to_numeric(use["season"], errors="coerce"))["fpoe_ppg"].agg(["mean", "median", "size"])
    seasons = [int(s) for s in by_s.index if pd.notna(s)]
    if len(seasons) >= 4:
        x = np.array(seasons, dtype=float)
        y = by_s.loc[seasons, "mean"].to_numpy(dtype=float)
        slope = float(np.polyfit(x, y, 1)[0])
    else:
        slope = np.nan
    pre = use[pd.to_numeric(use["season"], errors="coerce") <= 2020]["fpoe_ppg"]
    post = use[pd.to_numeric(use["season"], errors="coerce") >= 2021]["fpoe_ppg"]
    rows.append(
        {
            "check": "era_drift_fpoe_ppg",
            "cohort": "league_skill",
            "n": int(len(use)),
            "stat": "mean_fpoe_slope_per_season",
            "value": slope,
            "note": (
                f"mean fpoe 2010-2020={float(pre.mean()):.3f} (n={int(pre.notna().sum())}); "
                f"2021-2025={float(post.mean()):.3f} (n={int(post.notna().sum())}). "
                "Positive slope => players beat a stale xFP model over time."
            ),
            "severity": "material" if pd.notna(slope) and abs(slope) > 0.02 else "cosmetic",
        }
    )
    for pos in SKILL_POSITIONS:
        sub = use[use["pos"].eq(pos)]
        rows.append(
            {
                "check": "position_conditional_bias",
                "cohort": pos,
                "n": int(len(sub)),
                "stat": "mean_fpoe_ppg",
                "value": float(sub["fpoe_ppg"].mean()) if len(sub) else np.nan,
                "note": "nonzero mean for a whole position is a structural blind spot in the source model",
                "severity": "material" if len(sub) and abs(float(sub["fpoe_ppg"].mean())) > 0.25 else "cosmetic",
            }
        )

    # Selection: xfp plays vs pbp involvement
    try:
        pbp = load_table("pbp_slim")
        pid_cols = [c for c in ("passer_player_id", "rusher_player_id", "receiver_player_id", "passer_id", "rusher_id", "receiver_id") if c in pbp.columns]
        if pid_cols:
            pbp = pbp.copy()
            pbp["season"] = pd.to_numeric(pbp["season"], errors="coerce")
            frames = []
            for c in pid_cols:
                t = pbp[["season", c]].rename(columns={c: "player_id"})
                t["player_id"] = _pid(t["player_id"])
                t = t[t["player_id"].ne("")]
                frames.append(t)
            long = pd.concat(frames, ignore_index=True)
            pbp_n = long.groupby(["season", "player_id"]).size().rename("pbp_involvement_plays")
            cmp = hist.merge(pbp_n.reset_index(), on=["season", "player_id"], how="left")
            both = cmp[cmp["xfp_plays"].notna() & cmp["pbp_involvement_plays"].notna() & cmp["pos"].isin(SKILL_POSITIONS)]
            ratio = (_n(both, "xfp_plays") / _n(both, "pbp_involvement_plays").replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
            rows.append(
                {
                    "check": "selection_bias_xfp_vs_pbp",
                    "cohort": "skill_with_both",
                    "n": int(len(both)),
                    "stat": "median_xfp_plays_over_pbp_involvement",
                    "value": float(ratio.median()) if ratio.notna().any() else np.nan,
                    "note": "plays_proxy is attempts+targets+rushes, not all PBP involvement; ratio << 1 is expected. Flag only if many high-PBP seasons have xfp_status=missing.",
                    "severity": "cosmetic",
                }
            )
            miss = cmp[cmp["pos"].isin(SKILL_POSITIONS) & cmp["xfp_status"].fillna("missing").eq("missing") & _n(cmp, "pbp_involvement_plays").gt(20)]
            rows.append(
                {
                    "check": "selection_bias_missing_xfp_with_pbp",
                    "cohort": "skill",
                    "n": int(len(miss)),
                    "stat": "n_player_seasons",
                    "value": int(len(miss)),
                    "note": "player-seasons with >20 PBP involvement plays but no ff_opportunity weekly rows after REG join",
                    "severity": "material" if len(miss) > 50 else "cosmetic",
                }
            )
    except FileNotFoundError:
        rows.append(
            {
                "check": "selection_bias_xfp_vs_pbp",
                "cohort": "all",
                "n": 0,
                "stat": "unavailable",
                "value": np.nan,
                "note": "pbp_slim missing",
                "severity": "material",
            }
        )

    # Blocking-snap contamination (weekly grain)
    snaps = load_table("snap_counts")
    snaps = snaps.copy()
    snaps["season"] = pd.to_numeric(snaps["season"], errors="coerce")
    snaps["week"] = pd.to_numeric(snaps["week"], errors="coerce")
    if "game_type" in snaps.columns:
        snaps = snaps[snaps["game_type"].astype(str).str.upper().eq("REG")]
    te_snaps = snaps[snaps["position"].astype(str).str.upper().isin(["TE"])].copy()
    te_snaps["offense_snaps"] = pd.to_numeric(te_snaps.get("offense_snaps"), errors="coerce")
    # player_weeks targets
    weeks = load_table("player_weeks").copy()
    weeks["season"] = pd.to_numeric(weeks["season"], errors="coerce")
    weeks["week"] = pd.to_numeric(weeks["week"], errors="coerce")
    weeks["player_id"] = _pid(weeks["player_id"])
    name_col = "player_display_name" if "player_display_name" in weeks.columns else "player_name"
    weeks["name_norm"] = weeks[name_col].map(norm_name) if name_col in weeks.columns else ""
    te_snaps["name_norm"] = te_snaps["player"].map(norm_name)
    tgt_col = "targets" if "targets" in weeks.columns else None
    w_te = weeks[weeks.get("position", weeks.get("pos", pd.Series(index=weeks.index))).astype(str).isin(["TE"])] if False else weeks
    # Join snaps to weeks by season, week, name
    join_cols = ["season", "week", "name_norm"]
    w_keep = [c for c in ["season", "week", "player_id", "name_norm", "targets", "receptions", "carries", "attempts", "pos"] if c in w_te.columns]
    block = te_snaps.merge(w_te[w_keep], on=["season", "week", "name_norm"], how="inner")
    targets = _n(block, "targets") if "targets" in block.columns else pd.Series(0.0, index=block.index)
    high_snap = block["offense_snaps"].fillna(0).ge(15)
    zero_tgt = targets.fillna(0).eq(0)
    cand = block[high_snap & zero_tgt].copy()
    opp = load_weekly_xfp()
    opp["name_norm"] = opp.get("full_name", pd.Series(index=opp.index)).map(norm_name)
    cand["player_id"] = _pid(cand["player_id"]) if "player_id" in cand.columns else ""
    m = cand.merge(
        opp[["season", "week", "player_id", "xfp_league", "rec_exp_pts", "receptions_exp", "rec_attempt"]],
        on=["season", "week", "player_id"],
        how="left",
    )
    n_cand = int(len(m))
    n_absent = int(m["xfp_league"].isna().sum())
    present = m[m["xfp_league"].notna()]
    rec_exp = _n(present, "rec_exp_pts")
    rec_att = _n(present, "rec_attempt")
    n_present_zero_rec_exp = int(((rec_exp.fillna(0).abs() < 1e-9) | rec_att.fillna(0).eq(0)).sum()) if len(present) else 0
    n_present_nonzero_rec_exp = int((rec_exp.fillna(0).abs() >= 1e-9).sum()) if len(present) else 0
    rows.append(
        {
            "check": "blocking_snap_contamination_te",
            "cohort": "TE_high_snap_zero_target_weeks",
            "n": n_cand,
            "stat": "frac_absent_from_ff_opportunity",
            "value": float(n_absent / n_cand) if n_cand else np.nan,
            "note": (
                f"absent={n_absent}; present_zero_rec_exp~={n_present_zero_rec_exp}; "
                f"present_nonzero_rec_exp={n_present_nonzero_rec_exp}. "
                "Play-level confirmation unavailable. Hypothesis 'pure pass-block snaps generate no _exp' is "
                f"{'supported at weekly grain (mostly absent or ~0 rec exp)' if n_cand and n_present_nonzero_rec_exp / max(n_cand, 1) < 0.05 else 'NOT confirmed — nonzero rec_exp on zero-target high-snap TE weeks'}."
            ),
            "severity": "material" if n_cand and n_present_nonzero_rec_exp / max(n_cand, 1) >= 0.05 else "cosmetic",
        }
    )
    # Role tags on seasons
    te = hist[hist["pos"].eq("TE") & hist["xfp_status"].eq("observed")]
    tprr = _n(te, "snap_proxy_tprr") if "snap_proxy_tprr" in te.columns else _n(te, "tprr")
    snap = _n(te, "snap_proxy_route_participation") if "snap_proxy_route_participation" in te.columns else _n(te, "offense_snap_pct")
    med = float(tprr.median()) if tprr.notna().any() else np.nan
    blocking_te = te[snap.gt(0.70) & tprr.lt(med)]
    rows.append(
        {
            "check": "position_conditional_bias",
            "cohort": "blocking_te_high_snap_low_tprr",
            "n": int(len(blocking_te)),
            "stat": "mean_fpoe_ppg",
            "value": float(blocking_te["fpoe_ppg"].mean()) if len(blocking_te) else np.nan,
            "note": "same v4 definition on contemporaneous (not lagged) season",
            "severity": "material" if len(blocking_te) and abs(float(blocking_te["fpoe_ppg"].mean())) > 0.25 else "cosmetic",
        }
    )
    rb = hist[hist["pos"].eq("RB") & hist["xfp_status"].eq("observed")]
    tgt_pg = _n(rb, "sum_targets") / _n(rb, "games").replace(0, np.nan)
    car_pg = _n(rb, "sum_carries") / _n(rb, "games").replace(0, np.nan)
    recv = rb[tgt_pg.gt(float(tgt_pg.median())) & car_pg.lt(float(car_pg.median()))]
    rows.append(
        {
            "check": "position_conditional_bias",
            "cohort": "receiving_rb",
            "n": int(len(recv)),
            "stat": "mean_fpoe_ppg",
            "value": float(recv["fpoe_ppg"].mean()) if len(recv) else np.nan,
            "note": "high targets/game and below-median carries/game",
            "severity": "material" if len(recv) and abs(float(recv["fpoe_ppg"].mean())) > 0.25 else "cosmetic",
        }
    )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUTPUT_DIR / "ppg_v5_bias_and_drift_audit.csv", index=False)
    by_s.reset_index().to_csv(OUTPUT_DIR / "ppg_v5_fpoe_by_season.csv", index=False)
    return tab


def run_uncertainty_audit(hist: pd.DataFrame) -> pd.DataFrame:
    rows = []
    skill = hist[hist["pos"].isin(SKILL_POSITIONS)].copy()
    skill["season"] = pd.to_numeric(skill["season"], errors="coerce")
    skill["ga_bucket"] = pd.cut(
        _n(skill, "games").fillna(0),
        bins=[-0.1, 4, 8, 12, 20],
        labels=["0-4", "5-8", "9-12", "13+"],
    )
    for season, g in skill.groupby("season"):
        if pd.isna(season):
            continue
        for pos, gg in g.groupby("pos"):
            n = int(len(gg))
            miss = gg["xfp_status"].fillna("missing").eq("missing")
            zero = gg["xfp_status"].eq("zero_opportunity")
            small = gg["xfp_small_sample"].fillna(False)
            rows.append(
                {
                    "season": int(season),
                    "position": pos,
                    "games_active_bucket": "ALL",
                    "n": n,
                    "missing_rate": float(miss.mean()) if n else np.nan,
                    "zero_opportunity_rate": float(zero.mean()) if n else np.nan,
                    "observed_rate": float(gg["xfp_status"].eq("observed").mean()) if n else np.nan,
                    "small_sample_rate": float(small.mean()) if n else np.nan,
                    "note": "missing = no REG ff_opportunity weeks; zero_opportunity = weeks present but xfp_sum~0; small_sample = <20 plays_proxy",
                }
            )
        for bucket, gg in g.groupby("ga_bucket", observed=False):
            n = int(len(gg))
            miss = gg["xfp_status"].fillna("missing").eq("missing")
            rows.append(
                {
                    "season": int(season),
                    "position": "ALL",
                    "games_active_bucket": str(bucket),
                    "n": n,
                    "missing_rate": float(miss.mean()) if n else np.nan,
                    "zero_opportunity_rate": float(gg["xfp_status"].eq("zero_opportunity").mean()) if n else np.nan,
                    "observed_rate": float(gg["xfp_status"].eq("observed").mean()) if n else np.nan,
                    "small_sample_rate": float(gg["xfp_small_sample"].fillna(False).mean()) if n else np.nan,
                    "note": "",
                }
            )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUTPUT_DIR / "ppg_v5_uncertainty_audit.csv", index=False)
    return tab


def diagnose_rookie_fallback() -> pd.DataFrame:
    """Root-cause the 27 unmatched 2026 names. Diagnosis only; fix is in forecast_2026_board_v5."""
    board = pd.read_csv(OUTPUT_DIR / "board_2026.csv")
    v4b = pd.read_csv(OUTPUT_DIR / "ppg_v4_board_2026.csv") if (OUTPUT_DIR / "ppg_v4_board_2026.csv").exists() else board
    fm = load_table("feature_matrix")
    fm["player_id"] = _pid(fm["player_id"])
    fm["name_norm"] = fm["player_name"].map(norm_name) if "player_name" in fm.columns else ""
    dp = load_table("draft_picks")
    dp["name_norm"] = dp["pfr_player_name"].map(norm_name)
    dp["season"] = pd.to_numeric(dp["season"], errors="coerce")
    d26 = dp[dp["season"].eq(2026)]
    rows = []
    for name in BROKEN_2026_NAMES:
        nn = norm_name(name)
        b = board[board["name"].map(norm_name).eq(nn)]
        v = v4b[v4b["name"].map(norm_name).eq(nn)] if "name" in v4b.columns else pd.DataFrame()
        hist = fm[fm["name_norm"].eq(nn)]
        seasons = sorted(pd.to_numeric(hist["season"], errors="coerce").dropna().astype(int).unique().tolist()) if not hist.empty else []
        dhit = d26[d26["name_norm"].eq(nn)]
        any_d = dp[dp["name_norm"].eq(nn)].sort_values("season")
        gsis_26 = str(dhit["gsis_id"].iloc[0]) if not dhit.empty and pd.notna(dhit["gsis_id"].iloc[0]) else ""
        gsis_any = str(any_d["gsis_id"].iloc[-1]) if not any_d.empty and pd.notna(any_d["gsis_id"].iloc[-1]) else ""
        gsis = gsis_26 if is_nfl_gsis(gsis_26) else (gsis_any if is_nfl_gsis(gsis_any) else gsis_26)
        rnd = int(dhit["round"].iloc[0]) if not dhit.empty else (int(any_d["round"].iloc[-1]) if not any_d.empty else None)
        nfl = is_nfl_gsis(gsis)
        hist_by_id = fm[fm["player_id"].eq(gsis)] if nfl else fm.iloc[0:0]
        id_seasons = sorted(pd.to_numeric(hist_by_id["season"], errors="coerce").dropna().astype(int).unique().tolist()) if len(hist_by_id) else []
        v4_ppg = float(pd.to_numeric(v["v4_ppg"], errors="coerce").iloc[0]) if not v.empty and "v4_ppg" in v.columns else np.nan
        is_2026_class = not dhit.empty
        if is_2026_class and nfl and id_seasons:
            cause = "veteran_or_sophomore_missing_2025_row"
            detail = (
                "forecast_2026_board only copied 2025 hist as lag. "
                f"Last NFL season in feature_matrix for gsis {gsis} is {max(id_seasons)}. "
                "assign_cohort then saw no prior_ppg and treated the player as a rookie."
            )
        elif is_2026_class:
            cause = "true_rookie_draft_round_not_on_board"
            detail = (
                "2026 draft class, no usable NFL hist under this gsis. board_2026.csv has no draft_round. "
                "component_ppg rookie lookup is pos+draft_round; NaN round falls through to positional volume mean "
                "(~2.47 RB / ~3.01 WR / ~5.87 QB / ~1.93 TE). 2026 draft_picks has this name."
            )
            if seasons and not (nfl and id_seasons):
                cause = "true_rookie_name_collision"
                detail += " Name collides with an older NFL player; must not attach hist by name alone."
        elif nfl and id_seasons:
            cause = "veteran_or_sophomore_missing_2025_row"
            detail = (
                "Not in the 2026 draft class. forecast_2026_board only copied 2025 hist. "
                f"Last NFL season for gsis {gsis} is {max(id_seasons)}."
            )
        elif seasons:
            cause = "veteran_missing_2025_name_match"
            detail = f"No 2025 row; hist seasons by name {seasons}. v4 still used positional mean because it never looked back."
        else:
            cause = "unmatched_name"
            detail = "Not in 2026 draft_picks by normalized name and no hist row."
        rows.append(
            {
                "name": name,
                "name_norm": nn,
                "v4_ppg": v4_ppg,
                "v4_matched_2025": bool(v["matched_2025"].iloc[0]) if not v.empty and "matched_2025" in v.columns else False,
                "draft_round_2026": rnd,
                "gsis_id": gsis,
                "gsis_is_nfl": nfl,
                "hist_seasons_by_name": ",".join(str(s) for s in seasons) if seasons else "",
                "hist_seasons_by_gsis": ",".join(str(s) for s in id_seasons) if id_seasons else "",
                "root_cause": cause,
                "detail": detail,
            }
        )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUTPUT_DIR / "ppg_v5_rookie_fallback_diagnosis.csv", index=False)
    return tab


def _v4_k_for_year(folds: pd.DataFrame, year: int) -> tuple[float, float]:
    if folds is None or folds.empty:
        return 4.0, 30.0
    sub = folds[pd.to_numeric(folds["season"], errors="coerce").eq(year)]
    if sub.empty:
        sub = folds.tail(1)
    return float(sub["k_vol_t2"].iloc[0]), float(sub["k_td_t2"].iloc[0])


def _pos_mean_xfp(train: pd.DataFrame) -> pd.Series:
    mu = {}
    for pos in SKILL_POSITIONS:
        t = train[train["pos"].eq(pos)]
        mu[pos] = float(_n(t, "lag_xfp_ppg").median()) if _n(t, "lag_xfp_ppg").notna().any() else float(_n(t, "lag_ppg").median())
        if not np.isfinite(mu[pos]):
            mu[pos] = 0.0
    return pd.Series(mu)


def component_xfp(df: pd.DataFrame, k: float, mu_by_pos: pd.Series) -> pd.Series:
    """Stage 1: shrunk prior xfp_ppg. Small-sample plays used as n when present."""
    rate = _n(df, "lag_xfp_ppg")
    n = _n(df, "lag_xfp_plays")
    n = n.where(n.notna(), _n(df, "lag_games"))
    mu = df["pos"].map(lambda p: float(mu_by_pos.get(p, np.nan)))
    # Missing xFP stays missing (no zero-fill). Shrinkage still applies to observed rates including zeros.
    out = shrink_series(rate, n.fillna(0.0), mu, k, fill_missing=False)
    return out.clip(lower=0.0, upper=45.0)


def _choose_k_xfp(train: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    years = sorted(pd.to_numeric(train["season"], errors="coerce").dropna().astype(int).unique())
    years = [int(y) for y in years if int(y) >= min(BACKTEST_SEASONS)]
    best_k, best_mae = 8.0, np.inf
    rows = []
    if len(years) < 2:
        return best_k, pd.DataFrame()
    y = years[-1]
    tr = train[pd.to_numeric(train["season"], errors="coerce") < y]
    ho = train[pd.to_numeric(train["season"], errors="coerce").eq(y)]
    if tr.empty or ho.empty:
        return best_k, pd.DataFrame()
    mu = _pos_mean_xfp(tr)
    for k in K_VOL_GRID:
        p = component_xfp(ho, k, mu)
        m = p.notna() & ho["next_ppg"].notna()
        if not m.any():
            continue
        mae = float((p[m] - ho.loc[m, "next_ppg"]).abs().mean())
        rows.append({"k_xfp": k, "ppg_mae": mae, "n": int(m.sum())})
        if mae < best_mae:
            best_mae = mae
            best_k = float(k)
    return best_k, pd.DataFrame(rows)


def walk_forward_v5(hist: pd.DataFrame, v4_folds: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    years = [y for y in BACKTEST_SEASONS if y in set(pd.to_numeric(hist["season"], errors="coerce").dropna().astype(int))]
    hold_parts = []
    fold_rows = []
    k_curves = []
    w_curves = []
    for i, year in enumerate(years):
        print(f"  v5 fold {year} ({i+1}/{len(years)})", flush=True)
        train = hist[hist["season"] < year]
        hold = hist[hist["season"] == year].copy()
        if train.empty or hold.empty:
            continue
        means = _pos_means(train)
        lu = _rookie_volume_lookup(train)
        kv, kt = _v4_k_for_year(v4_folds, year)
        k_xfp, curve = _choose_k_xfp(train)
        if not curve.empty:
            curve = curve.copy()
            curve["fold_year"] = year
            k_curves.append(curve)
        mu_x = _pos_mean_xfp(train)
        hold["pred_comp_v4"] = component_ppg(hold, "pbp_on_field", kv, kt, means, lu)
        hold["pred_comp_xfp"] = component_xfp(hold, k_xfp, mu_x)
        # Missing prior xFP (true rookies / uncovered): validated v4 component, never positional mean, never xfp from zero rows.
        hold["pred_comp_v5"] = hold["pred_comp_xfp"].where(hold["lag_xfp_ppg"].notna(), hold["pred_comp_v4"])
        train_c = train[train["season"].isin(BACKTEST_SEASONS)].copy()
        w_by_pos = {p: 0.0 for p in SKILL_POSITIONS}
        if not train_c.empty:
            mu_tr = _pos_mean_xfp(train_c[train_c["season"] < train_c["season"].max()]) if train_c["season"].nunique() > 1 else mu_x
            train_c["pred_comp_v5"] = component_xfp(train_c, k_xfp, mu_x).where(
                train_c["lag_xfp_ppg"].notna(),
                component_ppg(train_c, "pbp_on_field", kv, kt, means, lu),
            )
            for pos in SKILL_POSITIONS:
                w_by_pos[pos] = _choose_w(train_c, "pred_comp_v5", pos)
                sub = train_c[train_c["pos"].eq(pos) & train_c["pred_comp_v5"].notna() & train_c["prior_ppg"].notna() & train_c["next_ppg"].notna()]
                for w in W_GRID:
                    if sub.empty:
                        continue
                    pred = w * sub["pred_comp_v5"] + (1 - w) * sub["prior_ppg"]
                    w_curves.append({"fold_year": year, "pos": pos, "w": w, "ppg_mae": float((pred - sub["next_ppg"]).abs().mean()), "n": int(len(sub))})
        hold["w_v5"] = hold["pos"].map(w_by_pos)
        hold["pred_blend_v5"] = hold["w_v5"] * hold["pred_comp_v5"] + (1 - hold["w_v5"]) * hold["prior_ppg"]
        hold["pred_blend_v5"] = hold["pred_blend_v5"].fillna(hold["prior_ppg"])
        rook = hold["prior_ppg"].isna()
        hold.loc[rook, "pred_blend_v5"] = hold.loc[rook, "pred_comp_v5"]
        fold_rows.append({"season": year, "k_xfp": k_xfp, "k_vol_v4": kv, "k_td_v4": kt, **{f"w_v5_{p}": w_by_pos[p] for p in SKILL_POSITIONS}})
        hold_parts.append(hold)
    oos = pd.concat(hold_parts, ignore_index=False)
    meta = {
        "folds": pd.DataFrame(fold_rows),
        "k_curves": pd.concat(k_curves, ignore_index=True) if k_curves else pd.DataFrame(),
        "w_curves": pd.DataFrame(w_curves) if w_curves else pd.DataFrame(),
    }
    return oos, meta


def _ci_label(lo: float, hi: float) -> str:
    if not np.isfinite(lo) or not np.isfinite(hi):
        return "not proven"
    if lo <= 0 <= hi:
        return "not proven"
    return "excludes_zero"


def comparison_vs_v4(oos: pd.DataFrame, v4: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    v4c = v4.copy()
    v4c["player_id"] = _pid(v4c["player_id"])
    v4c["season"] = pd.to_numeric(v4c["season"], errors="coerce")
    keep = [c for c in ("season", "player_id", "pred_blend_t2", "pred_comp_t2", "pred_prod_e_ppg", "prior_ppg", "next_ppg", "cohort") if c in v4c.columns]
    m = oos.copy()
    m["player_id"] = _pid(m["player_id"])
    m = m.merge(v4c[keep], on=["season", "player_id"], how="left", suffixes=("", "_v4file"))
    if "pred_blend_t2" not in m.columns and "pred_blend_t2_v4file" in m.columns:
        m["pred_blend_t2"] = m["pred_blend_t2_v4file"]
    rows = []
    wmed = {p: float(folds[f"w_v5_{p}"].median()) if f"w_v5_{p}" in folds.columns else np.nan for p in SKILL_POSITIONS}

    def add(model: str, pred: pd.Series, sub: pd.DataFrame, pos: str, cohort: str) -> None:
        met = _metrics(sub["next_ppg"], pred)
        d_v4 = d_pr = lo = hi = np.nan
        lab = ""
        if model == "ppg_v5_xfp_blend" and "pred_blend_t2" in sub.columns:
            d_v4, lo, hi = year_block_delta_ci(sub.assign(_p=pred, _v4=sub["pred_blend_t2"]), "_v4", "_p", ycol="next_ppg")
            lab = _ci_label(lo, hi)
        if "prior_ppg" in sub.columns and model != "prior_ppg_only":
            d_pr, _, _ = year_block_delta_ci(sub.assign(_p=pred), "prior_ppg", "_p", ycol="next_ppg")
        rows.append(
            {
                "model_name": model,
                "position": pos,
                "cohort": cohort,
                "n": met["n"],
                "ppg_mae": met["mae"],
                "ppg_rmse": met["rmse"],
                "ppg_spearman": met["spearman"],
                "ppg_r2": met["r2"],
                "delta_vs_ppg_v4_blend": d_v4,
                "delta_vs_prior_ppg": d_pr,
                "ci_low": lo,
                "ci_high": hi,
                "ci_vs_v4": lab,
                "optimal_blend_weight_w": wmed.get(pos, float(np.nanmean(list(wmed.values())))) if model == "ppg_v5_xfp_blend" else np.nan,
            }
        )

    for pos in ["ALL", *SKILL_POSITIONS]:
        sub = m if pos == "ALL" else m[m["pos"].eq(pos)]
        vets = sub[sub["prior_ppg"].notna() & sub["next_ppg"].notna()]
        add("prior_ppg_only", vets["prior_ppg"], vets, pos, "veteran_all")
        add("ppg_v4_blend", vets["pred_blend_t2"], vets, pos, "veteran_all")
        add("ppg_v5_xfp_blend", vets["pred_blend_v5"], vets, pos, "veteran_all")
        add("production_e_ppg", vets["pred_prod_e_ppg"], vets, pos, "veteran_all")
        add("ppg_v5_component_xfp", vets["pred_comp_xfp"], vets, pos, "veteran_all")
        add("ppg_v4_component", vets["pred_comp_t2"], vets, pos, "veteran_all")

    cohorts = [
        "veteran_stable",
        "veteran_role_change",
        "veteran_injury_return",
        "rookie",
        "year2_3_wr",
        "rb_committee",
        "te_hierarchy",
        "qb_component",
    ]
    for coh in cohorts:
        sub = m[m["cohort"].eq(coh)].copy()
        if coh == "rb_committee" and "rb_committee_team" in m.columns:
            extra = m[m["rb_committee_team"].fillna(False) & m["pos"].eq("RB")]
            sub = pd.concat([sub, extra]).drop_duplicates(["player_id", "season"])
        if sub.empty:
            continue
        use = sub[sub["next_ppg"].notna()]
        if coh != "rookie":
            use = use[use["prior_ppg"].notna()]
        for pos in ["ALL", *SKILL_POSITIONS]:
            ss = use if pos == "ALL" else use[use["pos"].eq(pos)]
            if ss.empty:
                continue
            pred = ss["pred_blend_v5"] if coh != "rookie" else ss["pred_comp_v5"]
            add("ppg_v5_xfp_blend", pred, ss, pos, coh)
            if "pred_blend_t2" in ss.columns:
                pv4 = ss["pred_blend_t2"] if coh != "rookie" else ss["pred_comp_t2"]
                add("ppg_v4_blend", pv4, ss, pos, coh)
            if coh != "rookie" and "prior_ppg" in ss.columns:
                add("prior_ppg_only", ss["prior_ppg"], ss, pos, coh)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUTPUT_DIR / "ppg_v5_xfp_model_comparison.csv", index=False)
    return tab, m


def subgroup_retests(m: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    te = m[m["pos"].eq("TE") & m["prior_ppg"].notna() & m["next_ppg"].notna()].copy()
    tprr = _n(te, "lag_snap_proxy_tprr")
    med = float(tprr.median()) if tprr.notna().any() else np.nan
    snap = _n(te, "lag_snap_proxy_route_participation")
    te["blocking_te"] = snap.gt(0.70) & tprr.lt(med)
    te_rows = []
    for label, sub in (("te_all", te), ("blocking_te_high_snap_low_tprr", te[te["blocking_te"].fillna(False)])):
        use = sub[sub["pred_blend_v5"].notna() & sub["pred_blend_t2"].notna()]
        if use.empty:
            continue
        mv4 = _metrics(use["next_ppg"], use["pred_blend_t2"])
        mv5 = _metrics(use["next_ppg"], use["pred_blend_v5"])
        dmean, dlo, dhi = year_block_delta_ci(use, "pred_blend_t2", "pred_blend_v5")
        te_rows.append(
            {
                "group": label,
                "n": mv5["n"],
                "v4_blend_mae": mv4["mae"],
                "v5_blend_mae": mv5["mae"],
                "delta_vs_v4": dmean,
                "ci_low": dlo,
                "ci_high": dhi,
                "ci_vs_v4": _ci_label(dlo, dhi),
                "v4_n_reference": 32 if label != "te_all" else 1380,
            }
        )
    te_tab = pd.DataFrame(te_rows)
    te_tab.to_csv(OUTPUT_DIR / "ppg_v5_te_blocking_retest.csv", index=False)

    rb = m[m["pos"].eq("RB") & m["prior_ppg"].notna() & m["next_ppg"].notna()].copy()
    tgt = _n(rb, "lag_sum_targets") / _n(rb, "lag_games").replace(0, np.nan)
    car = _n(rb, "lag_sum_carries") / _n(rb, "lag_games").replace(0, np.nan)
    pds = _n(rb, "lag_pass_down_snap_share")
    recv = (tgt.gt(tgt.median()) if tgt.notna().any() else pd.Series(False, index=rb.index)) & (
        car.lt(car.median()) if car.notna().any() else True
    )
    if pds.notna().any():
        recv = recv | pds.gt(float(pds.median()))
    rb["receiving_rb"] = recv.fillna(False)
    rb_rows = []
    for label, sub in (("rb_all", rb), ("receiving_rb", rb[rb["receiving_rb"]])):
        use = sub[sub["pred_blend_v5"].notna() & sub["pred_blend_t2"].notna()]
        if use.empty:
            continue
        mv4 = _metrics(use["next_ppg"], use["pred_blend_t2"])
        mv5 = _metrics(use["next_ppg"], use["pred_blend_v5"])
        dmean, dlo, dhi = year_block_delta_ci(use, "pred_blend_t2", "pred_blend_v5")
        rb_rows.append(
            {
                "group": label,
                "n": mv5["n"],
                "v4_blend_mae": mv4["mae"],
                "v5_blend_mae": mv5["mae"],
                "delta_vs_v4": dmean,
                "ci_low": dlo,
                "ci_high": dhi,
                "ci_vs_v4": _ci_label(dlo, dhi),
            }
        )
    rb_tab = pd.DataFrame(rb_rows)
    rb_tab.to_csv(OUTPUT_DIR / "ppg_v5_receiving_rb_retest.csv", index=False)
    return te_tab, rb_tab


def elite_veteran_check(m: pd.DataFrame) -> pd.DataFrame:
    name_col = "player_name" if "player_name" in m.columns else ("name" if "name" in m.columns else None)
    if name_col is None:
        return pd.DataFrame()
    nn = m[name_col].map(norm_name)
    want = {norm_name(n) for n in ELITE_VETERAN_NAMES}
    sub = m[nn.isin(want) & m["next_ppg"].notna()].copy()
    sub["name_norm"] = nn[nn.isin(want)]
    rows = []
    for _, r in sub.iterrows():
        rows.append(
            {
                "name": r.get(name_col),
                "season": r.get("season"),
                "pos": r.get("pos"),
                "lag_xfp_ppg": r.get("lag_xfp_ppg"),
                "prior_ppg": r.get("prior_ppg"),
                "v4_component": r.get("pred_comp_t2"),
                "v5_component": r.get("pred_comp_v5"),
                "v4_blend": r.get("pred_blend_t2"),
                "v5_blend": r.get("pred_blend_v5"),
                "next_ppg": r.get("next_ppg"),
                "xfp_minus_v4_comp": (r.get("lag_xfp_ppg") or np.nan) - (r.get("pred_comp_t2") or np.nan),
                "abs_err_v4": abs((r.get("pred_blend_t2") or np.nan) - (r.get("next_ppg") or np.nan)),
                "abs_err_v5": abs((r.get("pred_blend_v5") or np.nan) - (r.get("next_ppg") or np.nan)),
            }
        )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUTPUT_DIR / "ppg_v5_elite_veteran_check.csv", index=False)
    return tab


def write_model_form_audit(folds: pd.DataFrame, cache_info: dict) -> Path:
    w = {p: float(folds[f"w_v5_{p}"].median()) if not folds.empty and f"w_v5_{p}" in folds.columns else np.nan for p in SKILL_POSITIONS}
    lines = [
        "# PPG v5 model-form audit",
        "",
        f"Generated {utc_now().isoformat()} for `{MODEL_VERSION}`.",
        "",
        "## What we are doing (a vs b)",
        "**(a) Using someone else's precomputed play-level predictions, rolled to weekly.**",
        "We are **not** (b) training our own play-level XGBoost (or any tree model) from pbp.",
        "Cached `ff_opportunity` is `stat_type='weekly'` only. Play-level `pbp_pass`/`pbp_rush` were not ingested.",
        "Do not conflate 'I used their number' with 'I built and validated their model.'",
        "",
        "## Two-model (pass/rush) split",
        "Pass and rush plays have different feature spaces (depth/coverage vs box/gap). ffopportunity trains two XGBoost models for that reason.",
        "Our cache already stores both on one weekly row (`pass_*_exp` and `rush_*_exp`). QB dual-role is therefore already summed.",
        "**We cannot test a pooled vs two-model split on our own data** because play-level rows are absent. Adopting extra architecture we cannot verify would violate the prompt. v5 consumes the weekly rollup as given.",
        "",
        "## Linear/ridge vs trees",
        "v5 Stage 1 is shrinkage toward a positional mean of prior xfp_ppg — the same `shrink_series` machinery as v4, not a new learner.",
        "Stage 2/3 v4 efficiency conversion is used only as the **fallback** when prior xfp_ppg is missing (rookies / uncovered). That fallback is the already-validated draft-capital/team-budget component, not a positional PPG mean.",
        "",
        "## Stage 2 and Stage 4 after Stage 1 change",
        "xfp_ppg is already in fantasy-point units, so Stage 1+3 collapse: `component_v5 = shrink(lag_xfp_ppg, n=lag_xfp_plays or lag_games)`.",
        "Applying v4's target/carry efficiency on top of xFP would mix units and change two things at once.",
        "Stage 4 blend weights were **re-grid-searched** for the new Stage 1 (not copied from v4's QB~0.4 / RB~0.6 / WR~0.5 / TE~0.4).",
        f"Median walk-forward w_v5: QB={w['QB']:.2f}, RB={w['RB']:.2f}, WR={w['WR']:.2f}, TE={w['TE']:.2f}.",
        "v4 median w_t2 for reference: QB=0.40, RB=0.60, WR=0.50, TE=0.40 (from ppg_v4_build_and_audit.md).",
        "",
        "## Source model uncertainty that propagates",
        "ffopportunity XGBoost was trained on 2006–2020 plays and applied through 2025. Era-drift of fpoe_ppg is reported in `ppg_v5_bias_and_drift_audit.csv`.",
        "Play-level residual/calibration reports from the source are not in this cache; we cannot quote an official short-yardage or garbage-time calibration table.",
        "Small-sample player-seasons (<20 plays_proxy) are shrunk with n=plays; they are not treated as ground truth.",
        "",
        f"## Cache constraint",
        f"Weekly coverage {cache_info['seasons'][0]}–{cache_info['seasons'][-1]}. No silent interpolation.",
    ]
    path = OUTPUT_DIR / "ppg_v5_model_form_audit.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def defect_register(cache_info: dict, field: pd.DataFrame, bias: pd.DataFrame, rook_diag: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "defect_id": "D001",
            "description": "Play-level ff_opportunity (pbp_pass/pbp_rush) not cached; weekly rollup only",
            "discovered_in_section": "B.1 / A.1",
            "severity": "material",
            "affects_ppg_v4": False,
            "affects_ppg_v5": True,
            "affects_production": False,
            "fix_owner": "research",
            "fix_status": "documented_limitation",
            "verification_method": "output/ffopportunity_cache_audit.md grain section",
        },
        {
            "defect_id": "D002",
            "description": "Production features._join_opportunity overwrites homemade xfp with sum(total_fantasy_points_exp) including postseason weeks",
            "discovered_in_section": "B.1",
            "severity": "material",
            "affects_ppg_v4": True,
            "affects_ppg_v5": False,
            "affects_production": True,
            "fix_owner": "production_frozen",
            "fix_status": "open_do_not_patch_this_branch",
            "verification_method": "features._join_opportunity vs player_weeks week range",
        },
        {
            "defect_id": "D003",
            "description": "pfr_advstats cache is empty (0 rows)",
            "discovered_in_section": "B.1",
            "severity": "material",
            "affects_ppg_v4": False,
            "affects_ppg_v5": False,
            "affects_production": False,
            "fix_owner": "ingest",
            "fix_status": "open",
            "verification_method": "len(load_table('pfr_advstats'))==0",
        },
        {
            "defect_id": "D004",
            "description": "depth_charts cache ends 2024; 2025 missing",
            "discovered_in_section": "B.1",
            "severity": "material",
            "affects_ppg_v4": True,
            "affects_ppg_v5": True,
            "affects_production": True,
            "fix_owner": "ingest",
            "fix_status": "open_v5_uses_draft_picks_instead",
            "verification_method": "max(depth_charts.season)",
        },
        {
            "defect_id": "D005",
            "description": "27 2026 board names fell through to positional-mean fallback (missing 2025 hist and/or missing draft_round on board)",
            "discovered_in_section": "A.5 / ppg_v4 board",
            "severity": "blocking",
            "affects_ppg_v4": True,
            "affects_ppg_v5": True,
            "affects_production": False,
            "fix_owner": "ppg_v5",
            "fix_status": "fixed_in_v5_forecast",
            "verification_method": "output/ppg_v5_rookie_fix_verification.csv vs positional means",
        },
        {
            "defect_id": "D006",
            "description": "ffopportunity XGBoost trained 2006-2020 applied through 2025 (possible era drift of fpoe)",
            "discovered_in_section": "B.2",
            "severity": "material",
            "affects_ppg_v4": False,
            "affects_ppg_v5": True,
            "affects_production": True,
            "fix_owner": "research",
            "fix_status": "quantified_in_bias_audit",
            "verification_method": "ppg_v5_bias_and_drift_audit.csv era_drift_fpoe_ppg",
        },
        {
            "defect_id": "D007",
            "description": "Cannot verify pooled vs two-model split or source play-level calibration; weekly grain only",
            "discovered_in_section": "B.4",
            "severity": "material",
            "affects_ppg_v4": False,
            "affects_ppg_v5": True,
            "affects_production": False,
            "fix_owner": "research",
            "fix_status": "documented_limitation",
            "verification_method": "output/ppg_v5_model_form_audit.md",
        },
        {
            "defect_id": "D008",
            "description": "Antonio Williams 2026 WR name-collides with a 2020 NFL player; name-only hist attach would be wrong",
            "discovered_in_section": "A.5",
            "severity": "blocking",
            "affects_ppg_v4": True,
            "affects_ppg_v5": True,
            "affects_production": False,
            "fix_owner": "ppg_v5",
            "fix_status": "fixed_match_2026_draft_then_gsis",
            "verification_method": "rookie_fix_verification gsis_is_nfl / hist_seasons_by_gsis",
        },
    ]
    # Attach bias severities
    if bias is not None and not bias.empty:
        for _, r in bias.iterrows():
            if str(r.get("severity")) == "blocking":
                rows.append(
                    {
                        "defect_id": f"D-bias-{r.get('check')}",
                        "description": f"{r.get('check')} {r.get('cohort')}: {r.get('note')}",
                        "discovered_in_section": "B.2",
                        "severity": r.get("severity"),
                        "affects_ppg_v4": False,
                        "affects_ppg_v5": True,
                        "affects_production": False,
                        "fix_owner": "research",
                        "fix_status": "open",
                        "verification_method": "ppg_v5_bias_and_drift_audit.csv",
                    }
                )
    tab = pd.DataFrame(rows)
    order = {"blocking": 0, "material": 1, "cosmetic": 2}
    tab["_o"] = tab["severity"].map(order).fillna(9)
    tab = tab.sort_values(["_o", "defect_id"]).drop(columns="_o")
    tab.to_csv(OUTPUT_DIR / "ppg_v5_defect_register.csv", index=False)
    return tab


def _fmt(x, nd=3) -> str:
    try:
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return "n/a"
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "n/a"


def write_report(
    *,
    cache_info: dict,
    field: pd.DataFrame,
    bias: pd.DataFrame,
    unc: pd.DataFrame,
    cmp: pd.DataFrame,
    te_tab: pd.DataFrame,
    rb_tab: pd.DataFrame,
    elite: pd.DataFrame,
    defects: pd.DataFrame,
    rook_diag: pd.DataFrame,
    rook_fix: pd.DataFrame | None,
    champ: pd.DataFrame | None,
    champ_slots: pd.DataFrame | None,
    folds: pd.DataFrame,
) -> Path:
    def row(model, pos="ALL", cohort="veteran_all"):
        s = cmp[(cmp["model_name"].eq(model)) & (cmp["position"].eq(pos)) & (cmp["cohort"].eq(cohort))]
        return s.iloc[0] if not s.empty else None

    v5a = row("ppg_v5_xfp_blend")
    v4a = row("ppg_v4_blend")
    pra = row("prior_ppg_only")
    proa = row("production_e_ppg")

    mismatches = field[field["mismatch_found"].astype(str).isin(["True", "true", "1"])]
    drift = bias[bias["check"].eq("era_drift_fpoe_ppg")]
    block = bias[bias["check"].eq("blocking_snap_contamination_te")]
    lines = [
        "# PPG v5 xFP integration and truth audit",
        "",
        f"Research-only `{MODEL_VERSION}`. Scoring hash `{REQUIRED_HASH}`.",
        "Production Spec A, DraftScore, slot policy, injury-overlay gate, and `ppr-engine pick` were **not** modified.",
        "",
        "## 1. Data truth verdict (read this before any model number)",
        "",
    ]
    lines.append(
        f"Field-truth mismatches logged: **{int(len(mismatches))}**. "
        "None of them are silent relabelings of the kind that invalidated a prior route-field result: "
        "`pass_air_yards`/`rec_air_yards` are context, `_exp` fields are expectations, and source `total_fantasy_points_exp` matches this league's weights within rounding "
        f"(mean |diff| = {_fmt(cache_info.get('scoring_mean_abs_diff'), 5)}). "
        "v5 **recomputes** xFP from components × hash `dae0e05e986e5fe0` and divides by the **same `games` column as ppg_v4**."
    )
    lines.append("")
    lines.append(
        "**Coverage:** weekly ff_opportunity is cached **2010–2025**. No gap versus the v4 walk-forward window. "
        "2006–2009 weekly is not in this cache; not needed for 2011–2025 folds. "
        "**Play-level tables are absent.** Every xfp_ppg number in this report is a weekly-rollup aggregate, not a play-level rebuild."
    )
    lines.append("")
    lines.append(
        "**Production `xfp` is a different field** (homemade PBP curve, then overwritten by unfiltered `total_fantasy_points_exp` sums). "
        "It is not used as v5 Stage 1. That production join is frozen and listed as D002."
    )
    lines.append("")
    lines.append("All MAE and championship numbers below were computed **after** these labeling checks, on the REG-week-filtered component recompute.")
    lines += [
        "",
        "## 2. ff_opportunity cache audit (Part A.1)",
        "",
        f"See `output/ffopportunity_cache_audit.md`. Grain = **{cache_info.get('grain')}**; `play_id` = {cache_info.get('has_play_id')}; "
        f"rows = {cache_info.get('n_rows'):,}. Required weekly columns missing: {cache_info.get('required_missing') or 'none'}.",
        f"QB dual-role: {cache_info.get('qb_pass_and_rush_frac'):.3f} of QB weeks have both pass and rush attempts; weekly row already holds both models' `_exp`.",
        "",
        "## 3. Bias / drift (Part B.2)",
        "",
    ]
    if not drift.empty:
        r = drift.iloc[0]
        lines.append(f"- **Era drift:** slope of league-wide mean `fpoe_ppg` = {_fmt(r['value'], 4)} PPG/season (n={int(r['n'])}). {r['note']}")
        if abs(float(r["value"])) > 0.02:
            lines.append("  A systematic trend here is **source-model staleness**, not league-wide skill change. It does not by itself kill the MAE table, but it caps how much we should trust 2024–2025 xfp_ppg as a stationary signal.")
        else:
            lines.append("  No large linear drift at the league-mean level.")
    if not block.empty:
        r = block.iloc[0]
        lines.append(f"- **Blocking-snap contamination (weekly grain):** n={int(r['n'])} high-snap / zero-target TE weeks. frac absent from ff_opportunity = {_fmt(r['value'], 3)}. {r['note']}")
        lines.append("  Play-level confirmation is **not available** in this cache. The weekly evidence is what we have; do not upgrade it to snap-level proof.")
    for _, r in bias[bias["check"].eq("position_conditional_bias")].iterrows():
        lines.append(f"- **{r['cohort']}** mean fpoe_ppg = {_fmt(r['value'])} (n={int(r['n'])}).")
    lines += [
        "",
        "## 4. Uncertainty (Part B.3)",
        "",
        "Missing xFP and zero-opportunity are stored as different `xfp_status` values (`missing` vs `zero_opportunity`). "
        "Missing seasons are **not** zero-filled into Stage 1; they fall back to the v4 component.",
        "Small-sample seasons (`xfp_plays` < 20) are shrunk with n = plays_proxy.",
        "Source play-level residual distribution / short-yardage calibration: **not in cache, unverified**.",
        "Full table: `output/ppg_v5_uncertainty_audit.csv`.",
        "",
        "## 5. Model-form (Part B.4)",
        "",
        "See `output/ppg_v5_model_form_audit.md`. We are using **precomputed ffopportunity weekly expectations**, not training XGBoost. "
        "Pass/rush split cannot be A/B tested without play-level rows. Blend weights were re-grid-searched for Stage 1 = shrunk xfp_ppg.",
    ]
    if not folds.empty:
        lines.append(
            "Median w_v5: "
            + ", ".join(f"{p}={_fmt(folds[f'w_v5_{p}'].median(), 2)}" for p in SKILL_POSITIONS if f"w_v5_{p}" in folds.columns)
            + "."
        )
    lines += [
        "",
        "## 6. Isolated PPG-MAE (same populations as v4)",
        "",
        "Target = next-season PPG when active. Veterans = `prior_ppg` and `next_ppg` defined, walk-forward 2011–2025, hash `dae0e05e986e5fe0`.",
        "Δ is MAE(v5) − MAE(other): negative means v5 is better. Year-block bootstrap CI; **CI including 0 = not proven.**",
        "",
        "| Position | Best (v4 blend vs v5 xfp) | PPG MAE | Δ vs v4 blend | Δ vs prior PPG | CI vs v4 |",
        "|---|---|---:|---:|---:|---|",
    ]
    for pos in ["ALL", *SKILL_POSITIONS]:
        a = row("ppg_v5_xfp_blend", pos)
        b = row("ppg_v4_blend", pos)
        p = row("prior_ppg_only", pos)
        if a is None or b is None:
            continue
        best = "v5 xfp" if pd.notna(a["ppg_mae"]) and pd.notna(b["ppg_mae"]) and float(a["ppg_mae"]) < float(b["ppg_mae"]) else "v4 blend"
        lines.append(
            f"| {pos} | {best} | {_fmt(a['ppg_mae'])} | {_fmt(a['delta_vs_ppg_v4_blend'])} "
            f"[{_fmt(a['ci_low'])}, {_fmt(a['ci_high'])}] | {_fmt(a['delta_vs_prior_ppg'])} | {a.get('ci_vs_v4', '')} |"
        )
    lines.append("")
    if v5a is not None and v4a is not None and pra is not None:
        lines.append(
            f"ALL veterans: prior MAE={_fmt(pra['ppg_mae'])}, v4 blend MAE={_fmt(v4a['ppg_mae'])}, "
            f"v5 blend MAE={_fmt(v5a['ppg_mae'])}, production e_ppg MAE={_fmt(proa['ppg_mae']) if proa is not None else 'n/a'} "
            f"(n={int(v5a['n'])})."
        )
        if str(v5a.get("ci_vs_v4")) != "excludes_zero":
            lines.append("**v5 vs v4 blend on PPG MAE is not proven** (year-block CI includes 0 or is undefined). Beating prior PPG without beating v4 is a lateral move.")
        elif float(v5a.get("delta_vs_ppg_v4_blend") or 0) > 0:
            lines.append("**v5 vs v4 blend on PPG MAE is proven in the wrong direction** (year-block CI entirely above 0: v5 is worse). Beating prior PPG without beating v4 is a lateral move, not progress.")
    lines += [
        "",
        "Cohort table: `output/ppg_v5_xfp_model_comparison.csv`.",
        "",
        "## 7. Blocking-TE and receiving-RB retests",
        "",
        "Same definitions as ppg_v4 (`lag_snap_proxy_route_participation>0.70` and TPRR below median for TEs; high targets/game and/or high pass-down snap share for receiving RBs).",
        "",
    ]
    if te_tab is not None and not te_tab.empty:
        lines.append("| Group | n | v4 blend MAE | v5 blend MAE | Δ vs v4 | CI |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for _, r in te_tab.iterrows():
            lines.append(
                f"| {r['group']} | {int(r['n'])} | {_fmt(r['v4_blend_mae'])} | {_fmt(r['v5_blend_mae'])} | {_fmt(r['delta_vs_v4'])} "
                f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}] {r.get('ci_vs_v4','')} |"
            )
        lines.append("")
        lines.append("v4 reference on the blocking-TE slice was n=32, tier2 MAE 2.817 vs tier3 3.045 (CI excluded 0 vs tier3, not vs a title test).")
    if rb_tab is not None and not rb_tab.empty:
        lines.append("")
        lines.append("| Group | n | v4 blend MAE | v5 blend MAE | Δ vs v4 | CI |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for _, r in rb_tab.iterrows():
            lines.append(
                f"| {r['group']} | {int(r['n'])} | {_fmt(r['v4_blend_mae'])} | {_fmt(r['v5_blend_mae'])} | {_fmt(r['delta_vs_v4'])} "
                f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}] {r.get('ci_vs_v4','')} |"
            )
    if elite is not None and not elite.empty:
        lines += [
            "",
            "### Elite-veteran (Henry / Taylor / McCaffrey / McBride)",
            "",
            "Question: does prior xfp_ppg value their opportunities higher than the share×budget component, and is that direction supported by next-year PPG?",
            "",
            "| Name | seasons | mean lag xfp_ppg | mean v4 component | mean next PPG | mean |err| v4 | mean |err| v5 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, g in elite.groupby("name"):
            lines.append(
                f"| {name} | {int(len(g))} | {_fmt(g['lag_xfp_ppg'].mean())} | {_fmt(g['v4_component'].mean())} | "
                f"{_fmt(g['next_ppg'].mean())} | {_fmt(g['abs_err_v4'].mean())} | {_fmt(g['abs_err_v5'].mean())} |"
            )
        higher = elite.dropna(subset=["lag_xfp_ppg", "v4_component"])
        if not higher.empty:
            frac = float((higher["lag_xfp_ppg"] > higher["v4_component"]).mean())
            lines.append(f"Share of player-seasons where lag xfp_ppg > v4 component: {frac:.2f}. That is a description of the signals, not proof they should be shipped.")
    lines += [
        "",
        "## 8. Championship Monte Carlo",
        "",
        "Protocol copied from ppg_v4: 8-team snake, same playoff bracket, 400 weekly draws, seed 2026, e_ppg swap only, frozen Spec A columns. "
        "Opponents: ADP-greedy (main) plus human/market/adversarial at MC_DRAWS_FAST. Slot 1 is the user's seat.",
        "**PPG-MAE CI excluding 0 is not a title result.** Only the championship Δ CI is.",
        "",
    ]
    if champ is None or champ.empty:
        lines.append("Championship table was not available when this section was written — **the report is incomplete without it.**")
    else:
        lines.append("| Variant | P(title) | Δ vs production (year-block CI) | Δ vs v4 (year-block CI) | slot-1 P(title) |")
        lines.append("|---|---:|---|---|---:|")
        slot1 = {}
        if champ_slots is not None and not champ_slots.empty:
            s1 = champ_slots[pd.to_numeric(champ_slots["slot"], errors="coerce").eq(1)]
            slot1 = {str(r["variant"]): r.get("p_title") for _, r in s1.iterrows()}
        for _, r in champ.iterrows():
            dprod = (
                f"{_fmt(r.get('delta_vs_production'), 4)} [{_fmt(r.get('delta_vs_production_lo'), 4)}, {_fmt(r.get('delta_vs_production_hi'), 4)}]"
                if pd.notna(r.get("delta_vs_production"))
                else "n/a"
            )
            dv4 = (
                f"{_fmt(r.get('delta_vs_v4'), 4)} [{_fmt(r.get('delta_vs_v4_lo'), 4)}, {_fmt(r.get('delta_vs_v4_hi'), 4)}]"
                if pd.notna(r.get("delta_vs_v4"))
                else "n/a"
            )
            lines.append(
                f"| {r['variant']} | {_fmt(r.get('p_title'), 4)} | {dprod} | {dv4} | {_fmt(slot1.get(str(r['variant'])), 4)} |"
            )
        v5c = champ[champ["variant"].eq("v5")]
        if not v5c.empty:
            lo_p = v5c.iloc[0].get("delta_vs_production_lo")
            hi_p = v5c.iloc[0].get("delta_vs_production_hi")
            lo_v = v5c.iloc[0].get("delta_vs_v4_lo")
            hi_v = v5c.iloc[0].get("delta_vs_v4_hi")
            if pd.notna(lo_p) and pd.notna(hi_p) and not (float(lo_p) > 0):
                lines.append("Championship Δ vs production CI **includes 0 or is not strictly positive** — not proven as a title improvement over production.")
            if pd.notna(lo_v) and pd.notna(hi_v) and float(lo_v) <= 0 <= float(hi_v):
                lines.append("Championship Δ vs v4 CI **includes 0** — xFP is not a proven title upgrade over the previous research branch.")
    lines += [
        "",
        "## 9. Rookie fallback bug",
        "",
        "**Root cause (not a restatement of the symptom):** `forecast_2026_board` copied only 2025 `feature_matrix` rows as lag, then uniquified unmatched ids as `__board_N`. "
        "`board_2026.csv` has no `draft_round`. `component_ppg` rookies look up `pos+draft_round`; NaN round falls through to positional volume means. "
        "Injured veterans with no 2025 row (Aiyuk, Dell, Brooks, Lloyd) were therefore scored as rookies. "
        "Antonio Williams 2026 also name-collides with a 2020 NFL player — name-only hist attach is unsafe.",
        "",
        "Fix: join 2026 `draft_picks` by normalized name for `draft_round`; attach last NFL season only when `gsis_id` matches `00-xxxxxxx` in `feature_matrix`; "
        "true rookies use the validated v4 draft-capital component (not positional mean, not xfp from zero rows).",
        "",
    ]
    if rook_fix is not None and not rook_fix.empty:
        n_ok = int((~rook_fix["is_positional_mean_fallback"]).sum()) if "is_positional_mean_fallback" in rook_fix.columns else 0
        lines.append(f"Verification: {n_ok}/{len(rook_fix)} previously-broken names now produce a non-positional-mean value. Table: `output/ppg_v5_rookie_fix_verification.csv`.")
        lines.append("")
        lines.append("| Name | draft_round | path | v4_ppg | v5_ppg |")
        lines.append("|---|---:|---|---:|---:|")
        for _, r in rook_fix.iterrows():
            lines.append(f"| {r['name']} | {r.get('draft_round_2026', '')} | {r.get('forecast_path', '')} | {_fmt(r.get('v4_ppg'))} | {_fmt(r.get('v5_ppg'))} |")
    elif rook_diag is not None and not rook_diag.empty:
        lines.append("Diagnosis table written; fix verification CSV was not present at report time.")
        for _, r in rook_diag.iterrows():
            lines.append(f"- {r['name']}: `{r['root_cause']}`")
    lines += [
        "",
        "## 10. Defect register (Part B.5)",
        "",
        "| ID | Severity | Description | Status |",
        "|---|---|---|---|",
    ]
    for _, r in defects.iterrows():
        lines.append(f"| {r['defect_id']} | {r['severity']} | {r['description']} | {r['fix_status']} |")
    # Verdict
    ship = "research-only"
    reason = "default: production stays frozen unless championship CI vs production is entirely above 0 and v5 also beats v4."
    if v5a is not None and champ is not None and not champ.empty:
        v5c = champ[champ["variant"].eq("v5")]
        mae_beats_v4 = str(v5a.get("ci_vs_v4")) == "excludes_zero" and float(v5a.get("delta_vs_ppg_v4_blend") or 1) < 0
        title_beats_prod = False
        title_beats_v4 = False
        if not v5c.empty:
            lo_p, hi_p = v5c.iloc[0].get("delta_vs_production_lo"), v5c.iloc[0].get("delta_vs_production_hi")
            lo_v, hi_v = v5c.iloc[0].get("delta_vs_v4_lo"), v5c.iloc[0].get("delta_vs_v4_hi")
            title_beats_prod = pd.notna(lo_p) and float(lo_p) > 0
            title_beats_v4 = pd.notna(lo_v) and float(lo_v) > 0
        if title_beats_prod and title_beats_v4 and mae_beats_v4:
            ship = "promote-research-board-only"
            reason = "PPG MAE and championship CIs both favor v5 over v4 and production. Production pick queue still requires a separate promotion ticket; this branch did not mix into DraftScore."
        elif not mae_beats_v4:
            ship = "reject"
            reason = "v5 does not beat the ppg_v4 blend on isolated PPG MAE with a CI excluding 0. That is a lateral move at best."
        else:
            ship = "research-only"
            reason = "PPG MAE may look better than v4, but the championship Δ CI does not clear the title gate (or does not beat v4). MAE and titles are different tests."
    lines += [
        "",
        "## 11. Final verdict",
        "",
        f"**Decision: `{ship}`.** {reason}",
        "",
        "| Position | Best model (v4 blend vs v5 xfp) | PPG MAE | Δ vs v4 blend | Δ vs prior PPG | Championship CI vs production | Championship CI vs v4 | Ship decision |",
        "|---|---|---:|---:|---:|---|---|---|",
    ]
    champ_ci_prod = champ_ci_v4 = "n/a"
    if champ is not None and not champ.empty:
        v5c = champ[champ["variant"].eq("v5")]
        if not v5c.empty:
            champ_ci_prod = f"[{_fmt(v5c.iloc[0].get('delta_vs_production_lo'), 4)}, {_fmt(v5c.iloc[0].get('delta_vs_production_hi'), 4)}]"
            champ_ci_v4 = f"[{_fmt(v5c.iloc[0].get('delta_vs_v4_lo'), 4)}, {_fmt(v5c.iloc[0].get('delta_vs_v4_hi'), 4)}]"
    for pos in ["ALL", *SKILL_POSITIONS]:
        a = row("ppg_v5_xfp_blend", pos)
        b = row("ppg_v4_blend", pos)
        if a is None or b is None:
            continue
        best = "v5 xfp" if pd.notna(a["ppg_mae"]) and pd.notna(b["ppg_mae"]) and float(a["ppg_mae"]) < float(b["ppg_mae"]) else "v4 blend"
        lines.append(
            f"| {pos} | {best} | {_fmt(a['ppg_mae'])} | {_fmt(a['delta_vs_ppg_v4_blend'])} | {_fmt(a['delta_vs_prior_ppg'])} | {champ_ci_prod} | {champ_ci_v4} | {ship} |"
        )
    if ship in {"research-only", "reject"}:
        lines += [
            "",
            "To reconsider: (1) ingest play-level `pbp_pass`/`pbp_rush` and re-check blocking-snap zeros at snap grain; "
            "(2) retune or rebuild the source xFP model on 2021–2025 if era drift is material; "
            "(3) championship Δ vs production CI entirely above 0 **and** vs v4 entirely above 0, with reach-rate jump ≤ 0.25; "
            "(4) keep the rookie wiring fix.",
        ]
    lines += [
        "",
        "## 12. What remains uncertain or unverified",
        "",
        "- Play-level expected points are not in cache; blocking-snap exclusion is inferred from weekly absence, not proven per snap.",
        "- Source XGBoost calibration (short yardage, garbage time, 12/13-personnel) is not in this repository.",
        "- 2006–2009 weekly opportunity is not cached (unused for 2011–2025).",
        "- `pfr_advstats` is empty; `depth_charts` stop at 2024.",
        "- Small-sample xfp_ppg remains noisy even after shrinkage.",
        "- Championship MC variance is year-block bootstrapped; a CI including 0 is **not proven**, not 'probably fine'.",
        "- Production `xfp` / `e_ppg` were not patched; any live-board number still uses the frozen pipeline.",
        "",
        "Artifacts: `output/ffopportunity_cache_audit.md`, `output/ppg_v5_field_truth_table.csv`, `output/ppg_v5_bias_and_drift_audit.csv`, "
        "`output/ppg_v5_uncertainty_audit.csv`, `output/ppg_v5_model_form_audit.md`, `output/ppg_v5_xfp_model_comparison.csv`, "
        "`output/ppg_v5_championship_summary.csv`, `output/ppg_v5_rookie_fix_verification.csv`, `output/ppg_v5_defect_register.csv`.",
    ]
    path = REPORTS_DIR / "ppg_v5_xfp_and_truth_audit.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def run_ppg_v5(*, run_championship: bool = True, n_teams: int = 8, n_draws: int | None = None, skip_opponents: bool = False) -> dict:
    ensure_dirs()
    h = confirm_scoring()
    print(f"  scoring hash {h} OK — starting data-truth audit before any v5 predictions", flush=True)
    cache_info = run_cache_audit()
    print(f"  wrote {cache_info['path']}", flush=True)
    field = run_field_truth(cache_info)
    print("  field truth table written", flush=True)
    rook_diag = diagnose_rookie_fallback()
    print(f"  rookie fallback diagnosis: {rook_diag['root_cause'].value_counts().to_dict()}", flush=True)

    print("  loading feature matrix + attaching verified xfp_ppg…", flush=True)
    matrix = load_table("feature_matrix")
    hist, _ = prepare_table(matrix)
    hist = attach_xfp(hist)
    bias = run_bias_audit(hist)
    unc = run_uncertainty_audit(hist)
    print("  bias + uncertainty audits written", flush=True)

    v4_path = OUTPUT_DIR / "ppg_v4_oos_predictions.csv"
    folds_path = OUTPUT_DIR / "ppg_v4_fold_hyperparams.csv"
    if not v4_path.exists():
        raise SystemExit("missing output/ppg_v4_oos_predictions.csv — run ppr-engine ppg-v4 first so v5 uses the same population")
    v4 = pd.read_csv(v4_path)
    v4_folds = pd.read_csv(folds_path) if folds_path.exists() else pd.DataFrame()

    print("  walk-forward v5 (Stage 1 = shrunk prior xfp_ppg; k/w re-grid; v4 component fallback)…", flush=True)
    oos, meta = walk_forward_v5(hist, v4_folds)
    folds = meta["folds"]
    write_model_form_audit(folds, cache_info)
    if not folds.empty:
        folds.to_csv(OUTPUT_DIR / "ppg_v5_fold_hyperparams.csv", index=False)
    if not meta["k_curves"].empty:
        meta["k_curves"].to_csv(OUTPUT_DIR / "ppg_v5_k_sensitivity.csv", index=False)
    if not meta["w_curves"].empty:
        meta["w_curves"].to_csv(OUTPUT_DIR / "ppg_v5_blend_weight_curves.csv", index=False)

    cmp, merged = comparison_vs_v4(oos, v4, folds)
    te_tab, rb_tab = subgroup_retests(merged)
    elite = elite_veteran_check(merged)
    defects = defect_register(cache_info, field, bias, rook_diag)

    oos_out_cols = [
        c
        for c in [
            "season", "player_id", "player_name", "pos", "team", "cohort",
            "next_ppg", "prior_ppg", "lag_xfp_ppg", "lag_xfp_plays", "lag_xfp_status",
            "pred_comp_xfp", "pred_comp_v4", "pred_comp_v5", "pred_blend_v5", "w_v5",
            "pred_blend_t2", "pred_comp_t2", "pred_prod_e_ppg",
        ]
        if c in merged.columns
    ]
    merged[oos_out_cols].to_csv(OUTPUT_DIR / "ppg_v5_oos_predictions.csv", index=False)

    champ = champ_slots = rook_fix = None
    if run_championship:
        from ppr_engine.ppg_v5_sim import run_ppg_v5_sims

        print("  championship gate + 2026 board with rookie fix (same session)…", flush=True)
        sim = run_ppg_v5_sims(
            hist=hist,
            oos=merged,
            folds=folds,
            n_teams=n_teams,
            n_draws=n_draws,
            skip_opponents=skip_opponents,
        )
        champ = sim.get("summary")
        champ_slots = sim.get("slots")
        rook_fix = sim.get("rookie_fix")

    path = write_report(
        cache_info=cache_info,
        field=field,
        bias=bias,
        unc=unc,
        cmp=cmp,
        te_tab=te_tab,
        rb_tab=rb_tab,
        elite=elite,
        defects=defects,
        rook_diag=rook_diag,
        rook_fix=rook_fix,
        champ=champ,
        champ_slots=champ_slots,
        folds=folds,
    )
    print(f"  wrote {path}", flush=True)
    return {"scoring_hash": h, "n_oos": int(len(oos)), "report": str(path), "model_version": MODEL_VERSION}
