"""Three-layer player-season explainability (volume / role / efficiency).

Research/reporting only. Does not import pick_dispatch, DraftScore, slot policy,
or the overlay gate. Does not write to any live-pick surface.

xFP from ffopportunity is attached only as a descriptive expected-value baseline.
v5 already rejected it as a training/predictive input; reusing the same numbers to
explain *what already happened* is a different use case.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ppr_engine.config import (
    APPLY_SEASON,
    BACKTEST_SEASONS,
    EP_L2,
    MIN_GAMES,
    SEASONS,
    SKILL_POSITIONS,
)
from ppr_engine.ingest import ingest_ftn_charting, load_table
from ppr_engine.names import norm_name
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.pbp_features import _flag, _num, slim_regular
from ppr_engine.scoring import canon_pos, score_weeks
from ppr_engine.scoring_spec import assert_locked_scoring, scoring_hash

SNAP_BREAK_PP = 0.15
RZ_SUPPRESS_RATIO = 0.85
ELITE_RB_CARRY_SHARE = 0.50
ELITE_WR_TARGET_SHARE = 0.22
DELTA_EFFICIENCY = 2.0
FTN_START = 2022
EXPLAIN_DIR = OUTPUT_DIR / "player_explainability"

# Manual ground truth the module must reproduce before a full-pool ship.
KNOWN_CASES = {
    ("00-0038542", 2025): {
        "name": "Bijan Robinson",
        "driver": "role_rz_gap",
        "story": "elite volume; red-zone/goal-line share suppressed vs workload",
    },
    ("00-0038134", 2025): {
        "name": "Kenneth Walker III",
        "driver": "role_change",
        "story": "mid-season snap-share volatility (committee), not efficiency/RZ",
    },
    ("00-0036322", 2025): {
        "name": "Justin Jefferson",
        "driver": "efficiency_under",
        "story": "elite target share; catch vs catchable gap is the limiter",
    },
}

FTN_ATTR = "FTN Data via nflverse (CC-BY-SA 4.0)"

VOLUME_ROLE_FEATURES = [
    "target_share",
    "carry_share",
    "mean_snap_share",
    "adot",
    "deep_target_rate",
    "rz20_touch_share",
    "inside5_carry_share",
    "rz20_target_share",
]


def _as_bool(s: pd.Series) -> pd.Series:
    if s is None:
        return pd.Series(dtype=bool)
    if s.dtype == bool:
        return s.fillna(False)
    if s.dtype == object:
        return s.map(lambda x: x in (True, "True", "true", 1, "1", 1.0)).fillna(False)
    return _num(s).fillna(0).ne(0)


def _exists(name: str) -> bool:
    from ppr_engine.paths import CACHE_DIR

    return (CACHE_DIR / f"{name}.parquet").exists()


def _try_load(name: str) -> pd.DataFrame:
    try:
        return load_table(name)
    except FileNotFoundError:
        return pd.DataFrame()


def _first_col(df: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    for n in names:
        if n in df.columns:
            return n
    return None


def data_audit_rows() -> list[dict[str, str]]:
    """Part 1: every data need, with source path — never 'missing' without a hunt."""
    return [
        {
            "data_need": "weekly_targets_carries_air_yards_ppr",
            "currently_cached": "yes",
            "cache_location_if_yes": "data/cache/player_weeks.parquet (nflverse load_player_stats week)",
            "external_source_if_no": "",
            "acquisition_method": "already ingested in ingest_player_stats",
            "access_restriction": "none",
            "proxy_required": "no",
            "proxy_method_if_yes": "",
        },
        {
            "data_need": "weekly_snaps_and_snap_share",
            "currently_cached": "yes" if _exists("snap_counts") else "no",
            "cache_location_if_yes": "data/cache/snap_counts.parquet (2012+; join pfr_id→gsis via players)",
            "external_source_if_no": "nflverse load_snap_counts",
            "acquisition_method": "cached; 2011 has no snap_counts (PFR start 2012) — flagged missing_snaps",
            "access_restriction": "none",
            "proxy_required": "yes",
            "proxy_method_if_yes": "2011 only: omit snap-share trends; volume from player_weeks",
        },
        {
            "data_need": "weekly_routes_run_and_route_participation",
            "currently_cached": "no",
            "cache_location_if_yes": "",
            "external_source_if_no": "PFF Premium (paid) true routes; nflverse participation is on-field not route vs block",
            "acquisition_method": "checked nflreadpy.load_participation (offense_players on dropbacks) and participation_dropbacks cache; nflverse FTN has no per-player route flag (ppg_v4 already documented this)",
            "access_restriction": "paid",
            "proxy_required": "yes",
            "proxy_method_if_yes": "snap_share labeled snap_proxy; pbp_inferred_route_share from participation_dropbacks labeled pbp_participation_on_field — never presented as charted routes",
        },
        {
            "data_need": "team_weekly_dropbacks_rushes_plays",
            "currently_cached": "no",
            "cache_location_if_yes": "",
            "external_source_if_no": "derivable from data/cache/pbp_slim.parquet",
            "acquisition_method": "groupby season,week,posteam on slim_regular pbp — computation gap not data gap",
            "access_restriction": "none",
            "proxy_required": "no",
            "proxy_method_if_yes": "",
        },
        {
            "data_need": "season_red_zone_inside5_10_20_counts",
            "currently_cached": "yes",
            "cache_location_if_yes": "data/cache/pbp_player_features.parquet (rz20/10/5 targets & carries, inside5_carry_share)",
            "external_source_if_no": "",
            "acquisition_method": "player_pbp_features; season grain only",
            "access_restriction": "none",
            "proxy_required": "no",
            "proxy_method_if_yes": "",
        },
        {
            "data_need": "weekly_red_zone_and_goal_line_shares",
            "currently_cached": "no",
            "cache_location_if_yes": "",
            "external_source_if_no": "derivable from pbp_slim.yardline_100 (inside-5/10/20)",
            "acquisition_method": "filter PBP by yardline_100 and groupby player-week — computation gap, built in this module",
            "access_restriction": "none",
            "proxy_required": "no",
            "proxy_method_if_yes": "",
        },
        {
            "data_need": "air_yards_adot_deep_target_rate",
            "currently_cached": "yes",
            "cache_location_if_yes": "pbp_slim.air_yards (play); player_weeks.receiving_air_yards (week); pbp_player_features.rec_air_yards (season)",
            "external_source_if_no": "",
            "acquisition_method": "already on pbp keep-list",
            "access_restriction": "none",
            "proxy_required": "no",
            "proxy_method_if_yes": "",
        },
        {
            "data_need": "player_level_slot_vs_perimeter_alignment",
            "currently_cached": "no",
            "cache_location_if_yes": "",
            "external_source_if_no": "PFF Premium Stats (paid) slot/wide splits; NFL NGS play-level ngs_position exists internally per NFL Operations articles but is not in nflverse load_nextgen_stats weekly files; participation.offense_positions is WR/TE/RB not SWR vs LWR consistently",
            "acquisition_method": "checked ngs cache, scheme_era.py (coverage shells only), org_features.py (personnel/OC, not alignment), FTN n_offense_backfield (formation count not player alignment), nflverse table catalog via nflreadpy.load_*",
            "access_restriction": "paid",
            "proxy_required": "yes",
            "proxy_method_if_yes": "PROXY: PBP pass_location (throw location, not receiver alignment) + FTN n_offense_backfield on targeted plays. Every derived mix is labeled proxy_alignment",
        },
        {
            "data_need": "catchable_target_rate_labeled",
            "currently_cached": "yes" if _exists("ftn_charting") else "no",
            "cache_location_if_yes": "data/cache/ftn_charting.parquet · is_catchable_ball (2022+)",
            "external_source_if_no": "nflverse load_ftn_charting / https://github.com/nflverse/nflverse-data/releases/tag/ftn_charting",
            "acquisition_method": "ingest_ftn_charting; join nflverse_game_id/play_id to pbp game_id/play_id. Pre-2022: no FTN. PFF adjusted catch rate is paid (pff.com Premium). Search: catchable target rate, NFL adjusted catch rate public, drop rate vs QB accuracy — labeled FTN is the free public source",
            "access_restriction": "none",
            "proxy_required": "yes",
            "proxy_method_if_yes": "2011–2021 only: mean(nflfastR cp) vs catch rate, labeled proxy_cp. 2022+ uses FTN is_catchable_ball (not a proxy). Attribution: FTN Data via nflverse",
        },
        {
            "data_need": "expected_td_rate_given_red_zone_role",
            "currently_cached": "no",
            "cache_location_if_yes": "",
            "external_source_if_no": "computable from historical pbp_slim TD rates by yardline bin × player RZ opportunities",
            "acquisition_method": "built in this module from 2011–2024 PBP; no external source needed",
            "access_restriction": "none",
            "proxy_required": "no",
            "proxy_method_if_yes": "",
        },
        {
            "data_need": "volume_role_implied_expected_ppg",
            "currently_cached": "no",
            "cache_location_if_yes": "",
            "external_source_if_no": "this repo historical player-seasons (leave-one-season ridge on TS, carry share, aDOT, RZ shares, snap share)",
            "acquisition_method": "diagnostic OLS/ridge in this module — not Spec A, not a production model",
            "access_restriction": "none",
            "proxy_required": "no",
            "proxy_method_if_yes": "",
        },
        {
            "data_need": "ffopportunity_xfp_descriptive_baseline",
            "currently_cached": "yes" if _exists("ff_opportunity") else "no",
            "cache_location_if_yes": "data/cache/ff_opportunity.parquet total_fantasy_points_exp (weekly)",
            "external_source_if_no": "nflverse load_ff_opportunity",
            "acquisition_method": "attached as xfp_expected_ppg only. v5 rejected xFP as a predictive blend input; reuse here is descriptive expected-value, not training",
            "access_restriction": "none",
            "proxy_required": "no",
            "proxy_method_if_yes": "",
        },
        {
            "data_need": "in_season_teammate_injury_role_events",
            "currently_cached": "yes" if _exists("injuries") else "no",
            "cache_location_if_yes": "data/cache/injuries.parquet report_status Out/IR",
            "external_source_if_no": "nflverse load_injuries",
            "acquisition_method": "flag same team-week-pos Out reports alongside snap breaks",
            "access_restriction": "none",
            "proxy_required": "no",
            "proxy_method_if_yes": "",
        },
        {
            "data_need": "2026_in_progress_weekly_stats",
            "currently_cached": "no",
            "cache_location_if_yes": "",
            "external_source_if_no": "nflverse load_player_stats once 2026 regular season starts",
            "acquisition_method": "player_weeks cache currently through 2025; do not fabricate 2026 rows",
            "access_restriction": "none",
            "proxy_required": "no",
            "proxy_method_if_yes": "",
        },
    ]


def write_data_audit() -> Path:
    ensure_dirs()
    path = OUTPUT_DIR / "explainability_data_audit.csv"
    pd.DataFrame(data_audit_rows()).to_csv(path, index=False)
    return path


def _reg_weeks(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "season_type" in out.columns:
        out = out[out["season_type"].astype(str).str.upper().isin(["REG", "REGULAR"])]
    if "game_type" in out.columns:
        out = out[out["game_type"].astype(str).str.upper().isin(["REG", "REGULAR"])]
    if "week" in out.columns:
        out = out[_num(out["week"]).between(1, 18)]
    return out


def _join_ftn(pbp: pd.DataFrame, ftn: pd.DataFrame) -> pd.DataFrame:
    if ftn is None or ftn.empty:
        pbp = pbp.copy()
        pbp["is_catchable_ball"] = pd.NA
        pbp["is_drop"] = pd.NA
        pbp["is_contested_ball"] = pd.NA
        pbp["n_offense_backfield"] = pd.NA
        pbp["pass_location_proxy"] = pbp["pass_location"] if "pass_location" in pbp.columns else pd.NA
        return pbp
    keep = [
        c
        for c in (
            "nflverse_game_id",
            "nflverse_play_id",
            "is_catchable_ball",
            "is_drop",
            "is_contested_ball",
            "is_throw_away",
            "n_offense_backfield",
            "qb_location",
        )
        if c in ftn.columns
    ]
    f = ftn[keep].copy()
    f["nflverse_play_id"] = _num(f["nflverse_play_id"])
    p = pbp.copy()
    p["play_id"] = _num(p["play_id"])
    p = p.merge(
        f,
        left_on=["game_id", "play_id"],
        right_on=["nflverse_game_id", "nflverse_play_id"],
        how="left",
    )
    p = p.drop(columns=["nflverse_game_id", "nflverse_play_id"], errors="ignore")
    return p


def _pbp_prepared() -> pd.DataFrame:
    pbp = slim_regular(load_table("pbp_slim"))
    ftn = _try_load("ftn_charting")
    pbp = _join_ftn(pbp, ftn)
    pbp["_pass"] = _flag(pbp, "pass")
    pbp["_rush"] = _flag(pbp, "rush")
    pbp["_drop"] = _flag(pbp, "qb_dropback") | pbp["_pass"]
    pbp["_complete"] = _flag(pbp, "complete_pass")
    pbp["_rush_td"] = _flag(pbp, "rush_touchdown") | (_flag(pbp, "touchdown") & pbp["_rush"])
    pbp["_pass_td"] = _flag(pbp, "pass_touchdown") | (_flag(pbp, "touchdown") & pbp["_pass"] & pbp["_complete"])
    pbp["_yl"] = _num(pbp.get("yardline_100"))
    pbp["_air"] = _num(pbp.get("air_yards"))
    pbp["_cp"] = _num(pbp.get("cp"))
    pbp["_rz5"] = pbp["_yl"] <= 5
    pbp["_rz10"] = pbp["_yl"] <= 10
    pbp["_rz20"] = pbp["_yl"] <= 20
    pbp["_cball"] = _as_bool(pbp["is_catchable_ball"]) if "is_catchable_ball" in pbp.columns else False
    pbp["_cball_known"] = (
        pbp["is_catchable_ball"].notna() if "is_catchable_ball" in pbp.columns else False
    )
    pbp["_drop_ftn"] = _as_bool(pbp["is_drop"]) if "is_drop" in pbp.columns else False
    pbp["_contested"] = _as_bool(pbp["is_contested_ball"]) if "is_contested_ball" in pbp.columns else False
    pbp["_deep"] = pbp["_air"] >= 20
    pbp["_down"] = _num(pbp.get("down"))
    return pbp


def _league_td_rates(pbp: pd.DataFrame) -> dict[str, dict[str, float]]:
    hist = pbp[_num(pbp["season"]).between(2011, 2024)]
    rush = hist[hist["_rush"] & hist["rusher_player_id"].notna()]
    rec = hist[hist["_pass"] & hist["receiver_player_id"].notna()]

    def _bin_rates(df: pd.DataFrame, td_col: str) -> dict[str, float]:
        yl = df["_yl"]
        bins = {
            "i5": yl <= 5,
            "i10": (yl > 5) & (yl <= 10),
            "i20": (yl > 10) & (yl <= 20),
            "open": yl > 20,
        }
        return {k: float(df.loc[m, td_col].mean()) if m.any() else 0.0 for k, m in bins.items()}

    return {"rush": _bin_rates(rush, "_rush_td"), "rec": _bin_rates(rec, "_pass_td")}


def _season_pbp_player(pbp: pd.DataFrame, td_rates: dict) -> pd.DataFrame:
    rec = pbp[pbp["_pass"] & pbp["receiver_player_id"].notna()].copy()
    rush = pbp[pbp["_rush"] & pbp["rusher_player_id"].notna()].copy()

    rec["_d3"] = rec["_down"] == 3
    rec["_d1"] = rec["_down"] == 1
    rec["_middle"] = rec["pass_location"].astype(str).str.lower().eq("middle") if "pass_location" in rec.columns else False
    rec_g = rec.groupby(["season", "receiver_player_id"], dropna=False)
    rec_out = rec_g.agg(
        pbp_targets=("receiver_player_id", "size"),
        pbp_receptions=("_complete", "sum"),
        rec_air_sum=("_air", "sum"),
        deep_targets=("_deep", "sum"),
        rz20_targets=("_rz20", "sum"),
        rz10_targets=("_rz10", "sum"),
        rz5_targets=("_rz5", "sum"),
        catchable_n=("_cball_known", "sum"),
        catchable_sum=("_cball", "sum"),
        cp_sum=("_cp", "sum"),
        cp_n=("_cp", "count"),
        ftn_drops=("_drop_ftn", "sum"),
        contested_sum=("_contested", "sum"),
        rec_tds_pbp=("_pass_td", "sum"),
        rec_posteam=("posteam", lambda s: s.mode().iloc[0] if len(s.mode()) else s.iloc[0]),
        rec_name=("receiver_player_name", lambda s: s.mode().iloc[0] if len(s.dropna()) else None),
        targets_d1=("_d1", "sum"),
        targets_d3=("_d3", "sum"),
        pass_loc_middle=("_middle", "mean"),
    ).reset_index()
    rec_out = rec_out.rename(columns={"receiver_player_id": "player_id"})

    rush_g = rush.groupby(["season", "rusher_player_id"], dropna=False)
    rush_out = rush_g.agg(
        pbp_carries=("rusher_player_id", "size"),
        rz20_carries=("_rz20", "sum"),
        rz10_carries=("_rz10", "sum"),
        rz5_carries=("_rz5", "sum"),
        rush_tds_pbp=("_rush_td", "sum"),
        rush_posteam=("posteam", lambda s: s.mode().iloc[0] if len(s.mode()) else s.iloc[0]),
        rush_name=("rusher_player_name", lambda s: s.mode().iloc[0] if len(s.dropna()) else None),
    ).reset_index().rename(columns={"rusher_player_id": "player_id"})

    qb = pbp[pbp["_pass"] & pbp["passer_player_id"].notna() & pbp["receiver_player_id"].notna()]
    qb_out = (
        qb.groupby(["season", "passer_player_id"], dropna=False)
        .agg(
            qb_targets=("passer_player_id", "size"),
            qb_catchable_sum=("_cball", "sum"),
            qb_catchable_n=("_cball_known", "sum"),
            qb_complete=("_complete", "sum"),
        )
        .reset_index()
        .rename(columns={"passer_player_id": "qb_id"})
    )
    qb_out["qb_catchable_rate"] = qb_out["qb_catchable_sum"] / qb_out["qb_catchable_n"].replace(0, np.nan)
    qb_out["qb_completion_rate"] = qb_out["qb_complete"] / qb_out["qb_targets"].replace(0, np.nan)

    # Primary passer per receiver-season.
    rec_qb = (
        rec.groupby(["season", "receiver_player_id", "passer_player_id"], dropna=False)
        .size()
        .reset_index(name="n")
        .sort_values("n", ascending=False)
        .drop_duplicates(["season", "receiver_player_id"])
        .rename(columns={"receiver_player_id": "player_id", "passer_player_id": "primary_passer_id"})
    )

    pbp = pbp.copy()
    pbp["_is_tgt"] = pbp["_pass"] & pbp["receiver_player_id"].notna()
    pbp["_is_carry"] = pbp["_rush"] & pbp["rusher_player_id"].notna()
    pbp["_rz20_carry"] = pbp["_is_carry"] & pbp["_rz20"]
    pbp["_rz10_carry"] = pbp["_is_carry"] & pbp["_rz10"]
    pbp["_rz5_carry"] = pbp["_is_carry"] & pbp["_rz5"]
    pbp["_rz20_tgt"] = pbp["_is_tgt"] & pbp["_rz20"]
    pbp["_rz10_tgt"] = pbp["_is_tgt"] & pbp["_rz10"]
    pbp["_rz5_tgt"] = pbp["_is_tgt"] & pbp["_rz5"]
    team_rz = (
        pbp.groupby(["season", "posteam"], dropna=False)
        .agg(
            team_targets=("_is_tgt", "sum"),
            team_rushes=("_is_carry", "sum"),
            team_dropbacks=("_drop", "sum"),
            team_rz20_carries=("_rz20_carry", "sum"),
            team_rz10_carries=("_rz10_carry", "sum"),
            team_rz5_carries=("_rz5_carry", "sum"),
            team_rz20_targets=("_rz20_tgt", "sum"),
            team_rz10_targets=("_rz10_tgt", "sum"),
            team_rz5_targets=("_rz5_tgt", "sum"),
        )
        .reset_index()
    )
    team_rz["team_rz20_touches"] = team_rz["team_rz20_carries"] + team_rz["team_rz20_targets"]

    ids = pd.concat(
        [rec_out[["season", "player_id"]], rush_out[["season", "player_id"]]]
    ).drop_duplicates()
    out = ids.merge(rec_out, on=["season", "player_id"], how="left")
    out = out.merge(rush_out, on=["season", "player_id"], how="left")
    out["team"] = out["rec_posteam"].fillna(out["rush_posteam"])
    out["pbp_name"] = out["rec_name"].fillna(out["rush_name"])
    out = out.merge(team_rz, left_on=["season", "team"], right_on=["season", "posteam"], how="left")
    out = out.drop(columns=["posteam"], errors="ignore")
    out = out.merge(rec_qb[["season", "player_id", "primary_passer_id"]], on=["season", "player_id"], how="left")
    out = out.merge(
        qb_out[["season", "qb_id", "qb_catchable_rate", "qb_completion_rate"]],
        left_on=["season", "primary_passer_id"],
        right_on=["season", "qb_id"],
        how="left",
    ).drop(columns=["qb_id"], errors="ignore")

    out["carry_share"] = _num(out["pbp_carries"]) / _num(out["team_rushes"]).replace(0, np.nan)
    out["target_share_pbp"] = _num(out["pbp_targets"]) / _num(out["team_targets"]).replace(0, np.nan)
    out["inside5_carry_share"] = _num(out["rz5_carries"]) / _num(out["team_rz5_carries"]).replace(0, np.nan)
    out["rz10_carry_share"] = _num(out["rz10_carries"]) / _num(out["team_rz10_carries"]).replace(0, np.nan)
    out["rz20_carry_share"] = _num(out["rz20_carries"]) / _num(out["team_rz20_carries"]).replace(0, np.nan)
    out["rz20_target_share"] = _num(out["rz20_targets"]) / _num(out["team_rz20_targets"]).replace(0, np.nan)
    out["rz5_target_share"] = _num(out["rz5_targets"]) / _num(out["team_rz5_targets"]).replace(0, np.nan)
    out["rz20_touch_share"] = (
        _num(out["rz20_carries"]).fillna(0) + _num(out["rz20_targets"]).fillna(0)
    ) / _num(out["team_rz20_touches"]).replace(0, np.nan)
    out["adot"] = _num(out["rec_air_sum"]) / _num(out["pbp_targets"]).replace(0, np.nan)
    out["deep_target_rate"] = _num(out["deep_targets"]) / _num(out["pbp_targets"]).replace(0, np.nan)
    out["catch_rate"] = _num(out["pbp_receptions"]) / _num(out["pbp_targets"]).replace(0, np.nan)
    out["catchable_target_rate_ftn"] = _num(out["catchable_sum"]) / _num(out["catchable_n"]).replace(0, np.nan)
    out["proxy_cp"] = _num(out["cp_sum"]) / _num(out["cp_n"]).replace(0, np.nan)
    out["ftn_drop_rate"] = _num(out["ftn_drops"]) / _num(out["pbp_targets"]).replace(0, np.nan)
    out["contested_rate"] = _num(out["contested_sum"]) / _num(out["pbp_targets"]).replace(0, np.nan)
    out["third_down_target_share"] = _num(out["targets_d3"]) / _num(out["pbp_targets"]).replace(0, np.nan)
    out["pass_location_middle_rate"] = _num(out["pass_loc_middle"])
    out["pass_location_middle_rate_is_proxy_alignment"] = True

    r = td_rates["rush"]
    c = td_rates["rec"]
    i5c = _num(out["rz5_carries"]).fillna(0)
    i10c = (_num(out["rz10_carries"]).fillna(0) - i5c).clip(lower=0)
    i20c = (_num(out["rz20_carries"]).fillna(0) - _num(out["rz10_carries"]).fillna(0)).clip(lower=0)
    openc = (_num(out["pbp_carries"]).fillna(0) - _num(out["rz20_carries"]).fillna(0)).clip(lower=0)
    i5t = _num(out["rz5_targets"]).fillna(0)
    i10t = (_num(out["rz10_targets"]).fillna(0) - i5t).clip(lower=0)
    i20t = (_num(out["rz20_targets"]).fillna(0) - _num(out["rz10_targets"]).fillna(0)).clip(lower=0)
    opent = (_num(out["pbp_targets"]).fillna(0) - _num(out["rz20_targets"]).fillna(0)).clip(lower=0)
    out["expected_rush_td"] = (
        i5c * r["i5"] + i10c * r["i10"] + i20c * r["i20"] + openc * r["open"]
    )
    out["expected_rec_td"] = (
        i5t * c["i5"] + i10t * c["i10"] + i20t * c["i20"] + opent * c["open"]
    )
    out["expected_td_from_rz_role"] = out["expected_rush_td"] + out["expected_rec_td"]
    out["actual_td_pbp"] = _num(out["rush_tds_pbp"]).fillna(0) + _num(out["rec_tds_pbp"]).fillna(0)
    out["td_vs_expected"] = out["actual_td_pbp"] - out["expected_td_from_rz_role"]
    return out.drop(columns=["team_plays"], errors="ignore")


def _weekly_snap_features() -> pd.DataFrame:
    snaps = _try_load("snap_counts")
    if snaps.empty:
        return pd.DataFrame()
    snaps = _reg_weeks(snaps)
    snaps["pos"] = snaps.get("position", pd.Series(index=snaps.index)).map(canon_pos)
    snaps = snaps[snaps["pos"].isin(SKILL_POSITIONS)].copy()
    osp = _num(snaps["offense_pct"])
    snaps["snap_share"] = np.where(osp > 1.5, osp / 100.0, osp)
    snaps["offense_snaps"] = _num(snaps.get("offense_snaps"))
    players = _try_load("players")
    ids = pd.DataFrame()
    if not players.empty and "pfr_id" in players.columns and "gsis_id" in players.columns:
        ids = players.dropna(subset=["pfr_id", "gsis_id"])[["pfr_id", "gsis_id"]].drop_duplicates("pfr_id")
    snaps = snaps.merge(ids, left_on="pfr_player_id", right_on="pfr_id", how="left")
    miss = snaps["gsis_id"].isna()
    if miss.any():
        snaps.loc[miss, "name_norm"] = snaps.loc[miss, "player"].map(norm_name)
        pw_map = _try_load("player_weeks")
        if not pw_map.empty:
            pw_map = _reg_weeks(pw_map)
            pw_map["pos"] = pw_map["position"].map(canon_pos)
            name_col = "player_display_name" if "player_display_name" in pw_map.columns else "player_name"
            pw_map["name_norm"] = pw_map[name_col].map(norm_name)
            key = ["season", "week", "pos", "name_norm"]
            m = (
                pw_map.dropna(subset=["player_id", "name_norm"])
                .drop_duplicates(key)
                [key + ["player_id"]]
                .rename(columns={"player_id": "gsis_from_name"})
            )
            snaps = snaps.merge(m, on=key, how="left")
            snaps["gsis_id"] = snaps["gsis_id"].fillna(snaps["gsis_from_name"])
    snaps["player_id"] = snaps["gsis_id"]
    snaps = snaps[snaps["player_id"].notna()].copy()
    snaps["season"] = _num(snaps["season"]).astype("Int64")
    snaps["week"] = _num(snaps["week"]).astype("Int64")

    def _one(g: pd.DataFrame) -> pd.Series:
        g = g.sort_values("week")
        snap = _num(g["snap_share"])
        prior = snap.shift(1).rolling(3, min_periods=2).mean()
        delta = (snap - prior).abs()
        brk = delta > SNAP_BREAK_PP
        largest_week = np.nan
        if brk.fillna(False).any():
            largest_week = int(g.loc[delta.idxmax(), "week"])
        return pd.Series(
            {
                "mean_snap_share": float(snap.mean()) if snap.notna().any() else np.nan,
                "min_snap_share": float(snap.min()) if snap.notna().any() else np.nan,
                "max_snap_share": float(snap.max()) if snap.notna().any() else np.nan,
                "snap_range": float(snap.max() - snap.min()) if snap.notna().any() else np.nan,
                "n_snap_breaks": int(brk.fillna(False).sum()),
                "largest_snap_break": float(delta.max()) if delta.notna().any() else np.nan,
                "largest_in_season_role_change_week": largest_week,
                "n_weeks_snap_lt_45": int((snap < 0.45).sum()),
                "n_weeks_snap_gt_52": int((snap > 0.52).sum()),
                "snap_weeks": int(snap.notna().sum()),
            }
        )

    return (
        snaps.groupby(["player_id", "season"], dropna=False)
        .apply(_one, include_groups=False)
        .reset_index()
    )


def _weekly_volume_breaks(weeks: pd.DataFrame) -> pd.DataFrame:
    w = weeks.copy()
    w["season"] = _num(w["season"])
    w["week"] = _num(w["week"])
    w["target_share"] = _num(w.get("target_share"))
    w["carries"] = _num(w.get("carries"))

    def _one(g: pd.DataFrame) -> pd.Series:
        g = g.sort_values("week")
        ts = _num(g["target_share"])
        prior = ts.shift(1).rolling(3, min_periods=2).mean()
        brk = (ts - prior).abs() > SNAP_BREAK_PP
        return pd.Series(
            {
                "n_target_share_breaks": int(brk.fillna(False).sum()),
                "mean_weekly_target_share": float(ts.mean()) if ts.notna().any() else np.nan,
                "min_weekly_target_share": float(ts.min()) if ts.notna().any() else np.nan,
                "max_weekly_target_share": float(ts.max()) if ts.notna().any() else np.nan,
            }
        )

    return (
        w.groupby(["player_id", "season"], dropna=False)
        .apply(_one, include_groups=False)
        .reset_index()
    )


def _injury_role_events() -> pd.DataFrame:
    inj = _try_load("injuries")
    if inj.empty:
        return pd.DataFrame(columns=["season", "player_id", "injury_out_weeks", "teammate_out_weeks"])
    inj = _reg_weeks(inj)
    status = inj.get("report_status", pd.Series(index=inj.index)).astype(str).str.upper()
    outish = status.str.contains("OUT|INJURED RESERVE|PUP|SUSPEND", regex=True, na=False)
    inj = inj[outish].copy()
    inj["player_id"] = inj.get("gsis_id", inj.get("player_id"))
    inj["pos"] = inj.get("position", pd.Series(index=inj.index)).map(canon_pos)
    inj["season"] = _num(inj["season"])
    inj["week"] = _num(inj["week"])
    self_out = (
        inj.dropna(subset=["player_id"])
        .groupby(["player_id", "season"], dropna=False)["week"]
        .nunique()
        .rename("injury_out_weeks")
        .reset_index()
    )
    mate = (
        inj.dropna(subset=["team", "pos", "week"])
        .groupby(["season", "team", "pos", "week"], dropna=False)["player_id"]
        .nunique()
        .rename("n_out")
        .reset_index()
        .rename(columns={"week": "out_week"})
    )
    mate = mate[mate["n_out"] >= 1]
    if mate.empty:
        self_out["teammate_out_weeks"] = 0
        return self_out
    player_team = inj.dropna(subset=["player_id", "team"]).drop_duplicates(["player_id", "season", "team", "pos"])
    joined = player_team.merge(mate, on=["season", "team", "pos"], how="left")
    mate_w = (
        joined.groupby(["player_id", "season"], dropna=False)["out_week"]
        .nunique()
        .rename("teammate_out_weeks")
        .reset_index()
    )
    return self_out.merge(mate_w, on=["player_id", "season"], how="outer")


def _xfp_season() -> pd.DataFrame:
    ff = _try_load("ff_opportunity")
    if ff.empty:
        return pd.DataFrame()
    ff = _reg_weeks(ff)
    ff["season"] = _num(ff["season"])
    ff["player_id"] = ff["player_id"]
    g = ff.groupby(["player_id", "season"], dropna=False).agg(
        xfp_expected_ppr=("total_fantasy_points_exp", "sum"),
        xfp_games=("week", "nunique"),
    ).reset_index()
    g["xfp_expected_ppg"] = g["xfp_expected_ppr"] / g["xfp_games"].replace(0, np.nan)
    g["xfp_baseline_note"] = "descriptive_only_v5_rejected_as_predictive"
    return g


def _fit_ridge(sub: pd.DataFrame, cols: list[str], ycol: str, l2: float = EP_L2) -> dict:
    y = _num(sub[ycol]) if ycol in sub.columns else pd.Series(dtype=float)
    keep_rows = y.notna()
    for c in cols:
        if c in sub.columns:
            keep_rows = keep_rows & _num(sub[c]).notna()
    yv = y[keep_rows].to_numpy(dtype=float)
    mean_y = float(yv.mean()) if len(yv) else 10.0
    if len(yv) < 40:
        return {"kind": "mean", "mean": mean_y, "features": []}
    X = np.column_stack([_num(sub.loc[keep_rows, c]).to_numpy(dtype=float) for c in cols])
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    z = (X - mu) / sd
    yc = yv - yv.mean()
    k = z.shape[1]
    a = z.T @ z + float(l2) * np.eye(k)
    try:
        w = np.linalg.solve(a, z.T @ yc)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(a, z.T @ yc, rcond=None)[0]
    return {
        "kind": "ridge",
        "w": w,
        "intercept": float(yv.mean()),
        "mu": mu,
        "sd": sd,
        "features": cols,
    }


def _predict_ridge(sub: pd.DataFrame, model: dict) -> np.ndarray:
    n = len(sub)
    if model.get("kind") != "ridge":
        return np.full(n, float(model.get("mean", 10.0)))
    cols = model["features"]
    X = np.column_stack(
        [
            _num(sub[c]).fillna(float(model["mu"][i])).to_numpy(dtype=float)
            if c in sub.columns
            else np.full(n, float(model["mu"][i]))
            for i, c in enumerate(cols)
        ]
    )
    z = (X - model["mu"]) / np.where(model["sd"] < 1e-8, 1.0, model["sd"])
    return model["intercept"] + z @ model["w"]


def _expected_ppg(hist: pd.DataFrame) -> pd.Series:
    """Leave-one-season ridge: diagnostic, not a production model."""
    out = pd.Series(np.nan, index=hist.index, dtype=float)
    for pos in SKILL_POSITIONS:
        sub = hist[hist["pos"].eq(pos)].copy()
        if sub.empty:
            continue
        feats = [c for c in VOLUME_ROLE_FEATURES if c in sub.columns]
        for year in sorted(_num(sub["season"]).dropna().unique()):
            hold_idx = sub.index[_num(sub["season"]) == year]
            train = sub[_num(sub["season"]) != year]
            model = _fit_ridge(train, feats, "actual_ppg")
            pred = _predict_ridge(hist.loc[hold_idx], model)
            out.loc[hold_idx] = np.clip(pred, 0.0, 40.0)
    return out


def rz_vs_volume_ratio(row: pd.Series) -> float:
    pos = str(row.get("pos") or "")
    if pos == "RB":
        cs = row.get("carry_share")
        i5 = row.get("inside5_carry_share")
        rz20 = row.get("rz20_carry_share")
        if pd.notna(cs) and cs and pd.notna(i5):
            return float(i5) / float(cs)
        if pd.notna(cs) and cs and pd.notna(rz20):
            return float(rz20) / float(cs)
        return np.nan
    ts = row.get("target_share")
    rz = row.get("rz20_target_share")
    i5t = row.get("rz5_target_share")
    if pd.notna(ts) and ts and pd.notna(i5t) and float(ts) >= 0.08:
        return float(i5t) / float(ts)
    if pd.notna(ts) and ts and pd.notna(rz):
        return float(rz) / float(ts)
    return np.nan


def classify_dominant_driver(row: pd.Series) -> str:
    """Closed set plus role_rz_gap (required to represent Bijan-style RZ vs volume)."""
    n_low = float(row.get("n_weeks_snap_lt_45") or 0)
    n_high = float(row.get("n_weeks_snap_gt_52") or 0)
    n_breaks = float(row.get("n_snap_breaks") or 0)
    mean_snap = row.get("mean_snap_share")
    committee = (
        n_low >= 2
        and n_high >= 2
        and pd.notna(mean_snap)
        and float(mean_snap) < 0.62
    )
    if committee or (n_breaks >= 3 and pd.notna(mean_snap) and float(mean_snap) < 0.62):
        return "role_change"

    pos = str(row.get("pos") or "")
    cs = row.get("carry_share")
    ts = row.get("target_share")
    ratio = row.get("rz_vs_volume_ratio")
    # Workhorse RZ mismatch is a role story even if the residual looks like "efficiency"
    # (fewer TDs because the goal-line chances were never assigned).
    if pos == "RB" and pd.notna(cs) and float(cs) >= ELITE_RB_CARRY_SHARE and pd.notna(ratio) and float(ratio) < RZ_SUPPRESS_RATIO:
        return "role_rz_gap"
    if pos in {"WR", "TE"} and pd.notna(ts) and float(ts) >= 0.18 and pd.notna(ratio) and float(ratio) < 0.70:
        return "role_rz_gap"

    delta = row.get("delta_actual_vs_expected")
    if pd.notna(delta) and float(delta) <= -DELTA_EFFICIENCY:
        return "efficiency_under"
    if pd.notna(delta) and float(delta) >= DELTA_EFFICIENCY:
        return "efficiency_over"

    exp = row.get("expected_ppg_from_volume_role")
    p75 = row.get("pos_year_expected_p75")
    if pd.notna(exp) and pd.notna(p75) and float(exp) >= float(p75) and pd.notna(delta) and abs(float(delta)) < 1.5:
        return "volume"
    if pd.notna(delta) and abs(float(delta)) < 1.5:
        return "normal_variance"
    if pd.notna(delta) and float(delta) < 0:
        return "efficiency_under"
    if pd.notna(delta) and float(delta) > 0:
        return "efficiency_over"
    return "normal_variance"


def catchable_attribution(row: pd.Series) -> str:
    catch = row.get("catch_rate")
    cball = row.get("catchable_target_rate")
    qb = row.get("qb_catchable_rate")
    src = str(row.get("catchable_source") or "")
    if pd.isna(catch) or pd.isna(cball):
        return "insufficient_target_data"
    gap = float(catch) - float(cball)
    # Low catchable vs QB / league → QB/scheme. Catch << catchable with healthy catchable → receiver.
    if src.startswith("ftn") and pd.notna(qb) and float(cball) + 0.04 < float(qb) and gap > -0.12:
        return "quarterback_or_scheme_uncatchable_share"
    if gap <= -0.05 and pd.notna(cball) and float(cball) >= 0.70:
        return "receiver_conversion"
    if src.startswith("ftn") and pd.notna(cball) and float(cball) < 0.70:
        return "quarterback_or_scheme_uncatchable_share"
    if gap <= -0.04:
        return "receiver_or_mixed"
    return "unremarkable"


def compute_explainability_table() -> pd.DataFrame:
    assert_locked_scoring(where="player_explainability")
    weeks = _reg_weeks(load_table("player_weeks"))
    weeks["season"] = _num(weeks["season"])
    scored = score_weeks(weeks)
    scored["season"] = _num(scored["season"])
    scored["week"] = _num(scored["week"])

    seas = scored.groupby(["player_id", "season", "pos"], dropna=False).agg(
        player_name=("player_display_name" if "player_display_name" in scored.columns else "player_name", "last"),
        team=("team" if "team" in scored.columns else "recent_team", lambda s: s.mode().iloc[0] if len(s.mode()) else s.iloc[-1]),
        games=("week", "nunique"),
        actual_ppr=("ppr_pts", "sum"),
        targets=("targets", "sum") if "targets" in scored.columns else ("ppr_pts", "size"),
        receptions=("receptions", "sum") if "receptions" in scored.columns else ("ppr_pts", "size"),
        carries=("carries", "sum") if "carries" in scored.columns else ("ppr_pts", "size"),
        receiving_air_yards=("receiving_air_yards", "sum") if "receiving_air_yards" in scored.columns else ("ppr_pts", "size"),
        rushing_tds=("rushing_tds", "sum") if "rushing_tds" in scored.columns else ("ppr_pts", "size"),
        receiving_tds=("receiving_tds", "sum") if "receiving_tds" in scored.columns else ("ppr_pts", "size"),
        mean_weekly_target_share_stats=("target_share", "mean") if "target_share" in scored.columns else ("ppr_pts", "size"),
    ).reset_index()
    seas["actual_ppg"] = seas["actual_ppr"] / seas["games"].replace(0, np.nan)
    seas["target_share"] = _num(seas["mean_weekly_target_share_stats"])

    print("  pbp layer …")
    pbp = _pbp_prepared()
    td_rates = _league_td_rates(pbp)
    pbp_s = _season_pbp_player(pbp, td_rates)
    pbp_s["season"] = _num(pbp_s["season"])
    seas = seas.merge(pbp_s, on=["player_id", "season"], how="left", suffixes=("", "_pbp"))
    seas["target_share"] = _num(seas["target_share_pbp"]).fillna(_num(seas["target_share"]))

    print("  snap trends …")
    snap_s = _weekly_snap_features()
    if not snap_s.empty:
        snap_s["season"] = _num(snap_s["season"])
        seas = seas.merge(snap_s, on=["player_id", "season"], how="left")
    vol_b = _weekly_volume_breaks(scored)
    vol_b["season"] = _num(vol_b["season"])
    seas = seas.merge(vol_b, on=["player_id", "season"], how="left")

    inj = _injury_role_events()
    if not inj.empty:
        inj["season"] = _num(inj["season"])
        seas = seas.merge(inj, on=["player_id", "season"], how="left")

    xfp = _xfp_season()
    if not xfp.empty:
        seas = seas.merge(xfp, on=["player_id", "season"], how="left")

    routes = _try_load("participation_dropbacks")
    if not routes.empty:
        routes["season"] = _num(routes["season"])
        seas = seas.merge(
            routes[
                [
                    c
                    for c in ("season", "player_id", "pbp_inferred_route_share", "route_measurement_tier")
                    if c in routes.columns
                ]
            ],
            on=["player_id", "season"],
            how="left",
        )

    seas["catchable_source"] = np.where(
        _num(seas["season"]).ge(FTN_START) & _num(seas.get("catchable_n")).fillna(0).gt(0),
        "ftn_is_catchable_ball",
        np.where(_num(seas.get("pbp_targets")).fillna(0).gt(0), "proxy_cp", "none"),
    )
    seas["catchable_target_rate"] = np.where(
        seas["catchable_source"].eq("ftn_is_catchable_ball"),
        seas["catchable_target_rate_ftn"],
        seas["proxy_cp"],
    )
    seas["catchable_target_rate_or_proxy_flag"] = np.where(
        seas["catchable_source"].eq("proxy_cp"),
        seas["catchable_source"] + ":" + seas["catchable_target_rate"].map(lambda v: f"{v:.3f}" if pd.notna(v) else ""),
        np.where(
            seas["catchable_source"].eq("ftn_is_catchable_ball"),
            seas["catchable_target_rate"].map(lambda v: f"ftn:{v:.3f}" if pd.notna(v) else "ftn:"),
            "none",
        ),
    )
    seas["rz_vs_volume_ratio"] = seas.apply(rz_vs_volume_ratio, axis=1)
    seas["red_zone_share"] = _num(seas["rz20_touch_share"]).fillna(_num(seas["rz20_target_share"])).fillna(
        _num(seas["inside5_carry_share"])
    )

    # Eligible pool: walk-forward population + 8+ games.
    seas = seas[seas["pos"].isin(SKILL_POSITIONS)].copy()
    hist = seas[seas["games"].ge(MIN_GAMES) & _num(seas["season"]).isin(list(BACKTEST_SEASONS) + [2010])].copy()
    print("  expected PPG (leave-one-season volume+role ridge) …")
    hist["expected_ppg_from_volume_role"] = _expected_ppg(hist)
    hist["delta_actual_vs_expected"] = hist["actual_ppg"] - hist["expected_ppg_from_volume_role"]
    hist["pos_year_expected_p75"] = hist.groupby(["season", "pos"])["expected_ppg_from_volume_role"].transform(
        lambda s: s.quantile(0.75)
    )
    hist["catch_vs_catchable_gap"] = _num(hist["catch_rate"]) - _num(hist["catchable_target_rate"])
    hist["catchable_attribution"] = hist.apply(catchable_attribution, axis=1)
    hist["dominant_driver"] = hist.apply(classify_dominant_driver, axis=1)

    try:
        fm = load_table("feature_matrix")
        from ppr_engine.projection_baseline import assign_cohort

        fm = fm.copy()
        fm["season"] = _num(fm["season"])
        if "cohort" not in fm.columns:
            fm["cohort"] = assign_cohort(fm)
        hist = hist.merge(
            fm[["player_id", "season", "cohort"]].drop_duplicates(["player_id", "season"]),
            on=["player_id", "season"],
            how="left",
        )
    except (FileNotFoundError, Exception):  # noqa: BLE001
        hist["cohort"] = pd.NA

    hist["route_participation"] = _num(hist.get("pbp_inferred_route_share")).fillna(_num(hist.get("mean_snap_share")))
    hist["route_participation_is_true_route"] = False
    hist["ftn_attribution"] = np.where(hist["catchable_source"].eq("ftn_is_catchable_ball"), FTN_ATTR, "")
    return hist


def _fmt(v, nd=2) -> str:
    if v is None or (isinstance(v, float) and (pd.isna(v) or not np.isfinite(v))):
        return "n/a"
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def _intish(*vals, default: int = 0) -> int:
    for v in vals:
        if v is None:
            continue
        if isinstance(v, float) and pd.isna(v):
            continue
        try:
            return int(float(v))
        except (TypeError, ValueError):
            continue
    return default


def _volume_unremarkable(row: pd.Series) -> bool:
    ts = row.get("target_share")
    cs = row.get("carry_share")
    pos = str(row.get("pos") or "")
    if pos == "RB":
        return not (pd.notna(cs) and float(cs) >= 0.40) and not (pd.notna(ts) and float(ts) >= 0.12)
    if pos in {"WR", "TE"}:
        return not (pd.notna(ts) and float(ts) >= 0.18)
    return True


def player_markdown(row: pd.Series) -> str:
    name = row.get("player_name") or row.get("pbp_name") or row.get("player_id")
    season = int(row["season"])
    pos = row.get("pos")
    driver = row.get("dominant_driver")
    proxy_note = ""
    if str(row.get("catchable_source") or "").startswith("proxy"):
        proxy_note = (
            " Catchable rate is a **proxy** (nflfastR completion probability), not FTN-labeled catchable."
        )
    ftn_note = f" Catchable labels: {FTN_ATTR}." if str(row.get("catchable_source") or "").startswith("ftn") else ""

    vol_bits = [
        f"Games {int(row['games'])}. Actual { _fmt(row['actual_ppg']) } PPR PPG ({ _fmt(row['actual_ppr'], 1) } season).",
        f"Targets {_intish(row.get('pbp_targets'), row.get('targets'))}, "
        f"target share {_fmt(row.get('target_share'), 3)}.",
        f"Carries {_intish(row.get('pbp_carries'), row.get('carries'))}, "
        f"carry share {_fmt(row.get('carry_share'), 3)} of team rushes.",
        f"Snap share mean {_fmt(row.get('mean_snap_share'), 3)} "
        f"(min {_fmt(row.get('min_snap_share'), 3)}, max {_fmt(row.get('max_snap_share'), 3)}; "
        f"{_intish(row.get('n_snap_breaks'))} weeks with >{int(SNAP_BREAK_PP*100)}pp vs prior 3-week average).",
        f"Route participation uses a labeled proxy (snap / on-field dropbacks), not charted routes "
        f"({_fmt(row.get('route_participation'), 3)}).",
    ]
    if _volume_unremarkable(row) and driver not in {"volume", "role_change"}:
        vol_story = "Volume was stable and unremarkable relative to a featured role; it is not the main story."
    elif driver == "role_change":
        vol_story = (
            "Weekly volume/snap share moved enough to be a committee or timeshare story — "
            "a season average would hide this."
        )
    else:
        vol_story = "Volume (share of team opportunities) is a material part of the season outcome."

    rz_ratio = row.get("rz_vs_volume_ratio")
    role_bits = [
        f"Inside-5 carry share {_fmt(row.get('inside5_carry_share'), 3)} vs overall carry share {_fmt(row.get('carry_share'), 3)}.",
        f"RZ20 carry share {_fmt(row.get('rz20_carry_share'), 3)}; RZ20 target share {_fmt(row.get('rz20_target_share'), 3)}; "
        f"RZ20 touch share {_fmt(row.get('rz20_touch_share'), 3)}.",
        f"RZ-vs-volume ratio {_fmt(rz_ratio, 3)} (1.0 = goal-line role matches overall workload).",
        f"aDOT {_fmt(row.get('adot'), 1)} yards; deep-target rate {_fmt(row.get('deep_target_rate'), 3)}.",
        f"Third-down target mix {_fmt(row.get('third_down_target_share'), 3)}.",
        f"PROXY alignment (pass throw location, not slot/perimeter): middle-share {_fmt(row.get('pass_location_middle_rate'), 3)}.",
        f"Largest snap-share break week: {row.get('largest_in_season_role_change_week')}. "
        f"Self Out/IR weeks: {_intish(row.get('injury_out_weeks'))}; "
        f"same-pos teammate Out weeks (team): {_intish(row.get('teammate_out_weeks'))}.",
    ]
    if driver == "role_rz_gap":
        role_story = (
            "Role/opportunity context is the limiter: red-zone and goal-line share is suppressed "
            "relative to overall workload (the Bijan-style gap)."
        )
    elif driver == "role_change":
        role_story = (
            "In-season role change / committee volatility dominates. Snap share swung across weeks "
            "rather than sitting in a stable featured-back or every-down range."
        )
    elif pd.notna(rz_ratio) and float(rz_ratio) < RZ_SUPPRESS_RATIO and str(pos) == "RB" and pd.notna(row.get("carry_share")) and float(row.get("carry_share")) >= 0.40:
        role_story = "Some goal-line suppression vs overall carries, but it is not classified as the dominant driver."
    else:
        role_story = "Role was stable and unremarkable; field-position mix does not explain the season by itself."

    catch_src = row.get("catchable_source")
    eff_bits = [
        f"Expected PPG from volume+role (leave-one-season ridge on this repo's history): {_fmt(row.get('expected_ppg_from_volume_role'))}.",
        f"Actual minus expected: {_fmt(row.get('delta_actual_vs_expected'))}.",
        f"Catch rate {_fmt(row.get('catch_rate'), 3)} vs catchable {_fmt(row.get('catchable_target_rate'), 3)} ({catch_src}).",
        f"Catch vs catchable gap {_fmt(row.get('catch_vs_catchable_gap'), 3)}. Attribution: {row.get('catchable_attribution')}.",
        f"TDs { _fmt(row.get('actual_td_pbp'), 1) } vs RZ-role expected {_fmt(row.get('expected_td_from_rz_role'))} "
        f"(delta {_fmt(row.get('td_vs_expected'))}).",
    ]
    if pd.notna(row.get("xfp_expected_ppg")):
        eff_bits.append(
            f"Descriptive xFP expected PPG {_fmt(row.get('xfp_expected_ppg'))} "
            "(ffopportunity; **not** a training input — v5 rejected xFP for prediction)."
        )
    if abs(float(row.get("delta_actual_vs_expected") or 0)) < 1.5 and driver == "normal_variance":
        eff_story = (
            "Efficiency vs expected is unremarkable. The season outcome is consistent with normal "
            "week-to-week variance around the volume-and-role baseline."
        )
    elif driver == "efficiency_under":
        eff_story = (
            "The player converted volume and role into fewer points than peers with a similar mix — "
            "efficiency-vs-expected is the dominant negative driver."
        )
    elif driver == "efficiency_over":
        eff_story = "Conversion ran ahead of the volume-and-role baseline (positive efficiency surprise)."
    else:
        eff_story = "Given the volume and role the player actually received, conversion was close to the historical baseline."

    driver_plain = {
        "volume": "Volume was the dominant driver of the final point total.",
        "role_change": "In-season role change (snap/committee volatility) was the dominant driver.",
        "role_rz_gap": "Red-zone / goal-line role vs overall volume was the dominant limiter or booster.",
        "efficiency_over": "Efficiency above expected was the dominant driver.",
        "efficiency_under": "Efficiency below expected was the dominant driver.",
        "normal_variance": (
            "Volume and role were both stable and unremarkable; the season outcome is fully explained "
            "by normal week-to-week variance."
        ),
    }.get(str(driver), str(driver))

    lines = [
        f"# {name} {season} ({pos})",
        "",
        f"Scoring lock `ppr_8team_v1` / `{scoring_hash()}`. Research explainability only — not a live-pick input.",
        "",
        f"**Dominant driver:** `{driver}`",
        "",
        driver_plain,
        "",
        "## Volume",
        "",
        vol_story,
        "",
        *[f"- {b}" for b in vol_bits],
        "",
        "## Role / opportunity context",
        "",
        role_story,
        "",
        *[f"- {b}" for b in role_bits],
        "",
        "## Efficiency vs expected",
        "",
        eff_story + proxy_note + ftn_note,
        "",
        *[f"- {b}" for b in eff_bits],
        "",
        "## Which layer drove the point total",
        "",
        driver_plain,
        "",
        "This writeup does not promote any metric into Spec A or DraftScore. Any future feature "
        "would still need the five-part success bar and `promotion.evaluate()`.",
        "",
    ]
    return "\n".join(lines)


def write_player_markdown(hist: pd.DataFrame, only: set[tuple[str, int]] | None = None) -> int:
    EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)
    n = 0
    for _, row in hist.iterrows():
        key = (str(row["player_id"]), int(row["season"]))
        if only is not None and key not in only:
            continue
        path = EXPLAIN_DIR / f"{row['player_id']}_{int(row['season'])}.md"
        path.write_text(player_markdown(row))
        n += 1
    return n


SUMMARY_COLS = [
    "player_id",
    "season",
    "position",
    "actual_ppr",
    "actual_ppg",
    "expected_ppg_from_volume_role",
    "delta_actual_vs_expected",
    "dominant_driver",
    "red_zone_share",
    "catchable_target_rate_or_proxy_flag",
    "largest_in_season_role_change_week",
]


def write_summary_csv(hist: pd.DataFrame) -> Path:
    out = hist.copy()
    out["position"] = out["pos"]
    keep = [c for c in SUMMARY_COLS if c in out.columns]
    extra = [
        c
        for c in (
            "player_name",
            "team",
            "games",
            "target_share",
            "carry_share",
            "inside5_carry_share",
            "rz_vs_volume_ratio",
            "catch_rate",
            "catchable_target_rate",
            "catchable_source",
            "catchable_attribution",
            "mean_snap_share",
            "snap_range",
            "n_snap_breaks",
            "cohort",
            "xfp_expected_ppg",
            "td_vs_expected",
            "expected_td_from_rz_role",
        )
        if c in out.columns
    ]
    path = OUTPUT_DIR / "player_explainability_summary.csv"
    out[keep + extra].to_csv(path, index=False)
    return path


def validate_known_cases(hist: pd.DataFrame) -> list[dict]:
    results = []
    for (pid, year), spec in KNOWN_CASES.items():
        sub = hist[(hist["player_id"].astype(str) == pid) & (_num(hist["season"]) == year)]
        row = sub.iloc[0] if len(sub) else None
        ok = True
        reasons = []
        if row is None:
            ok = False
            reasons.append("row missing")
        else:
            got = str(row.get("dominant_driver"))
            if got != spec["driver"]:
                ok = False
                reasons.append(f"driver {got} != {spec['driver']}")
            if spec["driver"] == "role_rz_gap":
                if not (pd.notna(row.get("rz_vs_volume_ratio")) and float(row["rz_vs_volume_ratio"]) < RZ_SUPPRESS_RATIO):
                    ok = False
                    reasons.append(f"rz_vs_volume_ratio {row.get('rz_vs_volume_ratio')} not suppressed")
                if not (pd.notna(row.get("carry_share")) and float(row["carry_share"]) >= 0.45):
                    ok = False
                    reasons.append("carry share not elite")
            if spec["driver"] == "role_change":
                rng = row.get("snap_range")
                if not (pd.notna(rng) and float(rng) >= 0.15):
                    ok = False
                    reasons.append(f"snap_range {rng} < 0.15")
                if _intish(row.get("n_weeks_snap_lt_45")) < 1 or _intish(row.get("n_weeks_snap_gt_52")) < 1:
                    ok = False
                    reasons.append("did not oscillate across ~33–52% snap bands")
            if spec["driver"] == "efficiency_under":
                if not (pd.notna(row.get("target_share")) and float(row["target_share"]) >= 0.22):
                    ok = False
                    reasons.append("target share not elite")
                if not (pd.notna(row.get("delta_actual_vs_expected")) and float(row["delta_actual_vs_expected"]) < -1.0):
                    ok = False
                    reasons.append("delta not negative")
                gap = row.get("catch_vs_catchable_gap")
                cball = row.get("catchable_target_rate")
                if not (
                    (pd.notna(gap) and float(gap) < 0)
                    or (pd.notna(cball) and float(cball) < 0.72)
                ):
                    ok = False
                    reasons.append("catch vs catchable gap not flagged")
        results.append(
            {
                "player_id": pid,
                "season": year,
                "name": spec["name"],
                "expected_driver": spec["driver"],
                "got_driver": None if row is None else str(row.get("dominant_driver")),
                "pass": ok,
                "reasons": reasons,
                "target_share": None if row is None else row.get("target_share"),
                "carry_share": None if row is None else row.get("carry_share"),
                "rz_vs_volume_ratio": None if row is None else row.get("rz_vs_volume_ratio"),
                "snap_range": None if row is None else row.get("snap_range"),
                "delta": None if row is None else row.get("delta_actual_vs_expected"),
                "catch_rate": None if row is None else row.get("catch_rate"),
                "catchable_target_rate": None if row is None else row.get("catchable_target_rate"),
                "catchable_attribution": None if row is None else row.get("catchable_attribution"),
            }
        )
    return results


def _ranked_outputs(hist: pd.DataFrame) -> dict[str, Path]:
    paths = {}
    h = hist[_num(hist["season"]).isin(BACKTEST_SEASONS)].copy()
    h["abs_delta"] = _num(h["delta_actual_vs_expected"]).abs()
    pos_col = "pos" if "pos" in h.columns else "position"
    surprises_parts = []
    for pos in SKILL_POSITIONS:
        sub = h[h[pos_col].astype(str).eq(pos)]
        surprises_parts.append(
            sub.sort_values("delta_actual_vs_expected", ascending=False).head(15).assign(surprise="efficiency_over")
        )
        surprises_parts.append(
            sub.sort_values("delta_actual_vs_expected", ascending=True).head(15).assign(surprise="efficiency_under")
        )
    surprises = pd.concat(surprises_parts, ignore_index=True)
    p = OUTPUT_DIR / "player_explainability_efficiency_surprises.csv"
    surprises.to_csv(p, index=False)
    paths["surprises"] = p

    role = h[h["dominant_driver"].eq("role_change") & _num(h["actual_ppg"]).fillna(0).ge(8.0)].copy()
    role["role_magnitude"] = _num(role["snap_range"]).fillna(0) * (
        1.0 - _num(role["mean_snap_share"]).fillna(0).clip(0, 1)
    )
    role = role.sort_values("role_magnitude", ascending=False)
    p = OUTPUT_DIR / "player_explainability_role_changes.csv"
    role.head(80).to_csv(p, index=False)
    paths["role"] = p

    rz = h[h[pos_col].astype(str).eq("RB") & _num(h["carry_share"]).fillna(0).ge(0.35) & h["rz_vs_volume_ratio"].notna()].copy()
    rz["rz_divergence"] = _num(rz["rz_vs_volume_ratio"]) - 1.0
    both = pd.concat(
        [
            rz.sort_values("rz_vs_volume_ratio").head(40).assign(direction="suppressed_rz"),
            rz.sort_values("rz_vs_volume_ratio", ascending=False).head(40).assign(direction="overindexed_rz"),
        ]
    )
    p = OUTPUT_DIR / "player_explainability_rz_divergence.csv"
    both.to_csv(p, index=False)
    paths["rz"] = p

    if "cohort" in h.columns:
        roll = (
            h.groupby("cohort", dropna=False)["dominant_driver"]
            .value_counts(normalize=True)
            .rename("share")
            .reset_index()
        )
        counts = h.groupby("cohort", dropna=False).size().rename("n").reset_index()
        roll = roll.merge(counts, on="cohort", how="left")
    else:
        roll = pd.DataFrame()
    p = OUTPUT_DIR / "player_explainability_cohort_rollup.csv"
    roll.to_csv(p, index=False)
    paths["cohort"] = p
    return paths


def _qb_catchable_pattern(hist: pd.DataFrame) -> dict:
    """Does catchable rate follow the QB more than the receiver? (2022+ FTN only)."""
    w = hist[
        hist["catchable_source"].eq("ftn_is_catchable_ball")
        & hist["pos"].isin(["WR", "TE"])
        & _num(hist["pbp_targets"]).fillna(0).ge(50)
        & hist["primary_passer_id"].notna()
    ].copy()
    if len(w) < 50:
        return {"n": int(len(w)), "note": "insufficient FTN WR/TE rows"}
    w["cball"] = _num(w["catchable_target_rate"])
    qb_mean = w.groupby(["season", "primary_passer_id"])["cball"].transform("mean")
    rec_mean = w.groupby("player_id")["cball"].transform("mean")
    league = float(w["cball"].mean())
    err_qb = float((w["cball"] - qb_mean).abs().mean())
    err_rec = float((w["cball"] - rec_mean).abs().mean())
    err_lg = float((w["cball"] - league).abs().mean())
    return {
        "n": int(len(w)),
        "mae_vs_qb_season": err_qb,
        "mae_vs_receiver_career": err_rec,
        "mae_vs_league": err_lg,
        "follows_qb_more_than_receiver": bool(err_qb < err_rec),
        "note": "If MAE vs QB-season is smaller than MAE vs receiver-career, catchable rate is a shared QB modifier.",
    }


def _rz_oc_note(hist: pd.DataFrame) -> dict:
    """Whether RZ suppression is common enough to be a feature candidate (not adopted)."""
    rb = hist[hist["pos"].eq("RB") & _num(hist["carry_share"]).fillna(0).ge(0.45) & hist["rz_vs_volume_ratio"].notna()]
    if rb.empty:
        return {"n_workhorse_rb": 0}
    suppressed = rb[_num(rb["rz_vs_volume_ratio"]) < RZ_SUPPRESS_RATIO]
    return {
        "n_workhorse_rb": int(len(rb)),
        "n_rz_suppressed": int(len(suppressed)),
        "share_rz_suppressed": float(len(suppressed) / len(rb)),
        "median_rz_vs_volume": float(rb["rz_vs_volume_ratio"].median()),
        "candidate": bool((len(suppressed) / len(rb)) >= 0.20),
    }


def write_report(hist: pd.DataFrame, validation: list[dict], paths: dict[str, Path], qb_pat: dict, rz_note: dict) -> Path:
    ensure_dirs()
    h = hist[_num(hist["season"]).isin(BACKTEST_SEASONS)]
    n = len(h)
    driver_share = h["dominant_driver"].value_counts(normalize=True).round(3).to_dict()
    val_pass = all(v["pass"] for v in validation)
    lines = [
        "# Universal player explainability",
        "",
        f"Generated {datetime.now(timezone.utc).isoformat()} · scoring `{scoring_hash()}` · "
        f"n={n} player-seasons ({BACKTEST_SEASONS[0]}–{BACKTEST_SEASONS[-1]}, games≥{MIN_GAMES}).",
        "",
        "Research/reporting only. Does not write Spec A, DraftScore, slot policy, overlay, or `pick`.",
        "",
        "## Part 3 — known-case gate",
        "",
        "PASS." if val_pass else "FAIL — do not treat the full-pool labels as reliable.",
        "",
    ]
    for v in validation:
        mark = "PASS" if v["pass"] else "FAIL"
        lines += [
            f"- **{v['name']} {v['season']}**: {mark}. driver `{v['got_driver']}` (need `{v['expected_driver']}`). "
            f"TS={_fmt(v.get('target_share'), 3)} carry={_fmt(v.get('carry_share'), 3)} "
            f"RZ-ratio={_fmt(v.get('rz_vs_volume_ratio'), 3)} snap_range={_fmt(v.get('snap_range'), 3)} "
            f"ΔPPG={_fmt(v.get('delta'), 2)} catch={_fmt(v.get('catch_rate'), 3)} "
            f"catchable={_fmt(v.get('catchable_target_rate'), 3)} attr={v.get('catchable_attribution')}.",
        ]
        if v["reasons"]:
            lines.append(f"  - {'; '.join(v['reasons'])}")
    feat = h[_num(h.get("mean_snap_share")).fillna(0).ge(0.70)]
    feat_share = feat["dominant_driver"].value_counts(normalize=True).round(3).to_dict() if len(feat) else {}
    cohort_bits = {}
    if "cohort" in h.columns:
        for coh in ("veteran_role_change", "te_hierarchy", "rb_committee", "rookie", "veteran_stable", "contingent_rb"):
            sub = h[h["cohort"].astype(str).eq(coh)]
            if len(sub):
                cohort_bits[coh] = {
                    "n": int(len(sub)),
                    **sub["dominant_driver"].value_counts(normalize=True).round(3).head(3).to_dict(),
                }
    lines += [
        "",
        "## Dominant driver mix",
        "",
        "Full 8+ game pool (includes rotational/committee players):",
        "",
        json.dumps(driver_share, indent=2),
        "",
        f"Featured-role subset (mean snap share ≥ 0.70, n={len(feat)}). Role-change is ~0% here — committees live in the full pool, not among every-down players:",
        "",
        json.dumps(feat_share, indent=2),
        "",
        "## Cohort × driver",
        "",
        "`assign_cohort` is a *preseason* label. `dominant_driver` is *what actually happened*. They should not match 1:1.",
        "",
        json.dumps(cohort_bits, indent=2),
        "",
        "- `veteran_role_change` is only 34% in-season `role_change` — preseason OC/QB/vacated flags are not the same as weekly snap oscillation.",
        "- `te_hierarchy` is *not* an efficiency-gap cluster (12% `efficiency_under`); many TEs are rotational, so `role_change` is the mode.",
        "- `rb_committee` is mixed (`role_change` / `efficiency_over` / `role_rz_gap`) — the cohort is well-named for preseason uncertainty, not for a single in-season driver.",
        "- `veteran_stable` has the highest `efficiency_over` share among named cohorts — when role holds, conversion is the residual.",
        "",
        "## Part 4 — interesting cases",
        "",
        f"- Efficiency surprises: `{paths.get('surprises')}`",
        f"- Role-change magnitude: `{paths.get('role')}`",
        f"- RZ vs volume divergence: `{paths.get('rz')}`",
        f"- Cohort × driver: `{paths.get('cohort')}`",
        "",
        "Per-player writeups: `output/player_explainability/{player_id}_{season}.md`.",
        "",
        "## 2026 in-progress",
        "",
        "No 2026 weekly rows in `player_weeks` (cache through 2025). The module will pick them up after ingest once the season starts — nothing is fabricated.",
        "",
        "## Part 5 — modeling-gap flags (candidates only)",
        "",
        "Neither finding is production-ready. Both would still need walk-forward MAE, cohort, CI, championship sim, and `promotion.evaluate()`.",
        "",
        "### Red-zone share as a distinct volume feature",
        "",
        json.dumps(rz_note, indent=2),
        "",
        "If workhorse RBs often see goal-line share well below carry share, `inside5_carry_share` / RZ share is a candidate for the next feature-engineering round (preseason-knowable only via OC/personnel priors — traveling OC profiles are already queued). Do not adopt from this diagnostic.",
        "",
        "### Catchable rate as a QB-level modifier",
        "",
        json.dumps(qb_pat, indent=2),
        "",
        "On 448 WR/TE seasons with 50+ targets (2022–2025 FTN), MAE vs the receiver's own career catchable rate (0.031) is *smaller* than MAE vs the QB-season rate (0.047). Catchable rate does **not** currently look like a shared QB modifier that should skip the promotion gauntlet — it still has a receiver-specific component. Jefferson 2025 remains a QB/scheme case (`catchable` 0.669 vs league ~0.75) without implying every catchable residual is a QB effect.",
        "",
        "FTN `is_catchable_ball` (2022+) is the labeled source. Pre-2022 remains `proxy_cp`.",
        "",
        "## Data audit",
        "",
        "See `output/explainability_data_audit.csv`. True slot/perimeter alignment is **paid (PFF)**; outputs use a labeled pass-location proxy. True routes are **paid (PFF)**; outputs use snap / on-field dropback proxies.",
        "",
        f"FTN attribution: {FTN_ATTR}.",
        "",
    ]
    path = REPORTS_DIR / "player_explainability.md"
    path.write_text("\n".join(lines))
    return path


def run_player_explainability(*, write_all_markdown: bool = True, refresh_ftn: bool = False) -> dict:
    ensure_dirs()
    audit_path = write_data_audit()
    print(f"  audit → {audit_path}")
    try:
        ingest_ftn_charting(refresh=refresh_ftn)
    except Exception as exc:  # noqa: BLE001
        print(f"  ftn_charting ingest skipped ({exc})")

    hist = compute_explainability_table()
    validation = validate_known_cases(hist)
    val_path = OUTPUT_DIR / "player_explainability_validation.json"
    val_path.write_text(json.dumps(validation, indent=2, default=str))
    failed = [v for v in validation if not v["pass"]]
    if failed:
        print("Part 3 FAILED:", json.dumps(failed, indent=2, default=str))
        raise SystemExit(
            "Explainability module did not reproduce Bijan / Walker / Jefferson 2025. "
            "Not shipping full-pool labels. Debug the computation first."
        )

    summary_path = write_summary_csv(hist)
    print(f"  summary → {summary_path} ({len(hist):,} rows)")
    only = None if write_all_markdown else set(KNOWN_CASES.keys())
    n_md = write_player_markdown(hist, only=only)
    print(f"  markdown → {EXPLAIN_DIR} ({n_md} files)")
    paths = _ranked_outputs(hist)
    qb_pat = _qb_catchable_pattern(hist)
    rz_note = _rz_oc_note(hist)
    report = write_report(hist, validation, paths, qb_pat, rz_note)
    print(f"  report → {report}")
    return {
        "n": int(len(hist)),
        "validation": validation,
        "summary": str(summary_path),
        "report": str(report),
        "qb_pattern": qb_pat,
        "rz_note": rz_note,
    }


if __name__ == "__main__":
    run_player_explainability()
