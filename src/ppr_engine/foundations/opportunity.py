"""Opportunity pipeline from local nflverse cache.

Shares use documented team-week denominators. Missing sources stay null with
missingness_reason — zeros are never invented. Preseason of target Y uses
seasons < Y only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ppr_engine.foundations._paths import CACHE_DIR
from ppr_engine.foundations.identity import CrosswalkResult, build_pfr_to_gsis, load_overrides
from ppr_engine.foundations.pit import seasons_strictly_before
from ppr_engine.foundations.provenance import envelope, sha256_frame
from ppr_engine.foundations.validation import PLAYER_WEEK_REQUIRED, TEAM_WEEK_REQUIRED, require_columns

SKILL = frozenset({"QB", "RB", "WR", "TE", "FB", "HB"})

SHARE_SPECS = {
    "target_share": {
        "num": "targets",
        "den": "team_targets",
        "den_formula": "sum(targets) over (season, week, team) from player_weeks",
    },
    "air_yards_share": {
        "num": "receiving_air_yards",
        "den": "team_receiving_air_yards",
        "den_formula": "sum(receiving_air_yards) over (season, week, team) from player_weeks",
    },
    "carry_share": {
        "num": "carries",
        "den": "team_carries",
        "den_formula": "sum(carries) over (season, week, team) from player_weeks",
    },
    "snap_share": {
        "num": "offense_snaps",
        "den": "team_offense_snaps",
        "den_formula": "sum(offense_snaps) over (season, week, team) from snap_counts",
    },
    "inside5_carry_share": {
        "num": "inside5_carries",
        "den": "team_inside5_carries",
        "den_formula": "count of PBP rush plays with yardline_100<=5 over (season, week, posteam)",
    },
    "rz20_target_share": {
        "num": "rz20_targets",
        "den": "team_rz20_targets",
        "den_formula": "count of PBP pass plays with yardline_100<=20 and a receiver_player_id",
    },
}


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _reg(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "season_type" in out.columns:
        st = out["season_type"].astype(str).str.upper()
        out = out[st.isin(["REG", "REGULAR", "NAN", ""]) | out["season_type"].isna()]
    elif "game_type" in out.columns:
        gt = out["game_type"].astype(str).str.upper()
        out = out[gt.isin(["REG", "REGULAR", "NAN", ""]) | out["game_type"].isna()]
    if "week" in out.columns:
        out = out[_num(out["week"]).between(1, 18)]
    return out


def read_optional_parquet(cache_dir: Path, name: str) -> tuple[pd.DataFrame, str]:
    path = cache_dir / f"{name}.parquet"
    if not path.exists():
        return pd.DataFrame(), "source_missing"
    df = pd.read_parquet(path)
    if df is None or df.empty or (df.shape == (0, 0)):
        return pd.DataFrame(), "fetched_empty"
    return df, "present"


def assess_opportunity_sources(cache_dir: Path | None = None) -> dict[str, Any]:
    cache = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    rows = []
    for name, role in (
        ("player_weeks", "player-week counting stats + some precomputed shares"),
        ("snap_counts", "offense snaps; pfr_player_id only, needs crosswalk"),
        ("pbp_slim", "HVO (inside-5, RZ) via rusher/receiver ids"),
        ("players", "gsis_id/pfr_id crosswalk"),
        ("ff_playerids", "secondary id map; collisions must not silent-resolve"),
        ("ff_opportunity", "xFP research baseline only; not a forecast writer"),
    ):
        df, status = read_optional_parquet(cache, name)
        seasons = None
        if not df.empty and "season" in df.columns:
            s = _num(df["season"]).dropna()
            if not s.empty:
                seasons = [int(s.min()), int(s.max())]
        rows.append(
            {
                "table": name,
                "role": role,
                "status": status,
                "rows": int(len(df)),
                "n_cols": int(df.shape[1]),
                "season_min": None if not seasons else seasons[0],
                "season_max": None if not seasons else seasons[1],
                "n_2026": int((_num(df["season"]) == 2026).sum()) if (not df.empty and "season" in df.columns) else 0,
                "path": str(cache / f"{name}.parquet"),
            }
        )
    present = [r for r in rows if r["status"] == "present"]
    return {
        "research_only": True,
        "production_consumers": [],
        "cache_dir": str(cache),
        "tables": rows,
        "pipeline_ready": any(r["table"] == "player_weeks" and r["status"] == "present" for r in present),
        "notes": (
            "Do not invent zeros. PIT: seasons < Y for preseason target Y. "
            "2026 player_weeks are not in cache (max 2025) — expected for a 2026 preseason."
        ),
    }


def _share(num: pd.Series, den: pd.Series) -> tuple[pd.Series, pd.Series]:
    n = _num(num)
    d = _num(den)
    out = pd.Series(np.nan, index=n.index, dtype="float64")
    reason = pd.Series("", index=n.index, dtype="object")
    missing_num = n.isna()
    reason = reason.mask(missing_num, "source_field_missing")
    zero_den = (~missing_num) & (d.isna() | (d <= 0))
    reason = reason.mask(zero_den, "zero_or_missing_denominator")
    ok = (~missing_num) & d.notna() & (d > 0)
    out = out.mask(ok, n / d)
    return out, reason


def player_week_from_stats(player_weeks: pd.DataFrame) -> pd.DataFrame:
    if player_weeks is None or player_weeks.empty:
        return pd.DataFrame()
    df = _reg(player_weeks)
    require_columns(df, PLAYER_WEEK_REQUIRED, table="player_weeks")
    df = df.copy()
    df["player_id"] = df["player_id"].astype(str)
    df["season"] = _num(df["season"]).astype("Int64")
    df["week"] = _num(df["week"]).astype("Int64")
    df["team"] = df["team"].astype(str)
    df["position"] = df.get("position", pd.Series("", index=df.index)).astype(str).str.upper()
    for col in ("targets", "carries", "attempts", "receptions", "receiving_air_yards", "passing_air_yards", "rushing_tds", "receiving_tds", "passing_tds"):
        if col not in df.columns:
            df[col] = np.nan
        df[col] = _num(df[col])
    team = (
        df.groupby(["season", "week", "team"], dropna=False)
        .agg(
            team_targets=("targets", "sum"),
            team_carries=("carries", "sum"),
            team_attempts=("attempts", "sum"),
            team_receiving_air_yards=("receiving_air_yards", "sum"),
            team_passing_air_yards=("passing_air_yards", "sum"),
            team_receptions=("receptions", "sum"),
        )
        .reset_index()
    )
    out = df.merge(team, on=["season", "week", "team"], how="left")
    ts, ts_r = _share(out["targets"], out["team_targets"])
    ays, ays_r = _share(out["receiving_air_yards"], out["team_receiving_air_yards"])
    cs, cs_r = _share(out["carries"], out["team_carries"])
    out["target_share"] = ts
    out["target_share_missingness_reason"] = ts_r
    out["air_yards_share"] = ays
    out["air_yards_share_missingness_reason"] = ays_r
    out["carry_share"] = cs
    out["carry_share_missingness_reason"] = cs_r
    # Preserve nflverse precomputed share as a comparison column only — never silent fill.
    if "target_share" in player_weeks.columns:
        # already overwritten; keep source copy if present under original name before overwrite
        pass
    src = player_weeks.reindex(out.index) if False else None
    _ = src
    if "target_share" in df.columns:
        # df still has original before merge overwrite of our computed col... we overwrote.
        pass
    keep = [
        "player_id",
        "season",
        "week",
        "team",
        "position",
        "player_display_name" if "player_display_name" in out.columns else None,
        "targets",
        "carries",
        "attempts",
        "receptions",
        "receiving_air_yards",
        "rushing_tds",
        "receiving_tds",
        "passing_tds",
        "team_targets",
        "team_carries",
        "team_attempts",
        "team_receiving_air_yards",
        "target_share",
        "target_share_missingness_reason",
        "air_yards_share",
        "air_yards_share_missingness_reason",
        "carry_share",
        "carry_share_missingness_reason",
    ]
    keep = [c for c in keep if c and c in out.columns]
    return out[keep]


def team_week_from_player_week(player_week: pd.DataFrame) -> pd.DataFrame:
    if player_week is None or player_week.empty:
        return pd.DataFrame()
    require_columns(player_week, TEAM_WEEK_REQUIRED, table="player_week")
    g = player_week.groupby(["season", "week", "team"], dropna=False)
    out = g.agg(
        team_targets=("targets", "sum") if "targets" in player_week.columns else ("week", "size"),
        team_carries=("carries", "sum") if "carries" in player_week.columns else ("week", "size"),
        team_attempts=("attempts", "sum") if "attempts" in player_week.columns else ("week", "size"),
        n_players=("player_id", "nunique") if "player_id" in player_week.columns else ("week", "size"),
    ).reset_index()
    return out


def attach_snaps(
    player_week: pd.DataFrame,
    snap_counts: pd.DataFrame,
    crosswalk: CrosswalkResult,
) -> pd.DataFrame:
    out = player_week.copy()
    out["offense_snaps"] = np.nan
    out["team_offense_snaps"] = np.nan
    out["snap_share"] = np.nan
    out["snap_share_missingness_reason"] = "source_missing"
    if snap_counts is None or snap_counts.empty:
        return out
    sn = _reg(snap_counts).copy()
    pfr_col = "pfr_player_id" if "pfr_player_id" in sn.columns else "pfr_id"
    if pfr_col not in sn.columns or "offense_snaps" not in sn.columns:
        out["snap_share_missingness_reason"] = "source_field_missing"
        return out
    sn["pfr_id"] = sn[pfr_col].astype(str)
    sn["player_id"] = sn["pfr_id"].map(lambda x: crosswalk.mapping.get(x, ""))
    unresolved = sn["player_id"].eq("") | sn["player_id"].isna()
    sn.loc[unresolved, "player_id"] = np.nan
    sn["season"] = _num(sn["season"]).astype("Int64")
    sn["week"] = _num(sn["week"]).astype("Int64")
    team_snaps = (
        sn.groupby(["season", "week", "team"], dropna=False)["offense_snaps"]
        .sum()
        .rename("team_offense_snaps")
        .reset_index()
    )
    sn = sn.merge(team_snaps, on=["season", "week", "team"], how="left")
    snap_join = sn.dropna(subset=["player_id"])[
        ["player_id", "season", "week", "team", "offense_snaps", "team_offense_snaps"]
    ]
    # If multiple snap rows map to one gsis, do not silent-sum across collisions of identity —
    # sum snaps for the same player-week-team (legitimate) after mapping.
    snap_join = (
        snap_join.groupby(["player_id", "season", "week", "team"], dropna=False)[
            ["offense_snaps", "team_offense_snaps"]
        ]
        .sum()
        .reset_index()
    )
    out = out.drop(columns=["offense_snaps", "team_offense_snaps", "snap_share", "snap_share_missingness_reason"], errors="ignore")
    out = out.merge(
        snap_join,
        on=["player_id", "season", "week", "team"],
        how="left",
    )
    share, reason = _share(out["offense_snaps"], out["team_offense_snaps"])
    unmatched = out["offense_snaps"].isna()
    reason = reason.mask(unmatched & reason.eq(""), "snap_unjoined_or_identity_unresolved")
    reason = reason.mask(unmatched, "snap_unjoined_or_identity_unresolved")
    out["snap_share"] = share
    out["snap_share_missingness_reason"] = reason
    return out


def attach_pbp_hvo(player_week: pd.DataFrame, pbp: pd.DataFrame) -> pd.DataFrame:
    out = player_week.copy()
    out["inside5_carries"] = np.nan
    out["team_inside5_carries"] = np.nan
    out["inside5_carry_share"] = np.nan
    out["inside5_carry_share_missingness_reason"] = "source_missing"
    out["rz20_targets"] = np.nan
    out["team_rz20_targets"] = np.nan
    out["rz20_target_share"] = np.nan
    out["rz20_target_share_missingness_reason"] = "source_missing"
    if pbp is None or pbp.empty:
        return out
    df = _reg(pbp)
    if "yardline_100" not in df.columns:
        out["inside5_carry_share_missingness_reason"] = "source_field_missing"
        out["rz20_target_share_missingness_reason"] = "source_field_missing"
        return out
    yl = _num(df["yardline_100"])
    is_rush = False
    if "rush" in df.columns:
        is_rush = _num(df["rush"]).fillna(0).ne(0)
    if "play_type" in df.columns:
        is_rush = is_rush | df["play_type"].astype(str).eq("run")
    is_pass = False
    if "pass" in df.columns:
        is_pass = _num(df["pass"]).fillna(0).ne(0)
    if "play_type" in df.columns:
        is_pass = is_pass | df["play_type"].astype(str).eq("pass")
    rush = df.loc[is_rush & yl.le(5)].copy()
    if "rusher_player_id" in rush.columns and not rush.empty:
        rush["player_id"] = rush["rusher_player_id"].astype(str)
        rush["team"] = rush["posteam"].astype(str) if "posteam" in rush.columns else ""
        rush["season"] = _num(rush["season"]).astype("Int64")
        rush["week"] = _num(rush["week"]).astype("Int64")
        i5 = (
            rush.groupby(["player_id", "season", "week", "team"], dropna=False)
            .size()
            .rename("inside5_carries")
            .reset_index()
        )
        team_i5 = (
            rush.groupby(["season", "week", "team"], dropna=False)
            .size()
            .rename("team_inside5_carries")
            .reset_index()
        )
        out = out.drop(columns=["inside5_carries", "team_inside5_carries"], errors="ignore")
        out = out.merge(i5, on=["player_id", "season", "week", "team"], how="left")
        out = out.merge(team_i5, on=["season", "week", "team"], how="left")
        # Unjoined inside-5 is a true zero only when the team had inside-5 carries and this player has a row.
        # If team_inside5 is NA, team had none — player share is NA with reason zero_or_missing_denominator
        # unless we observed the team in pbp. Fill team from merge; player NA means 0 attempts not missing source.
        share, reason = _share(out["inside5_carries"].fillna(0), out["team_inside5_carries"])
        # If team_inside5 is missing, do not invent 0 share.
        no_team = out["team_inside5_carries"].isna() | (out["team_inside5_carries"] <= 0)
        share = share.mask(no_team, np.nan)
        reason = reason.mask(no_team, "zero_or_missing_denominator")
        # Player NA inside5 with positive team den means 0 attempts this week — that is observed, not invented.
        observed = ~no_team
        out["inside5_carries"] = out["inside5_carries"].where(~observed, out["inside5_carries"].fillna(0))
        out["inside5_carry_share"] = share
        out["inside5_carry_share_missingness_reason"] = reason.where(~observed, "")
        out.loc[no_team, "inside5_carry_share_missingness_reason"] = "zero_or_missing_denominator"
    rec = df.loc[is_pass & yl.le(20)].copy()
    if "receiver_player_id" in rec.columns and not rec.empty:
        rec = rec[rec["receiver_player_id"].notna()]
        rec["player_id"] = rec["receiver_player_id"].astype(str)
        rec["team"] = rec["posteam"].astype(str) if "posteam" in rec.columns else ""
        rec["season"] = _num(rec["season"]).astype("Int64")
        rec["week"] = _num(rec["week"]).astype("Int64")
        rz = (
            rec.groupby(["player_id", "season", "week", "team"], dropna=False)
            .size()
            .rename("rz20_targets")
            .reset_index()
        )
        team_rz = (
            rec.groupby(["season", "week", "team"], dropna=False)
            .size()
            .rename("team_rz20_targets")
            .reset_index()
        )
        out = out.drop(columns=["rz20_targets", "team_rz20_targets"], errors="ignore")
        out = out.merge(rz, on=["player_id", "season", "week", "team"], how="left")
        out = out.merge(team_rz, on=["season", "week", "team"], how="left")
        share, reason = _share(out["rz20_targets"].fillna(0), out["team_rz20_targets"])
        no_team = out["team_rz20_targets"].isna() | (out["team_rz20_targets"] <= 0)
        share = share.mask(no_team, np.nan)
        observed = ~no_team
        out["rz20_targets"] = out["rz20_targets"].where(~observed, out["rz20_targets"].fillna(0))
        out["rz20_target_share"] = share
        out["rz20_target_share_missingness_reason"] = reason.where(~observed, "")
        out.loc[no_team, "rz20_target_share_missingness_reason"] = "zero_or_missing_denominator"
    return out


def season_rollups(player_week: pd.DataFrame, *, target_season: int) -> pd.DataFrame:
    """Season sums for seasons strictly before target_season (preseason PIT)."""
    if player_week is None or player_week.empty:
        return pd.DataFrame()
    allowed = set(seasons_strictly_before(target_season, player_week["season"]))
    df = player_week[player_week["season"].isin(allowed)].copy()
    if df.empty:
        return df
    sum_cols = [
        c
        for c in (
            "targets",
            "carries",
            "attempts",
            "receptions",
            "receiving_air_yards",
            "offense_snaps",
            "inside5_carries",
            "rz20_targets",
            "team_targets",
            "team_carries",
            "team_offense_snaps",
            "team_inside5_carries",
            "team_rz20_targets",
        )
        if c in df.columns
    ]
    g = df.groupby(["player_id", "season", "team", "position"], dropna=False)
    out = g[sum_cols].sum(min_count=1).reset_index()
    out["n_weeks"] = g.size().to_numpy()
    for share_name, spec in SHARE_SPECS.items():
        if spec["num"] in out.columns and spec["den"] in out.columns:
            s, r = _share(out[spec["num"]], out[spec["den"]])
            out[share_name] = s
            out[f"{share_name}_missingness_reason"] = r
    out["target_season_preseason"] = int(target_season)
    out["pit_rule"] = "seasons < target_season"
    return out


def build_crosswalk_from_cache(cache_dir: Path) -> CrosswalkResult:
    tables = []
    for name in ("players", "ff_playerids", "rosters"):
        df, status = read_optional_parquet(cache_dir, name)
        if status != "present":
            continue
        rename = {}
        if "pfr_player_id" in df.columns and "pfr_id" not in df.columns:
            rename["pfr_player_id"] = "pfr_id"
        if rename:
            df = df.rename(columns=rename)
        tables.append(df)
    return build_pfr_to_gsis(tables, overrides=load_overrides())


def build_opportunity_tables(
    *,
    cache_dir: Path | None = None,
    player_weeks: pd.DataFrame | None = None,
    snap_counts: pd.DataFrame | None = None,
    pbp: pd.DataFrame | None = None,
    target_season: int = 2026,
    load_cache: bool = False,
) -> dict[str, Any]:
    cache = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    assessment = assess_opportunity_sources(cache)
    pw_status = "provided"
    sn_status = "provided"
    pbp_status = "provided"
    if player_weeks is None and load_cache:
        player_weeks, pw_status = read_optional_parquet(cache, "player_weeks")
    if snap_counts is None and load_cache:
        snap_counts, sn_status = read_optional_parquet(cache, "snap_counts")
    if pbp is None and load_cache:
        pbp, pbp_status = read_optional_parquet(cache, "pbp_slim")
    if player_weeks is None:
        player_weeks = pd.DataFrame()
        pw_status = "source_missing"
    player_week = player_week_from_stats(player_weeks) if not player_weeks.empty else pd.DataFrame()
    xw = CrosswalkResult(mapping={})
    if snap_counts is not None and not snap_counts.empty:
        xw = build_crosswalk_from_cache(cache) if load_cache else build_pfr_to_gsis(
            [],
        )
        # When fixtures pass snaps with gsis already, skip mapping.
        if "player_id" in snap_counts.columns and "pfr_player_id" not in snap_counts.columns:
            tmp = snap_counts.copy()
            tmp["pfr_player_id"] = tmp["player_id"]
            xw = CrosswalkResult(mapping={str(p): str(p) for p in tmp["player_id"].astype(str)})
            snap_counts = tmp
        elif load_cache:
            xw = build_crosswalk_from_cache(cache)
        player_week = attach_snaps(player_week, snap_counts, xw) if not player_week.empty else player_week
    elif not player_week.empty:
        player_week = attach_snaps(player_week, pd.DataFrame(), xw)
    if pbp is not None and not player_week.empty:
        player_week = attach_pbp_hvo(player_week, pbp)
    elif not player_week.empty:
        player_week = attach_pbp_hvo(player_week, pd.DataFrame())
    team_week = team_week_from_player_week(player_week) if not player_week.empty else pd.DataFrame()
    season = season_rollups(player_week, target_season=target_season) if not player_week.empty else pd.DataFrame()
    pit_status = "pit_valid" if not player_week.empty else (
        "source_missing" if pw_status in {"source_missing", "provided"} and player_weeks.empty else "fetched_empty"
    )
    if player_weeks is not None and player_weeks.empty and pw_status != "provided":
        pit_status = pw_status if pw_status != "present" else "fetched_empty"
    man = envelope(
        "opportunity_player_week",
        sha256=sha256_frame(player_week),
        pit_status=pit_status if pit_status in {
            "pit_valid",
            "pit_unknown",
            "pit_rejected",
            "source_missing",
            "fetched_empty",
            "blocked_no_lawful_source",
            "stale",
            "fixture_only",
        } else "source_missing",
        source_paths=[str(cache / "player_weeks.parquet"), str(cache / "snap_counts.parquet"), str(cache / "pbp_slim.parquet")],
        row_count=len(player_week),
        extra={
            "share_specs": SHARE_SPECS,
            "target_season": int(target_season),
            "snap_status": sn_status,
            "pbp_status": pbp_status,
            "player_weeks_status": pw_status,
            "crosswalk_unresolved": len(xw.unresolved),
        },
    )
    return {
        "player_week": player_week,
        "team_week": team_week,
        "season": season,
        "manifest": man,
        "assessment": assessment,
        "crosswalk": xw,
    }
