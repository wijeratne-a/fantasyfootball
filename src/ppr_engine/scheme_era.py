"""League scheme / era controls so 2011 and 2025 are not treated as the same NFL.

Single-high (Cover 1 / Cover 3) vs two-high (Cover 2 / 4 / 6) is measured from
NGS participation when it exists (2016+). Earlier years get a calendar prior.
Volume features are z-scored within season × position so 16-game and 17-game
years, and boom vs dead passing environments, are comparable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ppr_engine.config import ERA_SINGLE_HIGH, ERA_TWO_HIGH

SINGLE_HIGH_COVERS = {"COVER_1", "COVER_3", "COVER 1", "COVER 3"}
TWO_HIGH_COVERS = {"COVER_2", "COVER_4", "COVER_6", "2_MAN", "COVER 2", "COVER 4", "COVER 6", "QUARTERS"}

VOLUME_Z_COLS = (
    "rush_yards",
    "sum_carries",
    "sum_receptions",
    "sum_targets",
    "xfp_per_game",
    "ppg",
)


def era_single_high_prior(season: int) -> float:
    """Approximate league single-high share when charted coverage is missing."""
    lo_s, hi_s = ERA_SINGLE_HIGH
    lo_t, hi_t = ERA_TWO_HIGH
    if lo_s <= season <= hi_s:
        return 0.60
    if lo_t <= season <= hi_t:
        return 0.38
    if season < lo_s:
        return 0.50
    return 0.48


def era_flags(season: int) -> dict[str, float]:
    lo_s, hi_s = ERA_SINGLE_HIGH
    lo_t, hi_t = ERA_TWO_HIGH
    return {
        "era_single_high": float(lo_s <= season <= hi_s),
        "era_two_high": float(lo_t <= season <= hi_t),
        "era_17_game": float(season >= 2021),
    }


def coverage_from_participation(part: pd.DataFrame, season: int) -> dict:
    """Season-level single-high / two-high rates from NGS participation."""
    if part is None or part.empty:
        return {}
    col = None
    for c in ("defense_coverage_type", "coverage_type", "defense_coverage"):
        if c in part.columns:
            col = c
            break
    if col is None:
        return {}
    cov = part[col].astype(str).str.upper().str.replace("-", "_", regex=False)
    labeled = cov.isin(SINGLE_HIGH_COVERS | TWO_HIGH_COVERS)
    n = int(labeled.sum())
    if n < 200:
        return {"season": season, "coverage_plays": n}
    single = float(cov.isin(SINGLE_HIGH_COVERS).sum() / n)
    two = float(cov.isin(TWO_HIGH_COVERS).sum() / n)
    return {
        "season": season,
        "coverage_plays": n,
        "league_single_high_rate": single,
        "league_two_high_rate": two,
    }


def league_pass_environment(pbp: pd.DataFrame) -> pd.DataFrame:
    """Season-level pass rate and air yards — available for the full 15-year window."""
    if pbp is None or pbp.empty:
        return pd.DataFrame(columns=["season", "league_pass_rate", "league_air_yards_per_att"])
    df = pbp.copy()
    df["season"] = pd.to_numeric(df.get("season"), errors="coerce")
    is_pass = pd.to_numeric(df.get("pass"), errors="coerce").fillna(0).ne(0)
    if "play_type" in df.columns:
        is_pass = is_pass | df["play_type"].astype(str).eq("pass")
    is_rush = pd.to_numeric(df.get("rush"), errors="coerce").fillna(0).ne(0)
    if "play_type" in df.columns:
        is_rush = is_rush | df["play_type"].astype(str).eq("run")
    air = pd.to_numeric(df.get("air_yards"), errors="coerce")
    g = df.assign(_pass=is_pass, _rush=is_rush, _air=air).groupby("season", dropna=False)
    out = g.agg(
        pass_plays=("_pass", "sum"),
        rush_plays=("_rush", "sum"),
        air_sum=("_air", "sum"),
        air_n=("_air", "count"),
    ).reset_index()
    plays = out["pass_plays"] + out["rush_plays"]
    out["league_pass_rate"] = out["pass_plays"] / plays.replace(0, np.nan)
    out["league_air_yards_per_att"] = out["air_sum"] / out["air_n"].replace(0, np.nan)
    return out[["season", "league_pass_rate", "league_air_yards_per_att"]]


def attach_league_scheme(seasons: pd.DataFrame, pbp: pd.DataFrame, coverage: pd.DataFrame | None) -> pd.DataFrame:
    """Join league scheme rates and calendar era flags onto player-seasons."""
    out = seasons.copy()
    out["season"] = pd.to_numeric(out["season"], errors="coerce")
    env = league_pass_environment(pbp)
    out = out.merge(env, on="season", how="left")
    cov = coverage if coverage is not None and not coverage.empty else pd.DataFrame()
    if not cov.empty:
        keep = [c for c in ["season", "league_single_high_rate", "league_two_high_rate", "coverage_plays"] if c in cov.columns]
        out = out.merge(cov[keep], on="season", how="left")
    if "league_single_high_rate" not in out.columns:
        out["league_single_high_rate"] = np.nan
    if "league_two_high_rate" not in out.columns:
        out["league_two_high_rate"] = np.nan
    prior = out["season"].map(lambda s: era_single_high_prior(int(s)) if pd.notna(s) else np.nan)
    out["league_single_high_rate"] = pd.to_numeric(out["league_single_high_rate"], errors="coerce").fillna(prior)
    out["league_two_high_rate"] = pd.to_numeric(out["league_two_high_rate"], errors="coerce").fillna(1.0 - out["league_single_high_rate"])
    flags = out["season"].map(lambda s: era_flags(int(s)) if pd.notna(s) else era_flags(0))
    out["era_single_high"] = flags.map(lambda d: d["era_single_high"])
    out["era_two_high"] = flags.map(lambda d: d["era_two_high"])
    out["era_17_game"] = flags.map(lambda d: d["era_17_game"])
    return out


def season_pos_z(df: pd.DataFrame, cols: tuple[str, ...] = VOLUME_Z_COLS) -> pd.DataFrame:
    """Z-score volume within season × position (era / schedule-length adjustment)."""
    out = df.copy()
    for col in cols:
        if col not in out.columns:
            continue
        x = pd.to_numeric(out[col], errors="coerce")
        mu = x.groupby([out["season"], out["pos"]]).transform("mean")
        sd = x.groupby([out["season"], out["pos"]]).transform("std").replace(0, np.nan)
        out[f"{col}_z"] = (x - mu) / sd
    return out


def era_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Scheme × role: deep WRs vs single-high; receiving RBs vs two-high."""
    out = df.copy()
    sh = pd.to_numeric(out.get("prev_league_single_high_rate"), errors="coerce")
    two = pd.to_numeric(out.get("era_two_high"), errors="coerce")
    if sh.isna().all() and "league_single_high_rate" in out.columns:
        sh = pd.to_numeric(out["league_single_high_rate"], errors="coerce")
    ays = pd.to_numeric(out.get("prev_air_yards_share"), errors="coerce")
    rec_z = pd.to_numeric(out.get("prev_sum_receptions_z"), errors="coerce")
    out["air_x_single_high"] = ays * sh
    out["rec_z_x_two_high"] = rec_z * two
    rush_z = pd.to_numeric(out.get("prev_rush_yards_z"), errors="coerce")
    out["rush_z_x_two_high"] = rush_z * two
    return out
