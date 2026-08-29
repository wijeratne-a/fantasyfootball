"""Team context from local PBP. Coaching events are dated; no generic new-OC numeric bump.

OL is assessment-only (sack/hit rates as proxies), never a player-level numeric adjustment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ppr_engine.foundations._paths import CACHE_DIR
from ppr_engine.foundations.provenance import envelope, sha256_frame


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _flag(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    s = df[col]
    if s.dtype == bool:
        return s.fillna(False)
    return _num(s).fillna(0).ne(0)


def _reg(pbp: pd.DataFrame) -> pd.DataFrame:
    df = pbp.copy()
    if "season_type" in df.columns:
        df = df[df["season_type"].astype(str).str.upper().isin(["REG", "REGULAR"])]
    if "week" in df.columns:
        df = df[_num(df["week"]).between(1, 18)]
    return df


def assess_team_context_sources(cache_dir: Path | None = None) -> dict[str, Any]:
    cache = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    out = {}
    for name in ("pbp_slim", "coaches", "coordinators", "schedules"):
        p = cache / f"{name}.parquet"
        status = "source_missing"
        rows = 0
        seasons = None
        if p.exists():
            df = pd.read_parquet(p)
            if df.empty:
                status = "fetched_empty"
            else:
                status = "present"
                rows = len(df)
                if "season" in df.columns:
                    s = _num(df["season"]).dropna()
                    if not s.empty:
                        seasons = [int(s.min()), int(s.max())]
        out[name] = {"status": status, "rows": rows, "season_span": seasons}
    return {
        "research_only": True,
        "production_consumers": [],
        "tables": out,
        "generic_new_oc_numeric_adjustment": False,
        "ol_adapter": "assessment_only",
    }


def team_week_from_pbp(pbp: pd.DataFrame) -> pd.DataFrame:
    if pbp is None or pbp.empty:
        return pd.DataFrame()
    df = _reg(pbp)
    is_pass = _flag(df, "pass") | (df["play_type"].astype(str).eq("pass") if "play_type" in df.columns else False)
    is_rush = _flag(df, "rush") | (df["play_type"].astype(str).eq("run") if "play_type" in df.columns else False)
    is_drop = _flag(df, "qb_dropback") | is_pass
    play = is_pass | is_rush
    df = df.loc[play].copy()
    df["_pass"] = is_pass.loc[df.index]
    df["_rush"] = is_rush.loc[df.index]
    df["_drop"] = is_drop.loc[df.index]
    df["_sack"] = _flag(df, "sack").loc[df.index]
    df["_hit"] = _flag(df, "qb_hit").loc[df.index]
    df["_td"] = _flag(df, "touchdown").loc[df.index]
    g = df.groupby(["season", "week", "posteam"], dropna=False)
    out = g.agg(
        plays=("_pass", "size"),
        pass_plays=("_pass", "sum"),
        rush_plays=("_rush", "sum"),
        dropbacks=("_drop", "sum"),
        sacks=("_sack", "sum"),
        qb_hits=("_hit", "sum"),
        tds=("_td", "sum"),
    ).reset_index()
    out = out.rename(columns={"posteam": "team"})
    out["pass_rate"] = out["pass_plays"] / out["plays"].replace(0, np.nan)
    out["sack_rate"] = out["sacks"] / out["dropbacks"].replace(0, np.nan)
    out["hit_rate"] = out["qb_hits"] / out["dropbacks"].replace(0, np.nan)
    return out


def team_season_from_week(team_week: pd.DataFrame) -> pd.DataFrame:
    if team_week is None or team_week.empty:
        return pd.DataFrame()
    g = team_week.groupby(["season", "team"], dropna=False)
    out = g.agg(
        plays=("plays", "sum"),
        pass_plays=("pass_plays", "sum"),
        rush_plays=("rush_plays", "sum"),
        dropbacks=("dropbacks", "sum"),
        sacks=("sacks", "sum"),
        qb_hits=("qb_hits", "sum"),
        n_weeks=("week", "nunique"),
    ).reset_index()
    out["pass_rate"] = out["pass_plays"] / out["plays"].replace(0, np.nan)
    out["sack_rate"] = out["sacks"] / out["dropbacks"].replace(0, np.nan)
    out["hit_rate"] = out["qb_hits"] / out["dropbacks"].replace(0, np.nan)
    return out


def coaching_events(coaches: pd.DataFrame, coordinators: pd.DataFrame) -> pd.DataFrame:
    """Season-grain dated events. Missing in-season hire timestamps stay null."""
    rows: list[dict[str, Any]] = []
    if coaches is not None and not coaches.empty:
        for rec in coaches.to_dict(orient="records"):
            rows.append(
                {
                    "season": rec.get("season"),
                    "team": rec.get("team"),
                    "role": "HC",
                    "name": rec.get("coach"),
                    "published_at": rec.get("fetched_at") or rec.get("source_published_at"),
                    "source_url": rec.get("source_url"),
                    "event_type": "season_staff",
                    "generic_numeric_adjustment": False,
                    "missingness_reason": "" if rec.get("coach") else "source_field_missing",
                }
            )
    if coordinators is not None and not coordinators.empty:
        for rec in coordinators.to_dict(orient="records"):
            oc = rec.get("oc")
            rows.append(
                {
                    "season": rec.get("season"),
                    "team": rec.get("team"),
                    "role": "OC",
                    "name": oc,
                    "published_at": rec.get("fetched_at"),
                    "source_url": rec.get("source_url"),
                    "event_type": "season_staff",
                    "generic_numeric_adjustment": False,
                    "missingness_reason": "" if (oc is not None and str(oc) not in {"", "nan"}) else "source_field_missing",
                }
            )
    return pd.DataFrame(rows)


def ol_adapter_assessment(team_season: pd.DataFrame) -> dict[str, Any]:
    return {
        "status": "assessment_only",
        "proxies": ["sack_rate", "hit_rate"],
        "player_level_numeric_adjustment": False,
        "n_team_seasons": int(len(team_season)) if team_season is not None else 0,
        "note": "OL quality is not a generic bump; sack/hit rates are descriptive only.",
    }


def build_team_context(
    *,
    cache_dir: Path | None = None,
    pbp: pd.DataFrame | None = None,
    coaches: pd.DataFrame | None = None,
    coordinators: pd.DataFrame | None = None,
    load_cache: bool = False,
) -> dict[str, Any]:
    cache = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    assessment = assess_team_context_sources(cache)
    if pbp is None and load_cache:
        p = cache / "pbp_slim.parquet"
        pbp = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    if coaches is None and load_cache:
        p = cache / "coaches.parquet"
        coaches = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    if coordinators is None and load_cache:
        p = cache / "coordinators.parquet"
        coordinators = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    tw = team_week_from_pbp(pbp if pbp is not None else pd.DataFrame())
    ts = team_season_from_week(tw)
    events = coaching_events(
        coaches if coaches is not None else pd.DataFrame(),
        coordinators if coordinators is not None else pd.DataFrame(),
    )
    ol = ol_adapter_assessment(ts)
    pit = "pit_valid" if not tw.empty else "source_missing"
    man = envelope(
        "team_context",
        sha256=sha256_frame(tw),
        pit_status=pit,
        row_count=len(tw),
        extra={
            "generic_new_oc_numeric_adjustment": False,
            "ol_adapter": ol,
        },
    )
    return {
        "team_week": tw,
        "team_season": ts,
        "coaching_events": events,
        "ol_assessment": ol,
        "manifest": man,
        "assessment": assessment,
    }
