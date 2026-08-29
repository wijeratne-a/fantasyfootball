"""Rookie research foundation. Preserves the draft-round baseline; college ingest is blocked.

years_exp=0 rows that already have NFL weekly stats are documented, not treated as
college production. No lawful PIT college box-score source is ingested.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ppr_engine.foundations._paths import CACHE_DIR
from ppr_engine.foundations.provenance import envelope, sha256_frame

ROUND_BUCKETS = ("r1", "r2", "r3", "r4plus_or_udfa")
COLLEGE_BLOCK_REASON = "no_lawful_pit_college_box_score_source"


def round_bucket(rnd: object) -> str:
    r = pd.to_numeric(pd.Series([rnd]), errors="coerce").iloc[0]
    if pd.isna(r):
        return "r4plus_or_udfa"
    r = int(r)
    if r <= 1:
        return "r1"
    if r == 2:
        return "r2"
    if r == 3:
        return "r3"
    return "r4plus_or_udfa"


def assess_rookie_sources(cache_dir: Path | None = None) -> dict[str, Any]:
    cache = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    tables = {}
    for name, note in (
        ("draft_picks", "NFL draft capital; preseason-valid once the draft occurred"),
        ("rosters", "years_exp / rookie_year; 2026 rows exist"),
        ("players", "rookie_season / draft_round"),
        ("player_weeks", "NFL weekly stats — not college"),
        ("ff_playerids", "cfbref_id present for some players; no college box scores in repo"),
    ):
        p = cache / f"{name}.parquet"
        status = "source_missing"
        rows = 0
        if p.exists():
            df = pd.read_parquet(p)
            status = "fetched_empty" if df.empty else "present"
            rows = len(df)
        tables[name] = {"status": status, "rows": rows, "note": note}
    college = cache / "college_player_seasons.parquet"
    tables["college_player_seasons"] = {
        "status": "source_missing" if not college.exists() else "present",
        "rows": 0,
        "note": COLLEGE_BLOCK_REASON,
    }
    return {
        "research_only": True,
        "production_consumers": [],
        "tables": tables,
        "college_ingest": "blocked",
        "college_block_reason": COLLEGE_BLOCK_REASON,
        "baseline": "position × draft-round mean of historical first-year NFL season PPR",
        "baseline_preserved": True,
    }


def years_exp_zero_with_nfl_stats(
    rosters: pd.DataFrame,
    player_weeks: pd.DataFrame,
) -> pd.DataFrame:
    """Document years_exp=0 players who already have NFL weekly rows (not college)."""
    if rosters is None or rosters.empty or player_weeks is None or player_weeks.empty:
        return pd.DataFrame(
            columns=["gsis_id", "season", "years_exp", "n_nfl_weeks", "note"]
        )
    r = rosters.copy()
    r["years_exp"] = pd.to_numeric(r.get("years_exp"), errors="coerce")
    z = r[r["years_exp"] == 0]
    if z.empty:
        return pd.DataFrame(columns=["gsis_id", "season", "years_exp", "n_nfl_weeks", "note"])
    pw = player_weeks.copy()
    pw["season"] = pd.to_numeric(pw["season"], errors="coerce")
    pid = "player_id" if "player_id" in pw.columns else "gsis_id"
    counts = (
        pw.groupby([pid, "season"], dropna=False)
        .size()
        .rename("n_nfl_weeks")
        .reset_index()
        .rename(columns={pid: "gsis_id"})
    )
    z = z.rename(columns={"gsis_id": "gsis_id"})
    z["season"] = pd.to_numeric(z["season"], errors="coerce")
    out = z.merge(counts, on=["gsis_id", "season"], how="inner")
    out = out[out["n_nfl_weeks"] > 0].copy()
    out["note"] = "years_exp=0 with NFL weekly stats is not college production"
    out["college_stats_used"] = False
    keep = [c for c in ("gsis_id", "season", "full_name", "position", "years_exp", "n_nfl_weeks", "note", "college_stats_used") if c in out.columns]
    return out[keep].drop_duplicates()


def draft_round_baseline_schema() -> dict[str, Any]:
    return {
        "identity": "rookie_position_x_draft_round_mean",
        "buckets": list(ROUND_BUCKETS),
        "outcome": "first-year NFL season PPR (walk-forward by draft class)",
        "college_features": "blocked",
        "preserved": True,
        "research_only": True,
        "production_consumers": [],
    }


def block_college_ingest() -> dict[str, Any]:
    return {
        "ingested": False,
        "reason": COLLEGE_BLOCK_REASON,
        "research_only": True,
    }


def build_rookie_foundation(
    *,
    cache_dir: Path | None = None,
    rosters: pd.DataFrame | None = None,
    player_weeks: pd.DataFrame | None = None,
    load_cache: bool = False,
) -> dict[str, Any]:
    cache = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    assessment = assess_rookie_sources(cache)
    if load_cache:
        if rosters is None:
            p = cache / "rosters.parquet"
            rosters = pd.read_parquet(p) if p.exists() else pd.DataFrame()
        if player_weeks is None:
            p = cache / "player_weeks.parquet"
            player_weeks = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    doc = years_exp_zero_with_nfl_stats(
        rosters if rosters is not None else pd.DataFrame(),
        player_weeks if player_weeks is not None else pd.DataFrame(),
    )
    man = envelope(
        "rookie_research_foundation",
        sha256=sha256_frame(doc),
        pit_status="pit_valid",
        row_count=len(doc),
        extra={
            "college_ingest": block_college_ingest(),
            "baseline": draft_round_baseline_schema(),
        },
    )
    return {
        "years_exp_zero_nfl_stats": doc,
        "baseline": draft_round_baseline_schema(),
        "college": block_college_ingest(),
        "manifest": man,
        "assessment": assessment,
    }
