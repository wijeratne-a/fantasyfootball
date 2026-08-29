"""Injury / eligibility archive. Empty source is never a health certificate.

FSE cannot become official. This module does not write e_games or health_factor.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ppr_engine.foundations._paths import CACHE_DIR
from ppr_engine.foundations.pit import as_utc
from ppr_engine.foundations.provenance import envelope, sha256_frame
from ppr_engine.foundations.validation import INJURY_EVENT_REQUIRED, require_columns

OFFICIAL_SOURCE_TYPES = frozenset({"nfl_official", "team_report", "nflverse", "official_injury_report"})
FSE_SOURCE_TYPES = frozenset({"fse", "fse_transcript", "youtube", "fantasy_stock_exchange"})
SCORE_COLUMNS = frozenset({"e_games", "health_factor", "e_ppg", "e_points"})

EVENT_COLUMNS = [
    "player_id",
    "season",
    "week",
    "team",
    "position",
    "name",
    "published_at",
    "source_type",
    "archive_status",
    "report_status",
    "practice_status",
    "report_primary_injury",
    "eligibility_tag",
    "is_official",
    "healthy_inferred",
]


def _clean_event_columns() -> list[str]:
    return list(EVENT_COLUMNS)


def fse_cannot_be_official(source_type: str) -> bool:
    return str(source_type).strip().lower() in FSE_SOURCE_TYPES


def classify_empty(status: str) -> str:
    if status in {"source_missing", "fetched_empty"}:
        return status
    return status


def assess_injury_sources(cache_dir: Path | None = None) -> dict[str, Any]:
    cache = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    hist_path = cache / "injuries.parquet"
    y_path = cache / "injuries_2026.parquet"
    hist_status = "source_missing"
    hist_rows = 0
    hist_seasons = None
    if hist_path.exists():
        hist = pd.read_parquet(hist_path)
        if hist.empty or hist.shape == (0, 0):
            hist_status = "fetched_empty"
        else:
            hist_status = "present"
            hist_rows = len(hist)
            if "season" in hist.columns:
                s = pd.to_numeric(hist["season"], errors="coerce").dropna()
                if not s.empty:
                    hist_seasons = [int(s.min()), int(s.max())]
    y_status = "source_missing"
    y_rows = 0
    y_shape = None
    if y_path.exists():
        ydf = pd.read_parquet(y_path)
        y_shape = list(ydf.shape)
        if ydf.empty or ydf.shape == (0, 0):
            y_status = "fetched_empty"
            y_rows = 0
        else:
            y_status = "present"
            y_rows = len(ydf)
    return {
        "research_only": True,
        "production_consumers": [],
        "historical": {
            "table": "injuries",
            "status": hist_status,
            "rows": hist_rows,
            "season_span": hist_seasons,
            "path": str(hist_path),
        },
        "injuries_2026": {
            "table": "injuries_2026",
            "status": y_status,
            "rows": y_rows,
            "shape": y_shape,
            "path": str(y_path),
            "healthy_inferred": False,
            "note": "fetched_empty or source_missing is not a health certificate",
        },
        "fse_official": False,
        "writes_e_games": False,
        "writes_health_factor": False,
    }


def events_from_nflverse(injuries: pd.DataFrame, *, source_type: str = "nflverse") -> pd.DataFrame:
    if injuries is None or injuries.empty or injuries.shape == (0, 0):
        return pd.DataFrame(columns=_clean_event_columns() + ["healthy_inferred"])
    df = injuries.copy()
    pid = df["gsis_id"] if "gsis_id" in df.columns else df.get("player_id")
    pub = df["date_modified"] if "date_modified" in df.columns else None
    out = pd.DataFrame(
        {
            "player_id": pid.astype(str) if pid is not None else "",
            "season": pd.to_numeric(df.get("season"), errors="coerce"),
            "week": pd.to_numeric(df.get("week"), errors="coerce"),
            "team": df["team"].astype(str) if "team" in df.columns else "",
            "position": df["position"].astype(str) if "position" in df.columns else "",
            "name": df["full_name"].astype(str) if "full_name" in df.columns else "",
            "published_at": pub if pub is not None else pd.NaT,
            "source_type": source_type,
            "archive_status": "usable_historical",
            "report_status": df["report_status"] if "report_status" in df.columns else "",
            "practice_status": df["practice_status"] if "practice_status" in df.columns else "",
            "report_primary_injury": df["report_primary_injury"] if "report_primary_injury" in df.columns else "",
            "eligibility_tag": df["report_status"] if "report_status" in df.columns else "",
            "is_official": source_type in OFFICIAL_SOURCE_TYPES and not fse_cannot_be_official(source_type),
            "healthy_inferred": False,
        }
    )
    return out


def empty_snapshot(*, season: int, reason: str) -> pd.DataFrame:
    if reason not in {"source_missing", "fetched_empty"}:
        raise ValueError("empty snapshot reason must be source_missing or fetched_empty")
    return pd.DataFrame(
        [
            {
                "season": int(season),
                "player_id": "",
                "archive_status": reason,
                "source_type": "nflverse",
                "healthy_inferred": False,
                "is_official": False,
                "note": "empty injury source is not healthy",
            }
        ]
    )


def ingest_event(event: dict[str, Any]) -> dict[str, Any]:
    src = str(event.get("source_type") or "").strip().lower()
    if fse_cannot_be_official(src):
        event = dict(event)
        event["is_official"] = False
        event["archive_status"] = "blocked_unofficial"
        event["note"] = "FSE cannot become official"
    if not event.get("published_at"):
        event = dict(event)
        event["archive_status"] = event.get("archive_status") or "pit_rejected"
        event["pit_rejected"] = True
        event["pit_reason"] = "published_at required"
    event["healthy_inferred"] = False
    for col in SCORE_COLUMNS:
        if col in event:
            raise PermissionError(f"injury archive must not write {col}")
    return event


def build_injury_archive(
    *,
    cache_dir: Path | None = None,
    historical: pd.DataFrame | None = None,
    current_season_table: pd.DataFrame | None = None,
    current_season: int = 2026,
    load_cache: bool = False,
) -> dict[str, Any]:
    cache = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    assessment = assess_injury_sources(cache)
    if historical is None and load_cache:
        p = cache / "injuries.parquet"
        historical = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    if current_season_table is None and load_cache:
        p = cache / f"injuries_{current_season}.parquet"
        current_season_table = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    events = events_from_nflverse(historical) if historical is not None else pd.DataFrame()
    cur = current_season_table if current_season_table is not None else pd.DataFrame()
    if cur is None or cur.empty or cur.shape == (0, 0):
        reason = "fetched_empty" if (cache / f"injuries_{current_season}.parquet").exists() or (
            current_season_table is not None
        ) else "source_missing"
        if current_season_table is not None and (current_season_table.empty or current_season_table.shape == (0, 0)):
            reason = "fetched_empty"
        snapshot = empty_snapshot(season=current_season, reason=reason)
        cur_status = reason
    else:
        snapshot = events_from_nflverse(cur)
        snapshot["archive_status"] = "usable_historical"
        cur_status = "present"
    man = envelope(
        "injury_eligibility_archive",
        sha256=sha256_frame(events),
        pit_status="fetched_empty" if cur_status == "fetched_empty" else (
            "source_missing" if cur_status == "source_missing" else "pit_valid"
        ),
        row_count=len(events),
        extra={
            "current_season": int(current_season),
            "current_season_status": cur_status,
            "healthy_inferred": False,
            "writes_e_games": False,
            "writes_health_factor": False,
            "fse_cannot_be_official": True,
        },
    )
    return {
        "events": events,
        "current_snapshot": snapshot,
        "manifest": man,
        "assessment": assessment,
    }


def assert_no_score_writes(frame: pd.DataFrame) -> None:
    if frame is None or frame.empty:
        return
    hits = [c for c in SCORE_COLUMNS if c in frame.columns]
    if hits:
        raise PermissionError(f"injury archive tables must not contain {hits}")
