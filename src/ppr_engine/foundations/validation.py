"""Schema validation for foundations tables. Fail closed on missing required fields."""

from __future__ import annotations

from typing import Any

import pandas as pd

PLAYER_WEEK_REQUIRED = (
    "player_id",
    "season",
    "week",
    "team",
    "position",
)
TEAM_WEEK_REQUIRED = ("season", "week", "team")
INJURY_EVENT_REQUIRED = (
    "player_id",
    "season",
    "published_at",
    "source_type",
    "archive_status",
)
PROJECTION_SNAPSHOT_REQUIRED = (
    "provider",
    "snapshot_published_at",
    "player_id",
    "season",
    "metric",
    "value",
)


class SchemaError(ValueError):
    pass


def require_columns(df: pd.DataFrame, cols: tuple[str, ...] | list[str], *, table: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SchemaError(f"{table} missing columns {missing}")


def share_bounds_ok(s: pd.Series, *, lo: float = 0.0, hi: float = 1.0) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    return x.isna() | ((x >= lo) & (x <= hi + 1e-9))


def assert_no_invented_zeros(raw: pd.Series, derived: pd.Series) -> None:
    """Where the source field is missing, derived must be null — not filled with 0."""
    raw_missing = raw.isna() | (raw.astype(str).str.lower().isin(["", "nan", "none"]))
    invented = raw_missing & derived.notna() & pd.to_numeric(derived, errors="coerce").eq(0)
    if bool(invented.any()):
        raise SchemaError("invented zeros where source field is missing")


def provenance_ok(payload: dict[str, Any]) -> bool:
    return (
        payload.get("research_only") is True
        and payload.get("production_consumers") == []
        and "dataset_id" in payload
        and "sha256" in payload
        and "pit_status" in payload
    )
