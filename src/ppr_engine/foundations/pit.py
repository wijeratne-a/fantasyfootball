"""Point-in-time (PIT) utilities for research foundations.

Fail closed: missing published_at is not an effective-date substitute.
Naive datetimes are treated as UTC, not local midnight.
Season aggregates must not include weeks after the cutoff.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd


class PitRejected(ValueError):
    """Event or row is not usable at the requested as-of / cutoff."""


def as_utc(ts: datetime | pd.Timestamp | str | None) -> datetime | None:
    if ts is None or (isinstance(ts, float) and pd.isna(ts)):
        return None
    if isinstance(ts, str) and not str(ts).strip():
        return None
    t = pd.Timestamp(ts)
    if pd.isna(t):
        return None
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return t.to_pydatetime()


def naive_as_utc_midnight(value: str | datetime, *, assume_tz: str = "UTC") -> datetime:
    """Date-only or naive midnight is UTC, not a local-timezone wall clock.

    Adversarial case: 2024-09-08 00:00 America/New_York is 2024-09-08 04:00 UTC.
    Callers that omit a timezone must not silently shift the cutoff.
    """
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    s = str(value).strip()
    t = pd.Timestamp(s)
    if t.tzinfo is None:
        if assume_tz.upper() != "UTC":
            t = t.tz_localize(ZoneInfo(assume_tz)).tz_convert("UTC")
        else:
            t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return t.to_pydatetime()


def require_published_at(event: dict[str, Any]) -> datetime:
    pub = as_utc(event.get("published_at"))
    if pub is None:
        raise PitRejected("published_at is required; effective_date is not a substitute")
    return pub


def is_pit_valid(event: dict[str, Any], *, as_of: datetime, cutoff: datetime | None = None) -> bool:
    """Return True iff the event may be used at as_of (and optional season cutoff)."""
    try:
        assert_pit_valid(event, as_of=as_of, cutoff=cutoff)
        return True
    except PitRejected:
        return False


def assert_pit_valid(event: dict[str, Any], *, as_of: datetime, cutoff: datetime | None = None) -> None:
    as_of_u = as_utc(as_of)
    if as_of_u is None:
        raise PitRejected("as_of is required")
    pub = require_published_at(event)
    occurred = as_utc(event.get("occurred_at") or event.get("event_at"))
    retrieved = as_utc(event.get("retrieved_at"))

    if occurred is not None and pub > as_of_u and occurred <= as_of_u:
        raise PitRejected("future-published past event: occurred before as_of but published_at after as_of")
    if pub > as_of_u:
        raise PitRejected("published_at is after as_of")
    gate = cutoff or as_of_u
    gate_u = as_utc(gate)
    if gate_u is None:
        raise PitRejected("cutoff unparseable")
    if pub > gate_u:
        raise PitRejected("published_at is after cutoff")
    # Retrieved later is allowed if the publication itself is before cutoff.
    if retrieved is not None and retrieved > gate_u and pub <= gate_u:
        return
    if retrieved is not None and pub > gate_u:
        raise PitRejected("published after cutoff")


def filter_weeks_before_cutoff(
    df: pd.DataFrame,
    *,
    cutoff_week: int,
    week_col: str = "week",
) -> pd.DataFrame:
    if df is None or df.empty:
        return df.copy() if df is not None else pd.DataFrame()
    if week_col not in df.columns:
        raise PitRejected(f"missing {week_col} for week cutoff")
    w = pd.to_numeric(df[week_col], errors="coerce")
    return df.loc[w.notna() & (w <= int(cutoff_week))].copy()


def season_aggregate_pit(
    weeks: pd.DataFrame,
    *,
    cutoff_week: int,
    group_cols: list[str],
    sum_cols: list[str],
    week_col: str = "week",
) -> pd.DataFrame:
    """Season rollup that drops post-cutoff weeks. Empty if every week is after cutoff."""
    kept = filter_weeks_before_cutoff(weeks, cutoff_week=cutoff_week, week_col=week_col)
    if kept.empty:
        return kept
    g = kept.groupby(group_cols, dropna=False)
    out = g[sum_cols].sum(min_count=1).reset_index()
    out["pit_cutoff_week"] = int(cutoff_week)
    out["n_weeks_included"] = g[week_col].nunique().to_numpy()
    return out


def seasons_strictly_before(season: int, seasons: list[int] | pd.Series) -> list[int]:
    """Preseason of target Y may use seasons < Y only."""
    y = int(season)
    return sorted({int(s) for s in seasons if pd.notna(s) and int(s) < y})
