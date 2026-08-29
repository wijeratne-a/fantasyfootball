"""Adversarial PIT tests for foundations.pit."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from ppr_engine.foundations.pit import (
    PitRejected,
    assert_pit_valid,
    filter_weeks_before_cutoff,
    is_pit_valid,
    naive_as_utc_midnight,
    season_aggregate_pit,
    seasons_strictly_before,
)


AS_OF = datetime(2024, 9, 8, 12, 0, tzinfo=timezone.utc)


def test_future_published_past_event_rejected():
    event = {
        "occurred_at": "2024-09-01T18:00:00Z",
        "published_at": "2024-09-09T00:00:00Z",
    }
    with pytest.raises(PitRejected, match="future-published"):
        assert_pit_valid(event, as_of=AS_OF)


def test_effective_date_without_published_at_rejected():
    event = {"effective_date": "2024-09-01", "occurred_at": "2024-09-01T00:00:00Z"}
    with pytest.raises(PitRejected, match="published_at"):
        assert_pit_valid(event, as_of=AS_OF)


def test_retrieved_later_published_before_cutoff_allowed():
    event = {
        "published_at": "2024-09-07T10:00:00Z",
        "retrieved_at": "2024-09-10T00:00:00Z",
        "occurred_at": "2024-09-07T09:00:00Z",
    }
    cutoff = datetime(2024, 9, 8, 0, 0, tzinfo=timezone.utc)
    assert is_pit_valid(event, as_of=AS_OF, cutoff=cutoff) is True


def test_timezone_naive_midnight_is_utc_not_local():
    utc_mid = naive_as_utc_midnight("2024-09-08")
    assert utc_mid.tzinfo is not None
    assert utc_mid.hour == 0
    ny = naive_as_utc_midnight("2024-09-08T00:00:00", assume_tz="America/New_York")
    assert ny.hour == 4  # EDT (UTC-4) on 2024-09-08
    # Naive as UTC must not equal NY local midnight converted.
    assert utc_mid != ny


def test_season_aggregate_drops_post_cutoff_weeks():
    weeks = pd.DataFrame(
        {
            "player_id": ["a", "a", "a"],
            "week": [1, 10, 18],
            "targets": [10, 10, 50],
        }
    )
    out = season_aggregate_pit(
        weeks, cutoff_week=10, group_cols=["player_id"], sum_cols=["targets"]
    )
    assert len(out) == 1
    assert float(out.iloc[0]["targets"]) == 20
    empty = filter_weeks_before_cutoff(weeks, cutoff_week=0)
    assert empty.empty


def test_preseason_uses_seasons_strictly_before_target():
    assert seasons_strictly_before(2026, [2024, 2025, 2026, 2027]) == [2024, 2025]
