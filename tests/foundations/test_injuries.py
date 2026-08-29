"""Injury archive: empty ≠ healthy; FSE cannot be official; no score writes."""

from __future__ import annotations

import pandas as pd
import pytest

from ppr_engine.foundations.injuries import (
    assert_no_score_writes,
    build_injury_archive,
    empty_snapshot,
    fse_cannot_be_official,
    ingest_event,
)


def test_fetched_empty_is_not_healthy():
    snap = empty_snapshot(season=2026, reason="fetched_empty")
    assert bool(snap.iloc[0]["healthy_inferred"]) is False
    assert snap.iloc[0]["archive_status"] == "fetched_empty"


def test_fse_cannot_become_official():
    assert fse_cannot_be_official("fse_transcript") is True
    ev = ingest_event(
        {
            "player_id": "x",
            "source_type": "fse",
            "published_at": "2026-08-20T00:00:00Z",
            "is_official": True,
        }
    )
    assert ev["is_official"] is False
    assert ev["archive_status"] == "blocked_unofficial"


def test_refuses_e_games_write():
    with pytest.raises(PermissionError):
        ingest_event({"player_id": "x", "source_type": "nflverse", "published_at": "2024-01-01T00:00:00Z", "e_games": 8})


def test_build_empty_current_season():
    hist = pd.DataFrame(
        {
            "gsis_id": ["00-1"],
            "season": [2024],
            "week": [1],
            "team": ["X"],
            "position": ["WR"],
            "full_name": ["A"],
            "date_modified": [pd.Timestamp("2024-09-10T12:00:00Z")],
            "report_status": ["Out"],
            "practice_status": ["DNP"],
            "report_primary_injury": ["Knee"],
        }
    )
    out = build_injury_archive(
        historical=hist,
        current_season_table=pd.DataFrame(),
        current_season=2026,
        load_cache=False,
    )
    assert_no_score_writes(out["events"])
    assert bool(out["current_snapshot"].iloc[0]["healthy_inferred"]) is False
    assert out["current_snapshot"].iloc[0]["archive_status"] == "fetched_empty"
    assert out["manifest"]["extra"]["writes_e_games"] is False
    assert out["events"].iloc[0]["archive_status"] == "usable_historical"
