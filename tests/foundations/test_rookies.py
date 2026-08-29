"""Rookie foundation: draft-round baseline preserved; college blocked; years_exp=0 documented."""

from __future__ import annotations

import pandas as pd

from ppr_engine.foundations.rookies import (
    COLLEGE_BLOCK_REASON,
    block_college_ingest,
    build_rookie_foundation,
    round_bucket,
    years_exp_zero_with_nfl_stats,
)


def test_round_buckets_preserved():
    assert round_bucket(1) == "r1"
    assert round_bucket(2) == "r2"
    assert round_bucket(3) == "r3"
    assert round_bucket(7) == "r4plus_or_udfa"
    assert round_bucket(None) == "r4plus_or_udfa"


def test_college_ingest_blocked():
    b = block_college_ingest()
    assert b["ingested"] is False
    assert b["reason"] == COLLEGE_BLOCK_REASON


def test_years_exp_zero_with_nfl_weeks_documented():
    rosters = pd.DataFrame(
        [
            {"gsis_id": "00-r", "season": 2024, "years_exp": 0, "full_name": "Rook", "position": "WR"},
            {"gsis_id": "00-v", "season": 2024, "years_exp": 4, "full_name": "Vet", "position": "WR"},
        ]
    )
    weeks = pd.DataFrame(
        [
            {"player_id": "00-r", "season": 2024, "targets": 3},
            {"player_id": "00-r", "season": 2024, "targets": 4},
        ]
    )
    doc = years_exp_zero_with_nfl_stats(rosters, weeks)
    assert len(doc) == 1
    assert int(doc.iloc[0]["n_nfl_weeks"]) == 2
    assert bool(doc.iloc[0]["college_stats_used"]) is False
    out = build_rookie_foundation(rosters=rosters, player_weeks=weeks, load_cache=False)
    assert out["baseline"]["preserved"] is True
    assert out["college"]["ingested"] is False
