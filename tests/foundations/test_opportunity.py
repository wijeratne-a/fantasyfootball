"""Opportunity pipeline: documented denominators, no invented zeros, PIT seasons < Y."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ppr_engine.foundations.opportunity import (
    SHARE_SPECS,
    build_opportunity_tables,
    player_week_from_stats,
    season_rollups,
)
from ppr_engine.foundations.validation import assert_no_invented_zeros


def _weeks() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "player_id": "p1",
                "player_display_name": "One",
                "position": "WR",
                "season": 2024,
                "week": 1,
                "season_type": "REG",
                "team": "X",
                "targets": 10,
                "carries": 0,
                "attempts": 0,
                "receptions": 7,
                "receiving_air_yards": 100,
                "passing_air_yards": 0,
            },
            {
                "player_id": "p2",
                "player_display_name": "Two",
                "position": "WR",
                "season": 2024,
                "week": 1,
                "season_type": "REG",
                "team": "X",
                "targets": 10,
                "carries": 0,
                "attempts": 0,
                "receptions": 5,
                "receiving_air_yards": 100,
                "passing_air_yards": 0,
            },
            {
                "player_id": "p3",
                "player_display_name": "Three",
                "position": "RB",
                "season": 2025,
                "week": 1,
                "season_type": "REG",
                "team": "Y",
                "targets": 4,
                "carries": 15,
                "attempts": 0,
                "receptions": 3,
                "receiving_air_yards": 20,
                "passing_air_yards": 0,
            },
        ]
    )


def test_target_share_uses_team_week_sum():
    pw = player_week_from_stats(_weeks())
    p1 = pw[pw["player_id"] == "p1"].iloc[0]
    assert p1["team_targets"] == 20
    assert abs(float(p1["target_share"]) - 0.5) < 1e-9
    assert SHARE_SPECS["target_share"]["den_formula"]


def test_missing_targets_are_null_not_zero():
    df = _weeks()
    df.loc[df["player_id"] == "p1", "targets"] = np.nan
    pw = player_week_from_stats(df)
    row = pw[pw["player_id"] == "p1"].iloc[0]
    assert pd.isna(row["target_share"])
    assert row["target_share_missingness_reason"] == "source_field_missing"
    assert_no_invented_zeros(df.loc[df["player_id"] == "p1", "targets"], pw.loc[pw["player_id"] == "p1", "target_share"])


def test_zero_team_denominator_is_null():
    df = _weeks().head(1).copy()
    df["targets"] = 0
    pw = player_week_from_stats(df)
    assert pd.isna(pw.iloc[0]["target_share"])
    assert "denominator" in str(pw.iloc[0]["target_share_missingness_reason"])


def test_preseason_rollup_excludes_target_season_and_later():
    pw = player_week_from_stats(_weeks())
    seas = season_rollups(pw, target_season=2025)
    assert set(seas["season"].unique()) == {2024}
    seas26 = season_rollups(pw, target_season=2026)
    assert set(seas26["season"].unique()) <= {2024, 2025}


def test_snaps_unjoined_are_null_not_zero():
    pw = player_week_from_stats(_weeks())
    built = build_opportunity_tables(
        player_weeks=_weeks(),
        snap_counts=pd.DataFrame(),
        pbp=pd.DataFrame(),
        target_season=2026,
        load_cache=False,
    )
    assert "snap_share" in built["player_week"].columns
    assert built["player_week"]["snap_share"].isna().all()
    assert (built["player_week"]["snap_share_missingness_reason"] != "").all()
    assert built["manifest"]["research_only"] is True
    assert built["manifest"]["production_consumers"] == []


def test_pbp_inside5_share():
    pbp = pd.DataFrame(
        [
            {
                "season": 2024,
                "week": 1,
                "season_type": "REG",
                "play_type": "run",
                "rush": 1,
                "pass": 0,
                "yardline_100": 3,
                "rusher_player_id": "p1",
                "receiver_player_id": None,
                "posteam": "X",
            },
            {
                "season": 2024,
                "week": 1,
                "season_type": "REG",
                "play_type": "run",
                "rush": 1,
                "pass": 0,
                "yardline_100": 2,
                "rusher_player_id": "p2",
                "receiver_player_id": None,
                "posteam": "X",
            },
        ]
    )
    built = build_opportunity_tables(
        player_weeks=_weeks(),
        snap_counts=pd.DataFrame(),
        pbp=pbp,
        target_season=2026,
    )
    pw = built["player_week"]
    p1 = pw[(pw["player_id"] == "p1") & (pw["season"] == 2024)].iloc[0]
    assert p1["inside5_carries"] == 1
    assert p1["team_inside5_carries"] == 2
    assert abs(float(p1["inside5_carry_share"]) - 0.5) < 1e-9
