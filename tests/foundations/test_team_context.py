"""Team context: PBP rates, dated coaching events, no generic OC bump."""

from __future__ import annotations

import pandas as pd

from ppr_engine.foundations.team_context import build_team_context, team_week_from_pbp


def test_team_week_pass_rate():
    pbp = pd.DataFrame(
        [
            {"season": 2024, "week": 1, "season_type": "REG", "posteam": "X", "play_type": "pass", "pass": 1, "rush": 0, "qb_dropback": 1, "sack": 0, "qb_hit": 0, "touchdown": 0},
            {"season": 2024, "week": 1, "season_type": "REG", "posteam": "X", "play_type": "run", "pass": 0, "rush": 1, "qb_dropback": 0, "sack": 0, "qb_hit": 0, "touchdown": 0},
        ]
    )
    tw = team_week_from_pbp(pbp)
    assert abs(float(tw.iloc[0]["pass_rate"]) - 0.5) < 1e-9


def test_no_generic_oc_adjustment_and_ol_assessment_only():
    coaches = pd.DataFrame([{"season": 2024, "team": "X", "coach": "HC A", "fetched_at": "2024-08-01T00:00:00Z"}])
    coords = pd.DataFrame(
        [{"season": 2024, "team": "X", "oc": "New OC", "dc": "DC", "fetched_at": "2024-08-01T00:00:00Z"}]
    )
    pbp = pd.DataFrame(
        [
            {
                "season": 2024,
                "week": 1,
                "season_type": "REG",
                "posteam": "X",
                "play_type": "pass",
                "pass": 1,
                "rush": 0,
                "qb_dropback": 1,
                "sack": 1,
                "qb_hit": 1,
                "touchdown": 0,
            }
        ]
    )
    out = build_team_context(pbp=pbp, coaches=coaches, coordinators=coords, load_cache=False)
    assert out["manifest"]["extra"]["generic_new_oc_numeric_adjustment"] is False
    assert out["ol_assessment"]["player_level_numeric_adjustment"] is False
    oc = out["coaching_events"][out["coaching_events"]["role"].eq("OC")].iloc[0]
    assert bool(oc["generic_numeric_adjustment"]) is False
    assert oc["published_at"]
