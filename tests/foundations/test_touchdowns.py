"""TD opportunity priors fit on seasons < Y and do not write forecasts."""

from __future__ import annotations

import pandas as pd

from ppr_engine.foundations.touchdowns import build_td_component, empirical_td_rates


def test_priors_exclude_target_season():
    pw = pd.DataFrame(
        [
            {"player_id": "a", "season": 2023, "position": "RB", "carries": 100, "targets": 20, "rushing_tds": 10, "receiving_tds": 2, "attempts": 0, "passing_tds": 0, "inside5_carries": 20},
            {"player_id": "b", "season": 2025, "position": "RB", "carries": 100, "targets": 20, "rushing_tds": 50, "receiving_tds": 2, "attempts": 0, "passing_tds": 0, "inside5_carries": 20},
        ]
    )
    priors = empirical_td_rates(pw, target_season=2025)
    rb = priors[priors["position"] == "RB"].iloc[0]
    assert abs(float(rb["rush_td_per_carry"]) - 0.10) < 1e-9
    assert "2025" not in str(rb["train_seasons"])


def test_component_does_not_claim_forecast_writes():
    pw = pd.DataFrame(
        [{"player_id": "a", "season": 2024, "position": "WR", "carries": 0, "targets": 50, "rushing_tds": 0, "receiving_tds": 5, "attempts": 0, "passing_tds": 0}]
    )
    out = build_td_component(pw, target_season=2026)
    assert out["manifest"]["extra"]["changes_forecasts"] is False
    assert out["manifest"]["research_only"] is True
    assert "e_points" not in out["priors"].columns
