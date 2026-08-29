"""Reporting-layer tests for residual ranges. Does not touch pick_dispatch."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ppr_engine.definitive_board import (
    completeness_flags,
    residual_quantiles,
)
from ppr_engine.live_refresh_report import adp_band, adp_round, compare_boards


def test_adp_round_and_band():
    assert adp_round(1.0) == 1
    assert adp_round(8.0) == 1
    assert adp_round(8.9) == 1
    assert adp_round(9.0) == 2
    assert adp_band(11.7) == "r1_3"
    assert adp_band(25.0) == "r4_6"
    assert adp_band(50.0) == "r7_plus"


def test_residual_quantiles_fallback_and_n():
    rng = np.random.default_rng(0)
    n = 200
    oos = pd.DataFrame(
        {
            "cohort": ["veteran_stable"] * n,
            "pos": ["WR"] * n,
            "ppg": 12.0 + rng.normal(0, 2, n),
            "pred_e_ppg": 12.0,
            "games": np.full(n, 15.0),
            "pred_e_games": 14.0,
            "season_ppr": (12.0 + rng.normal(0, 2, n)) * 15.0,
            "pred_prod_points": 12.0 * 14.0,
        }
    )
    q = residual_quantiles(oos)
    pts = q[q["quantity"].eq("e_points") & q["key_kind"].eq("cohort")]
    assert len(pts) == 1
    assert pts.iloc[0]["n"] == n
    assert pts.iloc[0]["q10"] < pts.iloc[0]["q90"]


def test_completeness_flags_unmatched_rookie():
    row = pd.Series(
        {
            "player_id": np.nan,
            "matched_history": False,
            "short_sample": True,
            "limited_history": True,
            "rookie_limited_history": True,
            "prev_injury_out_weeks": np.nan,
            "pos": "RB",
            "prev_backfield_touch_share": np.nan,
            "prev_games": np.nan,
            "information_confidence": "low",
            "data_completeness": "low",
        }
    )
    flags = completeness_flags(row)
    assert "unmatched_gsis" in flags
    assert "limited_history" in flags
    assert "rookie_limited_history" in flags
    assert "info_low" in flags


def test_compare_boards_detects_tier_and_injury():
    before = pd.DataFrame(
        {
            "name": ["A", "B"],
            "pos": ["WR", "RB"],
            "team": ["MIN", "DET"],
            "adp": [11.7, 1.7],
            "prev_injury_out_weeks": [0.0, 0.0],
        }
    )
    after = pd.DataFrame(
        {
            "name": ["A", "B"],
            "pos": ["WR", "RB"],
            "team": ["MIN", "DET"],
            "adp": [28.0, 1.7],
            "prev_injury_out_weeks": [4.0, 0.0],
        }
    )
    d = compare_boards(before, after)
    assert len(d["adp_tier_moves"]) == 1
    assert d["adp_tier_moves"].iloc[0]["player"] == "A"
    assert bool(d["adp_tier_moves"].iloc[0]["tier_changed"]) is True
    assert len(d["injury_listing_changes"]) == 1
    assert d["injury_listing_changes"].iloc[0]["prev_injury_out_weeks_after"] == 4.0


def test_compare_boards_names_dropped_players():
    before = pd.DataFrame(
        {
            "name": ["Gone"],
            "pos": ["WR"],
            "team": ["NE"],
            "adp": [80.0],
            "prev_injury_out_weeks": [0.0],
        }
    )
    after = pd.DataFrame(
        {
            "name": ["New"],
            "pos": ["RB"],
            "team": ["KC"],
            "adp": [90.0],
            "prev_injury_out_weeks": [0.0],
        }
    )
    d = compare_boards(before, after)
    dropped = d["roster_depth_flags"][d["roster_depth_flags"]["change"].eq("dropped_from_board")]
    added = d["roster_depth_flags"][d["roster_depth_flags"]["change"].eq("added_to_board")]
    assert dropped.iloc[0]["player"] == "Gone"
    assert added.iloc[0]["player"] == "New"
