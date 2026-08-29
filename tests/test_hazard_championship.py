"""Hazard championship gate: e_games-only swap helpers. Does not import pick_dispatch."""

from __future__ import annotations

import pandas as pd

from ppr_engine.hazard_championship import (
    CARVE_BINS_POS,
    CARVE_HAZARD_POS,
    EGAMES_FROZEN,
    decide_surviving_arms,
    frozen_egames_changed,
    swap_e_games,
)
from ppr_engine.scoring_spec import LOCKED_HASH, scoring_hash


def test_scoring_hash_locked():
    assert scoring_hash() == LOCKED_HASH


def test_swap_e_games_freezes_ppg_and_spec_a():
    board = pd.DataFrame(
        {
            "adp": [1.5, 10.0],
            "p_model": [0.8, 0.4],
            "p_market": [0.7, 0.5],
            "mispricing": [0.1, -0.1],
            "health_factor": [0.9, 1.0],
            "p_plays": [0.8, 0.9],
            "e_ppg": [18.0, 12.0],
            "e_ppg_z": [2.0, 0.5],
            "e_games": [14.0, 15.0],
            "e_points": [252.0, 180.0],
        }
    )
    swapped = swap_e_games(board, pd.Series([12.0, 15.0], index=board.index))
    assert frozen_egames_changed(board, swapped) == []
    for col in EGAMES_FROZEN:
        assert list(swapped[col]) == list(board[col])
    assert float(swapped.loc[0, "e_games"]) == 12.0
    assert float(swapped.loc[0, "e_points"]) == 18.0 * 12.0
    assert float(swapped.loc[1, "e_points"]) == 12.0 * 15.0


def test_carveout_is_position_select_not_a_fitted_blend():
    assert set(CARVE_HAZARD_POS) == {"QB", "RB"}
    assert set(CARVE_BINS_POS) == {"WR", "TE"}
    assert not set(CARVE_HAZARD_POS) & set(CARVE_BINS_POS)


def test_module_does_not_import_pick_dispatch():
    import ast
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src" / "ppr_engine" / "hazard_championship.py"
    tree = ast.parse(src.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "ppr_engine.pick_dispatch"
            assert not (node.module == "ppr_engine" and any(a.name == "pick_dispatch" for a in node.names))
        if isinstance(node, ast.Import):
            assert all("pick_dispatch" not in a.name for a in node.names)


def test_full_hazard_disqualified_when_wr_season_ppr_regresses():
    carve = pd.DataFrame(
        [
            {
                "model_arm": "full_hazard",
                "position": "ALL",
                "delta_ci_upper": -0.2,
                "delta_season": -1.0,
            },
            {
                "model_arm": "full_hazard",
                "position": "WR",
                "delta_ci_upper": -0.01,
                "delta_season": 2.01,
            },
            {
                "model_arm": "carveout_hazard_qb_rb",
                "position": "ALL",
                "delta_ci_upper": -0.3,
                "delta_season": -4.0,
            },
            {
                "model_arm": "carveout_hazard_qb_rb",
                "position": "WR",
                "delta_ci_upper": 0.0,
                "delta_season": 0.0,
            },
        ]
    )
    assert decide_surviving_arms(carve) == ["carveout_hazard_qb_rb"]
