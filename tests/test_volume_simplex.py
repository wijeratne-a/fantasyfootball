import numpy as np
import pandas as pd

from ppr_engine.volume_simplex import (
    RESIDUAL_ID,
    leakage_table,
    project_simplex,
    reconcile_board,
    reconcile_group,
    softmax,
)


def test_softmax_sums_to_one():
    p = softmax(np.array([0.2, 0.1, -1.0, 3.0]))
    assert abs(float(p.sum()) - 1.0) < 1e-12
    assert p.argmax() == 3


def test_residual_keeps_listed_mass():
    rec = reconcile_group(["a", "b"], np.array([0.30, 0.20]), mode="residual")
    listed = rec[~rec["is_residual"]]
    resid = rec[rec["is_residual"]].iloc[0]
    assert abs(float(listed["reconciled_share"].sum()) - 0.50) < 1e-12
    assert abs(float(resid["reconciled_share"]) - 0.50) < 1e-12
    assert abs(float(rec["reconciled_share"].sum()) - 1.0) < 1e-12
    assert resid["player_id"] == RESIDUAL_ID


def test_listed_softmax_forces_sum_one_on_players():
    rec = reconcile_group(["a", "b"], np.array([0.30, 0.20]), mode="listed_softmax")
    listed = rec[~rec["is_residual"]]
    assert abs(float(listed["reconciled_share"].sum()) - 1.0) < 1e-12
    assert abs(float(listed.loc[listed.player_id == "a", "reconciled_share"].iloc[0]) - 0.6) < 1e-12


def test_project_simplex_four_player_toy():
    s = project_simplex(np.array([0.4, 0.25, 0.1, 0.05]))
    assert s.shape == (5,)
    assert abs(float(s[:-1].sum()) - 0.80) < 1e-12
    assert abs(float(s[-1]) - 0.20) < 1e-12
    assert abs(float(s.sum()) - 1.0) < 1e-12


def test_reconcile_board_toy_roster():
    board = pd.DataFrame(
        {
            "player_id": ["a", "b", "c", "d"],
            "name": ["A", "B", "C", "D"],
            "pos": ["WR", "WR", "RB", "RB"],
            "team": ["ZZ", "ZZ", "ZZ", "ZZ"],
            "target_share_prior": [0.25, 0.15, 0.08, 0.04],
        }
    )
    hist = pd.DataFrame(
        {
            "season": [2025] * 4,
            "player_id": ["a", "b", "c", "d"],
            "pos": ["WR", "WR", "RB", "RB"],
            "team": ["ZZ"] * 4,
            "target_share": [0.25, 0.15, 0.08, 0.04],
            "backfield_touch_share": [0.05, 0.04, 0.25, 0.12],
            "sum_carries": [0.0, 0.0, 180.0, 60.0],
            "sum_targets": [90.0, 50.0, 30.0, 15.0],
            "team_dropbacks": [600.0] * 4,
        }
    )
    rec = reconcile_board(board, hist, prior_season=2025, mode="residual")
    leak = leakage_table(rec)
    ts = leak[(leak["kind"] == "target") & (leak["mode"] == "residual")].iloc[0]
    assert abs(float(ts["abs_sum_minus_one"])) < 1e-12
    assert ts["residual_share"] > 0.4
    rb = leak[(leak["kind"] == "rb_carry") & (leak["mode"] == "residual")].iloc[0]
    assert abs(float(rb["raw_listed_sum"]) - 1.0) < 1e-12
