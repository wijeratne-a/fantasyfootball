"""P4 conformal intervals: method lock, coverage CSV, no pick_dispatch, rename."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from ppr_engine.calibrated_intervals import (
    CENTER_COL,
    TOL_HI,
    TOL_LO,
    conformal_quantile,
    coverage_table,
    historical_completeness,
    team_change_width_check,
    walkforward_intervals,
)
from ppr_engine.scoring_spec import LOCKED_HASH, scoring_hash


def test_scoring_hash_locked():
    assert scoring_hash() == LOCKED_HASH


def test_center_is_displayed_identity_not_a_p2_swap():
    assert CENTER_COL == "pred_prod_points"


def test_conformal_quantile_finite_sample():
    x = np.arange(100, dtype=float)
    q = conformal_quantile(x, 0.10)
    assert 0 <= q <= 20


def test_module_does_not_import_pick_dispatch():
    src = Path(__file__).resolve().parents[1] / "src" / "ppr_engine" / "calibrated_intervals.py"
    tree = ast.parse(src.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "ppr_engine.pick_dispatch"
        if isinstance(node, ast.Import):
            assert all("pick_dispatch" not in a.name for a in node.names)


def test_team_change_intervals_are_wider():
    rng = np.random.default_rng(2026)
    n = 400
    seasons = np.repeat(np.arange(2018, 2026), n // 8)
    pred = np.full(len(seasons), 150.0)
    mover = np.zeros(len(seasons), dtype=bool)
    mover[::3] = True
    noise = rng.normal(0, 20, len(seasons))
    noise[mover] = rng.normal(0, 40, int(mover.sum()))
    df = pd.DataFrame(
        {
            "season": seasons,
            "pos": ["WR"] * len(seasons),
            "season_ppr": pred + noise,
            "pred_prod_points": pred,
            "pred_prior_x_egames": pred,
            "resid": noise,
            "team_change": mover,
            "data_completeness": ["high"] * len(seasons),
        }
    )
    wf = walkforward_intervals(df)
    chk = team_change_width_check(wf)
    assert chk["movers_wider"] is True


def test_coverage_csv_schema_and_tolerance():
    wf = pd.DataFrame(
        {
            "season_ppr": [10, 20, 30, 40, 50] * 20,
            "p10": [5] * 100,
            "p90": [60] * 100,
            "pos": ["WR"] * 100,
            "data_completeness": ["high"] * 100,
            "team_change": [False] * 100,
        }
    )
    cov = coverage_table(wf)
    assert "data_completeness_tier" in cov.columns
    assert "information_confidence" not in "".join(cov.columns)
    assert TOL_LO == 0.07 and TOL_HI == 0.13


def test_team_change_downgrades_historical_completeness():
    df = pd.DataFrame(
        {
            "player_id": ["a", "b"],
            "pos": ["WR", "WR"],
            "prev_target_share": [0.2, 0.2],
            "short_sample": [False, False],
            "team_change": [True, False],
        }
    )
    t = historical_completeness(df)
    assert t.iloc[0] == "medium"
    assert t.iloc[1] == "high"
