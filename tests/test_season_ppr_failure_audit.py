"""Season-PPR failure audit: incumbent, isolation, schemas. Does not run the full OOS job."""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

from ppr_engine.scoring_spec import LOCKED_HASH, scoring_hash
from ppr_engine.season_ppr_card import INCUMBENT_ARM, PRODUCTION_ARM
from ppr_engine.season_ppr_failure_audit import (
    MODEL_VERSION,
    REQUIRED_HASH,
    build_feature_lineage,
    build_reproduction,
    games_bucket,
    year_block_delta_from_abs,
)


def test_scoring_hash_locked():
    assert scoring_hash() == LOCKED_HASH == REQUIRED_HASH


def test_incumbent_is_prior_not_ridge():
    assert INCUMBENT_ARM == "prior_ppg_x_bins"
    assert PRODUCTION_ARM == "ridge_x_bins"
    assert "failure_audit" in MODEL_VERSION


def test_reproduction_schema_on_tiny_panel():
    panel = pd.DataFrame(
        {
            "player_id": ["a", "b"],
            "season": [2020, 2020],
            "pos": ["WR", "RB"],
            "cohort": ["veteran", "veteran"],
            "ppg": [15.0, 10.0],
            "games": [16.0, 8.0],
            "season_ppr": [240.0, 80.0],
            "ppg_prior": [14.0, 11.0],
            "ppg_ridge": [13.0, 12.0],
            "e_games_bins": [15.0, 12.0],
            "veteran": [True, True],
        }
    )
    out = build_reproduction(panel)
    cols = [
        "player_id",
        "season",
        "position",
        "cohort",
        "actual_ppg",
        "actual_games",
        "actual_ppr",
        "prior_ppg",
        "ridge_e_ppg",
        "bins_e_games",
        "prior_x_bins",
        "ridge_x_bins",
        "abs_error_prior",
        "abs_error_ridge",
        "error_delta_ridge_minus_prior",
        "row_validated_same_population",
        "scoring_hash",
    ]
    for c in cols:
        assert c in out.columns
    assert len(out) == 2
    assert (out["bins_e_games"] == out["prior_x_bins"] / out["prior_ppg"]).all()
    assert out["scoring_hash"].eq(LOCKED_HASH).all()
    assert out["row_validated_same_population"].all()


def test_games_bucket_edges():
    s = pd.Series([0, 4, 5, 8, 9, 12, 13, 15, 16, 17])
    b = games_bucket(s)
    assert list(b) == ["0-4", "0-4", "5-8", "5-8", "9-12", "9-12", "13-15", "13-15", "16-17", "16-17"]


def test_year_block_delta_from_abs_positive_when_b_worse():
    season = pd.Series([2019] * 30 + [2020] * 30)
    abs_a = pd.Series([1.0] * 60)
    abs_b = pd.Series([3.0] * 60)
    d, lo, hi = year_block_delta_from_abs(season, abs_a, abs_b, n_boot=50, seed=2026)
    assert d > 0
    assert lo > 0


def test_feature_lineage_covers_ep_features_and_flags_team_env_leak():
    lin = build_feature_lineage()
    names = set(lin["feature_name"].astype(str))
    assert "prev_ppg" in names
    assert "prev_route_participation" in names
    assert any("ol_upgrade_proxy" in n for n in names)
    leak = lin[lin["feature_name"].astype(str).str.contains("ol_upgrade")]
    assert leak["leakage_risk"].iloc[0] == "confirmed"
    assert leak["identical_train_apply"].iloc[0] == "n/a"


def _assert_no_pick(path: Path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "ppr_engine.pick_dispatch"
            assert node.module != "ppr_engine.draft_score"
            assert node.module != "ppr_engine.slot_policy"
            assert not (node.module == "ppr_engine" and any(a.name == "pick_dispatch" for a in node.names))
        if isinstance(node, ast.Import):
            assert all("pick_dispatch" not in a.name for a in node.names)


def test_audit_modules_do_not_import_frozen_surfaces():
    root = Path(__file__).resolve().parents[1] / "src" / "ppr_engine"
    _assert_no_pick(root / "season_ppr_failure_audit.py")
    _assert_no_pick(root / "draft_decision_audit.py")


def test_audit_does_not_assign_live_e_points_in_apply_2026():
    """Guardrail: this task must not rewrite apply_2026 scoring assignments."""
    src = (Path(__file__).resolve().parents[1] / "src" / "ppr_engine" / "apply_2026.py").read_text()
    assert "assign_incumbent_and_ridge_display" in src
    assert 'board["e_ppg"] = predict_e_ppg(board, ep_models)' not in src
    assert "from ppr_engine.season_ppr_failure_audit" not in src
