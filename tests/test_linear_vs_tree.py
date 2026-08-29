"""Linear vs tree diagnostic: isolation, identical features, optional LightGBM smoke."""

from __future__ import annotations

import pytest

from ppr_engine.linear_vs_tree import TREE_FEATURES, _monotone
from ppr_engine.scoring_spec import LOCKED_HASH, scoring_hash


def test_scoring_hash_locked():
    assert scoring_hash() == LOCKED_HASH


def test_tree_features_are_lagged_v4_inputs():
    assert "lag_target_share" in TREE_FEATURES
    assert "lag_rb_carry_share" in TREE_FEATURES
    assert "lag_sum_receptions" in TREE_FEATURES
    assert "lag_sum_carries" in TREE_FEATURES
    # Must not sneak in explainability candidates.
    assert "role_rz_gap" not in TREE_FEATURES
    assert "catchable_rate" not in TREE_FEATURES
    assert "age" not in TREE_FEATURES


def test_monotone_constraints_match_theory():
    m = dict(zip(TREE_FEATURES, _monotone(TREE_FEATURES)))
    assert m["lag_target_share"] == 1
    assert m["lag_sum_receptions"] == 1
    assert m["lag_rb_carry_share"] == 1
    assert m["lag_sum_carries"] == 1
    assert m.get("new_oc", 0) == 0
    assert m.get("pos_QB", 0) == 0


def test_lightgbm_optional_import_message():
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        from ppr_engine.linear_vs_tree import _require_lightgbm

        with pytest.raises(SystemExit, match="optional extra"):
            _require_lightgbm()
