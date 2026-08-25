from ppr_engine.scoring_spec import scoring_hash, scoring_spec
from ppr_engine.projection_v2 import MODEL_VERSION, V2_FEATURES, _metrics
import pandas as pd


def test_scoring_hash_stable():
    a = scoring_hash()
    b = scoring_hash(scoring_spec())
    assert a == b
    assert len(a) == 16


def test_v2_does_not_reuse_spec_a_name():
    assert MODEL_VERSION.startswith("projection_v2_")
    assert "prev_route_participation" in V2_FEATURES["WR"]


def test_metrics_helper():
    y = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
    p = pd.Series([11.0, 18.0, 33.0, 39.0, 52.0, 58.0, 71.0, 79.0])
    m = _metrics(y, p)
    assert m["n"] == 8
    assert m["mae"] is not None
    assert m["spearman"] > 0.9
