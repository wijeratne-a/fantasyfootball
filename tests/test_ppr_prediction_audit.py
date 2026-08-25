from ppr_engine.config import PASS_TD_PTS, PASS_YD_PTS, REC_PTS, REC_TD_PTS, REC_YD_PTS
from ppr_engine.ppr_prediction_audit import component_points
from ppr_engine.scoring_spec import scoring_hash
import pandas as pd


def test_scoring_matches_full_ppr():
    assert REC_PTS == 1.0
    assert REC_YD_PTS == 0.1
    assert PASS_YD_PTS == 0.04
    assert PASS_TD_PTS == 4.0
    assert REC_TD_PTS == 6.0
    assert scoring_hash() == "dae0e05e986e5fe0"


def test_component_points_reception_heavy():
    df = pd.DataFrame(
        {
            "sum_receptions": [10.0],
            "sum_receiving_yards": [100.0],
            "sum_receiving_tds": [1.0],
            "sum_rushing_yards": [0.0],
            "sum_rushing_tds": [0.0],
            "sum_passing_yards": [0.0],
            "sum_passing_tds": [0.0],
            "sum_interceptions": [0.0],
            "sum_rushing_fumbles_lost": [0.0],
            "sum_receiving_fumbles_lost": [0.0],
            "sum_sack_fumbles_lost": [0.0],
            "sum_passing_2pt_conversions": [0.0],
            "sum_rushing_2pt_conversions": [0.0],
            "sum_receiving_2pt_conversions": [0.0],
        }
    )
    c = component_points(df)
    assert abs(float(c["comp_sum"].iloc[0]) - 26.0) < 1e-9
