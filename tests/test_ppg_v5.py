import pandas as pd

from ppr_engine.config import (
    INT_PTS,
    PASS_TD_PTS,
    PASS_YD_PTS,
    REC_PTS,
    REC_TD_PTS,
    REC_YD_PTS,
    RUSH_TD_PTS,
    RUSH_YD_PTS,
    TWO_PT_PTS,
)
from ppr_engine.ppg_v4 import REQUIRED_HASH
from ppr_engine.ppg_v5 import (
    AIR_YARDS_COLS,
    XFP_COMPONENT_WEIGHTS,
    is_nfl_gsis,
    league_xfp_from_components,
)
from ppr_engine.ppg_v5_sim import v5_variant_boards
from ppr_engine.projection_championship import frozen_cols_changed
from ppr_engine.scoring_spec import scoring_hash


def test_scoring_hash_locked():
    assert scoring_hash() == REQUIRED_HASH == "dae0e05e986e5fe0"


def test_xfp_components_match_league_weights_and_exclude_air_yards():
    weights = dict(XFP_COMPONENT_WEIGHTS)
    assert weights["receptions_exp"] == REC_PTS == 1.0
    assert weights["rec_yards_gained_exp"] == REC_YD_PTS == 0.1
    assert weights["rec_touchdown_exp"] == REC_TD_PTS == 6.0
    assert weights["rush_yards_gained_exp"] == RUSH_YD_PTS == 0.1
    assert weights["rush_touchdown_exp"] == RUSH_TD_PTS == 6.0
    assert weights["pass_yards_gained_exp"] == PASS_YD_PTS == 0.04
    assert weights["pass_touchdown_exp"] == PASS_TD_PTS == 4.0
    assert weights["pass_interception_exp"] == INT_PTS
    assert weights["pass_two_point_conv_exp"] == TWO_PT_PTS == 2.0
    assert "pass_air_yards" not in weights
    assert "rec_air_yards" not in weights
    assert "pass_completions_exp" not in weights
    assert AIR_YARDS_COLS == ("pass_air_yards", "rec_air_yards")

    row = pd.DataFrame(
        {
            "receptions_exp": [1.0],
            "rec_yards_gained_exp": [10.0],
            "rec_touchdown_exp": [1.0],
            "rush_yards_gained_exp": [10.0],
            "rush_touchdown_exp": [1.0],
            "pass_yards_gained_exp": [25.0],
            "pass_touchdown_exp": [1.0],
            "pass_interception_exp": [1.0],
            "pass_two_point_conv_exp": [1.0],
            "rec_two_point_conv_exp": [0.0],
            "rush_two_point_conv_exp": [0.0],
            "pass_air_yards": [999.0],
            "rec_air_yards": [999.0],
            "pass_completions_exp": [50.0],
        }
    )
    # 1 + 1 + 6 + 1 + 6 + 1 + 4 - 2 + 2 = 20; air yards / completions must not add
    assert abs(float(league_xfp_from_components(row).iloc[0]) - 20.0) < 1e-9


def test_nfl_gsis_vs_cfbd_ids():
    assert is_nfl_gsis("00-0036261")
    assert not is_nfl_gsis("MEN516487")
    assert not is_nfl_gsis("")
    assert not is_nfl_gsis(None)


def test_v5_swap_keeps_frozen_adp_and_p_elite():
    board = pd.DataFrame(
        {
            "player_id": ["a", "b"],
            "pos": ["WR", "RB"],
            "adp": [3.0, 8.0],
            "p_elite": [0.8, 0.4],
            "p_model": [0.8, 0.4],
            "p_market": [0.7, 0.35],
            "mispricing": [0.1, 0.05],
            "health_factor": [1.0, 1.0],
            "p_plays": [0.9, 0.85],
            "e_games": [14.0, 13.0],
            "e_ppg": [18.0, 16.0],
        }
    )
    prod = {2024: board}
    hist = pd.DataFrame({"season": [2023], "player_id": ["a"], "pos": ["WR"]})
    oos = pd.DataFrame(
        {
            "season": [2024, 2024],
            "player_id": ["a", "b"],
            "pred_blend_t2": [20.0, 15.0],
            "pred_blend_v5": [21.0, 14.0],
        }
    )
    boards = v5_variant_boards(prod, hist, oos)
    swapped = boards["v5"][2024]
    assert abs(swapped.loc[0, "e_ppg"] - 21.0) < 1e-9
    assert abs(swapped.loc[1, "e_ppg"] - 14.0) < 1e-9
    assert frozen_cols_changed(board, swapped) == []
    assert abs(swapped["adp"].iloc[0] - 3.0) < 1e-12
    assert abs(boards["v4"][2024].loc[0, "e_ppg"] - 20.0) < 1e-9
