import pandas as pd

from ppr_engine.ppg_v4_sim import _pid_str, _v4_map, v4_variant_boards
from ppr_engine.projection_championship import frozen_cols_changed, swap_e_ppg


def test_pid_str_blank_and_nan():
    s = pd.Series(["00-1", None, "", "nan", "  "])
    out = _pid_str(s)
    assert out.iloc[0] == "00-1"
    assert out.iloc[1] == ""
    assert out.iloc[2] == ""
    assert out.iloc[3] == ""
    assert out.iloc[4] == ""


def test_v4_map_keys_season_player():
    oos = pd.DataFrame(
        {
            "season": [2024, 2025],
            "player_id": ["a", "b"],
            "pred_blend_t2": [12.5, 9.0],
        }
    )
    mp = _v4_map(oos)
    assert mp[(2024, "a")] == 12.5
    assert mp[(2025, "b")] == 9.0


def test_v4_swap_keeps_frozen_adp_and_p_elite():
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
    hist = pd.DataFrame(
        {
            "season": [2023, 2023],
            "player_id": ["a", "b"],
            "pos": ["WR", "RB"],
            "prev_ppg": [17.0, 15.0],
            "prev_games": [16.0, 15.0],
            "ppg_prior": [17.0, 15.0],
            "games_prior": [16.0, 15.0],
        }
    )
    oos = pd.DataFrame({"season": [2024], "player_id": ["a"], "pred_blend_t2": [20.0]})
    boards = v4_variant_boards(prod, hist, oos)
    swapped = boards["v4"][2024]
    assert abs(swapped.loc[0, "e_ppg"] - 20.0) < 1e-9
    assert abs(swapped.loc[1, "e_ppg"] - 16.0) < 1e-9
    assert frozen_cols_changed(board, swapped) == []
    assert abs(swapped["adp"].iloc[0] - 3.0) < 1e-12
