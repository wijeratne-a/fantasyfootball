import pandas as pd

from ppr_engine.projection_championship import frozen_cols_changed, swap_e_ppg, _decision


def _board():
    return pd.DataFrame(
        {
            "player_id": ["a", "b", "c"],
            "pos": ["WR", "WR", "RB"],
            "adp": [1.0, 12.0, 8.0],
            "p_model": [0.8, 0.4, 0.5],
            "p_market": [0.7, 0.35, 0.45],
            "mispricing": [0.1, 0.05, 0.05],
            "health_factor": [1.0, 1.0, 0.9],
            "p_plays": [0.9, 0.85, 0.8],
            "e_games": [14.0, 13.0, 12.0],
            "e_ppg": [18.0, 10.0, 16.0],
        }
    )


def test_swap_replaces_e_ppg_only():
    board = _board()
    new = pd.Series([20.0, None, 11.0], index=board.index)
    out = swap_e_ppg(board, new)
    assert abs(out.loc[0, "e_ppg"] - 20.0) < 1e-9
    assert abs(out.loc[1, "e_ppg"] - 10.0) < 1e-9  # fallback
    assert abs(out.loc[2, "e_ppg"] - 11.0) < 1e-9
    assert frozen_cols_changed(board, out) == []
    assert out["e_ppg_z"].notna().all()
    assert abs(out.loc[0, "e_points"] - 20.0 * 14.0) < 1e-6


def test_decision_requires_positive_ci():
    summary = pd.DataFrame(
        [
            {"variant": "production", "mean_reaches": 1.0, "delta_vs_production_lo": None, "delta_vs_production_hi": None},
            {
                "variant": "baseline",
                "mean_reaches": 1.1,
                "delta_vs_production_lo": -0.01,
                "delta_vs_production_hi": 0.02,
            },
            {
                "variant": "v2",
                "mean_reaches": 1.0,
                "delta_vs_production_lo": 0.01,
                "delta_vs_production_hi": 0.04,
            },
        ]
    )
    d = _decision(summary)
    assert d["v2_promoted"] is False
    assert d["promote"] is False
    assert d["v2_earned_limited_role"] is True
    assert d["baseline_earned_limited_role"] is False
    assert d["verdict"] == "LIMITED_ROLE_V2"
