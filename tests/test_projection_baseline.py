import pandas as pd

from ppr_engine.projection_baseline import assign_cohort, shrink_prior_ppg


def test_shrink_pulls_toward_pos_mean():
    df = pd.DataFrame(
        {
            "pos": ["WR", "WR"],
            "prev_ppg": [20.0, 8.0],
            "prev_games": [16.0, 4.0],
        }
    )
    out = shrink_prior_ppg(df, {"WR": 12.0})
    assert out.iloc[0] < 20.0
    assert out.iloc[1] > 8.0
    assert abs(out.iloc[1] - 12.0) < abs(out.iloc[0] - 12.0)


def test_cohort_priority():
    df = pd.DataFrame(
        [
            {"pos": "WR", "prev_ppg": None, "career_year": 0, "new_qb": False, "short_sample": True},
            {"pos": "WR", "prev_ppg": 14.0, "career_year": 2, "new_qb": False, "year_2_or_3": True},
            {"pos": "RB", "prev_ppg": 12.0, "career_year": 5, "prev_backfield_touch_share": 0.25},
            {
                "pos": "RB",
                "prev_ppg": 16.0,
                "career_year": 6,
                "new_qb": False,
                "new_oc": False,
                "new_hc": False,
                "prev_injury_out_weeks": 0,
                "short_sample": False,
                "prev_backfield_touch_share": 0.70,
            },
        ]
    )
    c = assign_cohort(df)
    assert c.iloc[0] == "rookie"
    assert c.iloc[1] == "year2_3_wr"
    assert c.iloc[2] == "contingent_rb"
    assert c.iloc[3] == "veteran_stable"
