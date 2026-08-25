from ppr_engine.config import PASS_TD_PTS, PASS_YD_PTS, REC_PTS, REC_TD_PTS, REC_YD_PTS, RUSH_TD_PTS, RUSH_YD_PTS
from ppr_engine.points import EP_FEATURES
from ppr_engine.ppg_v4 import REQUIRED_HASH, shrink_series
from ppr_engine.route_labels import attach_snap_proxy_aliases, relabel_map_frame
from ppr_engine.scoring import ppr_points
from ppr_engine.scoring_spec import scoring_hash
import pandas as pd


def test_scoring_hash_locked():
    assert scoring_hash() == REQUIRED_HASH == "dae0e05e986e5fe0"
    row = pd.Series(
        {
            "receptions": 1,
            "receiving_yards": 10,
            "receiving_tds": 1,
            "rushing_yards": 10,
            "rushing_tds": 1,
            "passing_yards": 25,
            "passing_tds": 1,
            "passing_interceptions": 1,
            "rushing_fumbles_lost": 1,
            "passing_2pt_conversions": 1,
        }
    )
    # 1 + 1 + 6 + 1 + 6 + 1 + 4 - 2 - 2 + 2 = 18
    assert abs(ppr_points(row) - 18.0) < 1e-9
    assert REC_PTS == 1.0
    assert REC_YD_PTS == RUSH_YD_PTS == 0.1
    assert PASS_YD_PTS == 0.04
    assert PASS_TD_PTS == 4.0
    assert REC_TD_PTS == RUSH_TD_PTS == 6.0


def test_snap_proxy_aliases_do_not_drop_production_names():
    df = pd.DataFrame(
        {
            "route_participation": [0.8],
            "tprr": [0.2],
            "yprr": [1.5],
            "route_rate_per_dropback": [0.1],
            "team_dropbacks": [600.0],
            "offense_snap_pct": [0.8],
        }
    )
    out = attach_snap_proxy_aliases(df)
    assert "route_participation" in out.columns
    assert "snap_proxy_route_participation" in out.columns
    assert float(out["snap_proxy_route_participation"].iloc[0]) == 0.8
    assert bool(out["route_participation_is_true_route"].iloc[0]) is False
    assert bool(out["snap_proxy_tprr_is_true_route"].iloc[0]) is False
    mp = relabel_map_frame()
    assert set(mp["old_name"]) >= {"route_participation", "tprr", "yprr", "routes", "route_rate_per_dropback"}
    assert "prev_route_participation" in EP_FEATURES["WR"]
    assert "prev_route_participation" in EP_FEATURES["TE"]


def test_shrinkage_formula():
    rate = pd.Series([0.2, None], dtype=float)
    n = pd.Series([10.0, 0.0])
    mu = pd.Series([0.1, 0.1])
    out = shrink_series(rate, n, mu, k=10)
    assert abs(float(out.iloc[0]) - (10 * 0.2 + 10 * 0.1) / 20) < 1e-12
    assert abs(float(out.iloc[1]) - 0.1) < 1e-12
