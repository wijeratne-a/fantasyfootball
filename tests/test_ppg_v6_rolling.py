from ppr_engine.ppg_v6_rolling import rolling_from_lags


def test_rolling_equal_and_games_weighted():
    out = rolling_from_lags(20.0, 10.0, 10.0, 16.0, 4.0, 16.0)
    assert out["n"] == 3
    assert abs(out["equal"] - 40.0 / 3.0) < 1e-12
    # (20*16 + 10*4 + 10*16) / (16+4+16) = 520/36
    assert abs(out["games"] - 520.0 / 36.0) < 1e-12
    # recency 0.5*20 + 0.3*10 + 0.2*10 = 15
    assert abs(out["recency"] - 15.0) < 1e-12


def test_rolling_skips_missing_and_renormalizes_recency():
    out = rolling_from_lags(12.0, None, 6.0, 15.0, None, 15.0)
    assert out["n"] == 2
    assert abs(out["equal"] - 9.0) < 1e-12
    assert abs(out["games"] - 9.0) < 1e-12
    # weights 0.5 and 0.2 → 0.5/0.7 * 12 + 0.2/0.7 * 6
    expected = (0.5 * 12.0 + 0.2 * 6.0) / 0.7
    assert abs(out["recency"] - expected) < 1e-12


def test_rolling_one_season_equals_prior():
    out = rolling_from_lags(8.5, None, None, 14.0, None, None)
    assert out["n"] == 1
    assert abs(out["equal"] - 8.5) < 1e-12
    assert abs(out["games"] - 8.5) < 1e-12
    assert abs(out["recency"] - 8.5) < 1e-12
