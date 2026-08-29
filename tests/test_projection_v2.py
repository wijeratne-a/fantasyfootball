from ppr_engine.scoring_spec import scoring_hash, scoring_spec
from ppr_engine.projection_v2 import MODEL_VERSION, V2_FEATURES, _metrics, attach_prior_volume, team_opportunity_budgets
from ppr_engine.pbp_features import attach_rb_volume_shares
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


def test_rb_carry_share_sums_to_one_among_rbs():
    df = pd.DataFrame(
        {
            "season": [2025, 2025, 2025, 2025],
            "team": ["X", "X", "X", "X"],
            "pos": ["RB", "RB", "WR", "RB"],
            "sum_carries": [80.0, 20.0, 5.0, 0.0],
            "sum_targets": [10.0, 30.0, 80.0, 0.0],
        }
    )
    out = attach_rb_volume_shares(df)
    rb = out[out.pos == "RB"]
    assert abs(float(rb["rb_carry_share"].sum()) - 1.0) < 1e-12
    assert pd.isna(out.loc[out.pos == "WR", "rb_carry_share"]).all()


def test_team_opportunity_budgets_does_not_zero_fill_missing_rb_share():
    board = pd.DataFrame(
        {
            "pos": ["RB", "WR"],
            "team": ["NYJ", "NYJ"],
            "player_id": ["a", "b"],
            "target_share_prior": [0.05, 0.20],
        }
    )
    budgets = team_opportunity_budgets(board)
    row = budgets.iloc[0]
    assert bool(row["rb_touch_column_missing"]) is True
    assert pd.isna(row["implied_rb_touch_share_sum"])
    assert pd.isna(row["implied_rb_carry_share_sum"])


def test_team_opportunity_budgets_joins_hist_rb_carry_share():
    board = pd.DataFrame(
        {
            "pos": ["RB", "RB", "WR"],
            "team": ["KC", "KC", "KC"],
            "player_id": ["r1", "r2", "w1"],
            "target_share_prior": [0.08, 0.04, 0.22],
        }
    )
    hist = pd.DataFrame(
        {
            "season": [2025, 2025, 2025, 2025],
            "pos": ["RB", "RB", "RB", "WR"],
            "team": ["KC", "KC", "KC", "KC"],
            "player_id": ["r1", "r2", "r3", "w1"],
            "target_share": [0.08, 0.04, 0.02, 0.22],
            "backfield_touch_share": [0.22, 0.10, 0.08, 0.12],
            "sum_carries": [200.0, 80.0, 40.0, 0.0],
            "sum_targets": [40.0, 20.0, 10.0, 90.0],
        }
    )
    budgets = team_opportunity_budgets(board, hist=hist, prior_season=2025)
    row = budgets.iloc[0]
    assert bool(row["rb_touch_column_missing"]) is False
    assert row["implied_rb_touch_share_sum"] > 0
    # Joined shares are vs the full 2025 KC backfield, not renormalized on the ADP board.
    assert abs(float(row["implied_rb_carry_share_sum"]) - 280.0 / 320.0) < 1e-9
    assert abs(float(row["board_rb_carry_coverage"]) - 280.0 / 320.0) < 1e-9


def test_attach_prior_volume_name_joins_older_season_when_n_minus_1_missing():
    """Injured vet with 2024 history and no 2025 row: name-join, do not fabricate 2025 share."""
    board = pd.DataFrame(
        {
            "name": ["Jonathon Brooks"],
            "pos": ["RB"],
            "player_id": [""],
            "team": ["CAR"],
        }
    )
    hist = pd.DataFrame(
        {
            "season": [2024, 2025],
            "player_name": ["Jonathon Brooks", "Other Back"],
            "player_id": ["brooks-2024", "other-2025"],
            "pos": ["RB", "RB"],
            "team": ["CAR", "CAR"],
            "target_share": [0.03, 0.10],
            "backfield_touch_share": [0.04, 0.40],
            "sum_carries": [9.0, 200.0],
            "sum_targets": [6.0, 40.0],
        }
    )
    out = attach_prior_volume(board, hist, prior_season=2025)
    assert float(out["hist_sum_carries"].iloc[0]) == 9.0
    assert out["player_id"].iloc[0] == "brooks-2024"
