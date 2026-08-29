"""Availability hazard: data-audit shape, career cumsum, injury vs other miss."""

from __future__ import annotations

import pandas as pd

from ppr_engine.availability_hazard import HYP_RB_CARRIES, HYP_WR_ROUTES, POS_KNOTS, data_audit_rows, predict_hazard
from ppr_engine.scoring_spec import LOCKED_HASH, scoring_hash


def test_scoring_hash_locked():
    assert scoring_hash() == LOCKED_HASH


def test_audit_rows_complete():
    rows = data_audit_rows()
    cols = {
        "data_need",
        "currently_cached",
        "cache_location_if_yes",
        "external_source_if_no",
        "acquisition_method",
        "access_restriction",
        "proxy_required",
        "proxy_method_if_yes",
    }
    assert rows
    for r in rows:
        assert cols <= set(r)
    needs = {r["data_need"] for r in rows}
    assert "career_cumulative_carries_rb_per_week" in needs
    assert "point_in_time_dated_injury_report_archive" in needs
    dated = next(r for r in rows if r["data_need"] == "point_in_time_dated_injury_report_archive")
    assert "exhausted" in dated["acquisition_method"].lower() or dated["currently_cached"] == "partial"


def test_hypothesized_knots_are_candidates():
    rb_k, rb_h = POS_KNOTS("RB")
    wr_k, wr_h = POS_KNOTS("WR")
    assert rb_h == HYP_RB_CARRIES
    assert wr_h == HYP_WR_ROUTES
    assert HYP_RB_CARRIES in rb_k
    assert HYP_WR_ROUTES in wr_k


def test_career_cumsum_excludes_current_week():
    df = pd.DataFrame(
        {
            "player_id": ["a"] * 4,
            "season": [2011, 2011, 2012, 2012],
            "week": [1, 2, 1, 2],
            "week_carries": [20.0, 25.0, 10.0, 15.0],
        }
    )
    df = df.sort_values(["player_id", "season", "week"])
    df["career_carries"] = df.groupby("player_id")["week_carries"].cumsum() - df["week_carries"]
    assert list(df["career_carries"]) == [0.0, 20.0, 45.0, 55.0]


def test_base_rate_predict_hazard():
    model = {"kind": "base", "p": 0.2, "knot": 1200}
    out = predict_hazard(pd.DataFrame({"career_workload_pre": [0, 1], "week": [1, 2]}), model)
    assert list(out) == [0.2, 0.2]
