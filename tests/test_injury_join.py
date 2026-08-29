"""Injury-week join: no listing on a covered season is 0 Out weeks, not unknown."""

from __future__ import annotations

import pandas as pd

from ppr_engine.features import _fillna_injury_weeks_covered_seasons, _injury_season


def test_practice_only_rows_are_absent_from_injury_agg():
    inj = pd.DataFrame(
        {
            "season": [2025, 2025],
            "gsis_id": ["00-aaa", "00-aaa"],
            "week": [13, 15],
            "report_status": [None, None],
            "game_type": ["REG", "REG"],
        }
    )
    agg = _injury_season(inj)
    assert agg.empty or "00-aaa" not in set(agg["player_id"].astype(str))


def test_questionable_never_out_is_explicit_zero():
    inj = pd.DataFrame(
        {
            "season": [2025],
            "gsis_id": ["00-bbb"],
            "week": [4],
            "report_status": ["Questionable"],
            "game_type": ["REG"],
        }
    )
    agg = _injury_season(inj)
    row = agg[agg.player_id.astype(str).eq("00-bbb")].iloc[0]
    assert float(row["injury_out_weeks"]) == 0.0
    assert float(row["injury_any_weeks"]) == 1.0


def test_covered_season_fillna_zero_not_unk():
    seasons = pd.DataFrame(
        {
            "season": [2025, 2025, 2008],
            "player_id": ["healthy", "hurt", "pre_feed"],
            "injury_out_weeks": [pd.NA, 4.0, pd.NA],
            "injury_any_weeks": [pd.NA, 4.0, pd.NA],
        }
    )
    agg = pd.DataFrame({"season": [2025], "player_id": ["hurt"], "injury_out_weeks": [4.0], "injury_any_weeks": [4.0]})
    out = _fillna_injury_weeks_covered_seasons(seasons, agg)
    healthy = out[out.player_id.eq("healthy")].iloc[0]
    hurt = out[out.player_id.eq("hurt")].iloc[0]
    pre = out[out.player_id.eq("pre_feed")].iloc[0]
    assert float(healthy["injury_out_weeks"]) == 0.0
    assert float(healthy["injury_any_weeks"]) == 0.0
    assert float(hurt["injury_out_weeks"]) == 4.0
    assert pd.isna(pre["injury_out_weeks"])
