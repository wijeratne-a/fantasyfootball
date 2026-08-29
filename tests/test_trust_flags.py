"""P0 display-only trust flags. Does not import pick_dispatch."""

from __future__ import annotations

import pandas as pd

from ppr_engine.definitive_board import completeness_flags
from ppr_engine.live_refresh_report import classify_payload
from ppr_engine.trust_flags import attach_trust_flags, norm_team


def test_aliases_collapse_la_lar_ari_az():
    assert norm_team("LA") == norm_team("LAR") == "LAR"
    assert norm_team("AZ") == norm_team("ARI") == "ARI"
    assert norm_team("HOU") == "HOU"


def test_team_change_is_not_hardcoded_false():
    board = pd.DataFrame(
        {
            "name": ["A.J. Brown", "Stay", "AliasOnly"],
            "pos": ["WR", "WR", "RB"],
            "team": ["NE", "PHI", "LAR"],
            "player_id": ["p1", "p2", "p3"],
            "matched_history": [True, True, True],
            "short_sample": [False, False, False],
            "years_exp": [8, 8, 5],
            "e_ppg": [13.3, 10.0, 9.0],
            "e_games": [12.6, 14.0, 14.0],
            "live_status": ["", "", ""],
            "live_overlay_production": [False, False, False],
        }
    )
    hist = pd.DataFrame(
        {
            "season": [2025, 2025, 2025],
            "player_id": ["p1", "p2", "p3"],
            "team": ["PHI", "PHI", "LA"],
        }
    )
    out = attach_trust_flags(board, hist=hist, rosters=None, overrides=None)
    assert bool(out.loc[0, "team_change"]) is True
    assert bool(out.loc[1, "team_change"]) is False
    assert bool(out.loc[2, "team_change"]) is False  # LA vs LAR is not a move
    assert out["e_ppg"].tolist() == [13.3, 10.0, 9.0]


def test_adp_vs_roster_conflict():
    board = pd.DataFrame(
        {
            "name": ["Kayshon Boutte", "Same"],
            "pos": ["WR", "WR"],
            "team": ["HOU", "NE"],
            "player_id": ["b1", "b2"],
            "matched_history": [True, True],
            "short_sample": [False, False],
            "years_exp": [3, 3],
            "e_games": [10.0, 10.0],
            "live_status": ["", ""],
            "live_overlay_production": [False, False],
        }
    )
    rosters = pd.DataFrame(
        {
            "season": [2026, 2026],
            "week": [1, 1],
            "gsis_id": ["b1", "b2"],
            "team": ["NE", "NE"],
        }
    )
    out = attach_trust_flags(board, hist=None, rosters=rosters, overrides=None)
    assert bool(out.loc[0, "adp_vs_roster_conflict"]) is True
    assert bool(out.loc[1, "adp_vs_roster_conflict"]) is False


def test_short_sample_veteran_is_not_a_rookie_flag():
    board = pd.DataFrame(
        {
            "name": ["Terry McLaurin", "Love"],
            "pos": ["WR", "RB"],
            "team": ["WAS", "ARI"],
            "player_id": ["m1", ""],
            "matched_history": [True, False],
            "short_sample": [True, True],
            "years_exp": [9, pd.NA],
            "e_games": [11.0, 6.0],
            "live_status": ["", ""],
            "live_overlay_production": [False, False],
        }
    )
    out = attach_trust_flags(board, hist=None, rosters=None, overrides=None)
    assert bool(out.loc[0, "limited_history"]) is True
    assert bool(out.loc[0, "rookie_limited_history"]) is False
    assert bool(out.loc[1, "limited_history"]) is True
    assert bool(out.loc[1, "rookie_limited_history"]) is True
    flags_v = completeness_flags(out.iloc[0])
    flags_r = completeness_flags(out.iloc[1])
    assert "limited_history" in flags_v
    assert "rookie_limited_history" not in flags_v
    assert "rookie_limited_history" in flags_r


def test_overlay_label_does_not_claim_e_games_was_cut():
    board = pd.DataFrame(
        {
            "name": ["Malik Nabers"],
            "pos": ["WR"],
            "team": ["NYG"],
            "player_id": ["00-0039337"],
            "matched_history": [True],
            "short_sample": [True],
            "years_exp": [1],
            "e_games": [6.46],
            "live_status": ["pup"],
            "live_overlay_production": [False],
        }
    )
    overrides = pd.DataFrame(
        {
            "player_id": ["00-0039337"],
            "expected_games_mid": [12.0],
            "status": ["pup"],
        }
    )
    out = attach_trust_flags(board, hist=None, rosters=None, overrides=overrides)
    assert bool(out.loc[0, "overlay_applied_to_e_games"]) is False
    assert float(out.loc[0, "overlay_stated_e_games"]) == 12.0
    note = str(out.loc[0, "overlay_e_games_note"])
    assert "label only" in note
    assert "6.46" in note
    assert "production=false" in note
    assert float(out.loc[0, "e_games"]) == 6.46


def test_payload_status_splits_live_mtime_from_stale_contents():
    empty = pd.DataFrame()
    st, _through = classify_payload("injuries_2026", empty, file_missing=False)
    assert st == "fetched_empty"
    depth = pd.DataFrame({"season": [2023, 2024]})
    st, through = classify_payload("depth_charts", depth, file_missing=False)
    assert st == "stale_payload"
    assert "2024" in through
    adp = pd.DataFrame({"season": [2025, 2026]})
    st, _through = classify_payload("adp_8team_ppr", adp, file_missing=False)
    assert st == "live"
    inj = pd.DataFrame({"date_modified": ["2025-02-07"]})
    st, _through = classify_payload("injuries", inj, file_missing=False)
    assert st == "stale_payload"
