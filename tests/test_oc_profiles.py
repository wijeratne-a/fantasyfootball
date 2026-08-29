"""Traveling OC profiles: personnel parse, identity travels across teams."""

from __future__ import annotations

import pandas as pd

from ppr_engine.oc_profiles import parse_personnel, traveling_prior
from ppr_engine.scoring_spec import LOCKED_HASH, scoring_hash


def test_scoring_hash_locked():
    assert scoring_hash() == LOCKED_HASH


def test_parse_personnel_11_12_13():
    assert parse_personnel("1 RB, 1 TE, 3 WR") == "11"
    assert parse_personnel("1 RB, 2 TE, 2 WR") == "12"
    assert parse_personnel("1 RB, 3 TE, 1 WR") == "13"
    assert parse_personnel("2 RB, 1 TE, 2 WR") is None
    assert parse_personnel(None) is None


def test_profile_travels_across_teams_and_does_not_reset():
    hist = pd.DataFrame(
        {
            "playcaller_key": ["alice", "alice", "bob"],
            "season": [2018, 2019, 2019],
            "team": ["AAA", "AAA", "BBB"],
            "nspr": [0.72, 0.70, 0.48],
            "n_plays": [900.0, 850.0, 800.0],
        }
    )
    # Alice moves to BBB in 2020. Her prior must come from AAA 2018–19, not BBB's 2019 OC (Bob).
    alice_at_bbb = traveling_prior(hist, "alice", 2020, "nspr", league_mu=0.55, k=1.0)
    bob_stays = traveling_prior(hist, "bob", 2020, "nspr", league_mu=0.55, k=1.0)
    first_timer = traveling_prior(hist, "carol", 2020, "nspr", league_mu=0.55, k=8.0)
    assert alice_at_bbb > 0.64
    assert bob_stays < 0.55
    assert abs(first_timer - 0.55) < 1e-9


def test_first_year_playcaller_is_league_prior():
    hist = pd.DataFrame(
        {
            "playcaller_key": ["vet"],
            "season": [2018],
            "team": ["ZZZ"],
            "nspr": [0.80],
            "n_plays": [10.0],
        }
    )
    p = traveling_prior(hist, "rookie_oc", 2019, "nspr", league_mu=0.56)
    assert abs(p - 0.56) < 1e-12
