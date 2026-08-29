"""Draft simulation engine: independent of live UI, fail-closed authorization."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from ppr_engine.config import DRAFT_ROUNDS, LEAGUE_TEAMS, ROSTER
from ppr_engine.foundations.simulations import (
    SimulationRejected,
    build_simulation,
    load_league_config,
    simulate_draft,
    snake_picks,
)
from ppr_engine.scoring_spec import LOCKED_HASH, scoring_hash


def _pool():
    rows = []
    i = 0
    for pos, n, val0 in (
        ("QB", 24, 280),
        ("RB", 48, 260),
        ("WR", 48, 250),
        ("TE", 24, 180),
        ("K", 12, 90),
        ("DEF", 12, 85),
    ):
        for j in range(n):
            i += 1
            rows.append(
                {
                    "player_id": f"{pos}{j}",
                    "pos": pos,
                    "adp": float(i),
                    "fixture_value": float(val0 - j * 8),
                    "p10": 1.0,
                    "p90": 999.0,
                    "fse_e_ppg": 99.0,
                    "fse_label": "display-only",
                }
            )
    return rows


def test_league_yaml_and_scoring_lock_untouched():
    cfg = load_league_config()
    assert cfg["n_teams"] == 6
    assert cfg["n_rounds"] == 26
    assert cfg["starters"]["QB"] == 2
    assert cfg["effective_bench"] == 10
    assert cfg["requested_bench"] == 14
    assert cfg["scoring_lock_id"] == "ppr_8team_v1"
    assert cfg["scoring_lock_hash"] == "dae0e05e986e5fe0"
    assert scoring_hash() == LOCKED_HASH
    assert LEAGUE_TEAMS == 8
    assert DRAFT_ROUNDS == 15
    assert ROSTER["QB"] == 1
    assert len(snake_picks(6, 26)) == 156


def test_rejects_ridge_board_for_recommended_strategy():
    with pytest.raises(SimulationRejected, match="unauthorized"):
        simulate_draft(
            _pool(),
            load_league_config(),
            board_meta={"forecast_identity": "ridge_x_bins"},
            fixture_only=False,
            adp_fetched_at="2026-08-28T00:00:00Z",
            as_of=datetime(2026, 8, 28, 1, tzinfo=timezone.utc),
            n_sims=1,
        )


def test_fixture_only_allows_synthetic_pool_and_strips_fse():
    cfg = load_league_config()
    result = simulate_draft(
        _pool(),
        cfg,
        fixture_only=True,
        n_sims=3,
        seed=7,
        our_slot=1,
        policy_field="mixed_field",
        adp_fetched_at="2020-01-01T00:00:00Z",
        as_of=datetime(2026, 8, 28, tzinfo=timezone.utc),
        board_meta={"forecast_identity": "simulation_fixture_only"},
    )
    assert result.latency_ms >= 0
    assert result.n_sims == 3
    assert "display-only" in result.fse_labels
    assert result.adp["status"] == "stale_over_72h"
    assert result.recommended_strategy_allowed is False
    # P10/P90 must not become the ranking value (fixture_value ranks QBs high).
    firsts = result.picks[result.picks["overall"] == 1]
    assert not firsts.empty
    built = build_simulation(_pool(), fixture_only=True, n_sims=1, seed=1)
    assert built["summary"]["used_p10_p90_as_outcomes"] is False
    assert built["summary"]["fse_numeric_perturbation"] is False


def test_all_opponent_policies_run():
    cfg = load_league_config()
    pool = _pool()
    for pol in ("adp_with_roster_need", "value_with_roster_need", "mixed_field"):
        r = simulate_draft(pool, cfg, policy_field=pol, fixture_only=True, n_sims=1, seed=3)
        assert len(r.picks) == 156
        assert set(r.picks["slot"].unique()) == {1, 2, 3, 4, 5, 6}
    replay = [{"slot": (i % 6) + 1, "player_id": p["player_id"]} for i, p in enumerate(pool[:156])]
    r = simulate_draft(
        pool,
        cfg,
        policy_field="historical_replay_fixture",
        replay=replay,
        fixture_only=True,
        n_sims=1,
        seed=1,
    )
    assert r.n_sims == 1
    assert not r.standings.empty


def test_stale_adp_blocks_non_fixture():
    with pytest.raises(SimulationRejected, match="ADP"):
        simulate_draft(
            _pool(),
            load_league_config(),
            fixture_only=False,
            board_meta={"forecast_identity": "prior_ppg_x_bins"},
            adp_fetched_at="2026-01-01T00:00:00Z",
            as_of=datetime(2026, 8, 28, tzinfo=timezone.utc),
            n_sims=1,
        )
