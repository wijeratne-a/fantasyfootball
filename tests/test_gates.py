import math

import pandas as pd
import pytest

from ppr_engine.adp_snapshots import StaleAdpError, assert_adp_fresh, content_hash
from ppr_engine.config import WR2_BEFORE_RB3_ROUNDS
from ppr_engine.draft_score import empty_roster
from ppr_engine.draft_sim import _allowed
from ppr_engine.pick_dispatch import (
    PickContextError,
    _in_window,
    _reach_ok,
    assert_pick_context,
    dispatch_pick,
    format_card,
    remaining_after_taken,
)
from ppr_engine.slot_policy import policy_version


def test_wr2_before_rb3_blocks_third_rb():
    roster = empty_roster()
    roster["RB"] = 2
    roster["WR"] = 1
    rules = {"wr2_before_rb3": WR2_BEFORE_RB3_ROUNDS}
    assert _allowed({"pos": "RB", "adp": 40}, roster, 5, rules, 40) is False
    assert _allowed({"pos": "WR", "adp": 40}, roster, 5, rules, 40) is True


def test_reach_window():
    profile = {"REACH_MISPRICING": 0.15}
    assert _in_window({"adp": 17.0}, 17, 3, profile, {}) is True
    assert _in_window({"adp": 40.0}, 17, 3, profile, {}) is False
    ok, _ = _reach_ok({"adp": 17.0, "mispricing": 0.0, "p_model": 0.5}, 17, 3, profile, {}, {})
    assert ok is True
    ok, why = _reach_ok({"adp": 40.0, "mispricing": 0.0, "p_model": 0.5}, 17, 3, profile, {}, {})
    assert ok is False
    assert "mispricing" in why


def test_wrong_slot_and_league_fail(monkeypatch):
    monkeypatch.setattr(
        "ppr_engine.pick_dispatch.load_board_meta",
        lambda: {"n_teams": 8, "slot_policy_version": policy_version()},
    )
    with pytest.raises(PickContextError):
        assert_pick_context(9, 8)
    with pytest.raises(PickContextError):
        assert_pick_context(1, 10)
    assert assert_pick_context(1, 8)["n_teams"] == 8


def test_queue_hash_consistency():
    q = pd.DataFrame([{"name": "Bijan Robinson", "pos": "RB", "adp": 1.7}])
    assert content_hash(q) == content_hash(q.copy())
    other = q.copy()
    other.loc[0, "adp"] = 2.0
    assert content_hash(q) != content_hash(other)


def test_stale_pick_fails_without_override(monkeypatch):
    monkeypatch.setattr(
        "ppr_engine.adp_snapshots.freshness_state",
        lambda *a, **k: {"block": True, "reason": "ADP older than block threshold", "age_hours": 80},
    )
    with pytest.raises(StaleAdpError):
        assert_adp_fresh(8, allow_stale=False)
    assert assert_adp_fresh(8, allow_stale=True)["block"] is True


def _players():
    return [
        {
            "name": "Alpha RB",
            "pos": "RB",
            "adp": 1.5,
            "p_model": 0.90,
            "p_market": 0.80,
            "mispricing": 0.10,
            "e_ppg": 22.0,
            "health_factor": 1.0,
            "player_id": "a",
            "team": "ATL",
            "draft_score": 1.2,
            "matched_history": True,
            "prev_target_share": 0.2,
        },
        {
            "name": "Beta WR",
            "pos": "WR",
            "adp": 2.1,
            "p_model": 0.85,
            "p_market": 0.75,
            "mispricing": 0.10,
            "e_ppg": 18.0,
            "health_factor": 1.0,
            "player_id": "b",
            "team": "DAL",
            "draft_score": 1.1,
            "matched_history": True,
            "prev_target_share": 0.25,
        },
        {
            "name": "Gamma RB",
            "pos": "RB",
            "adp": 3.4,
            "p_model": 0.70,
            "p_market": 0.65,
            "mispricing": 0.05,
            "e_ppg": 16.0,
            "health_factor": 1.0,
            "player_id": "c",
            "team": "DET",
            "draft_score": 0.9,
            "matched_history": True,
            "prev_target_share": 0.15,
        },
        {
            "name": "Delta WR",
            "pos": "WR",
            "adp": 4.2,
            "p_model": 0.65,
            "p_market": 0.60,
            "mispricing": 0.05,
            "e_ppg": 15.0,
            "health_factor": 1.0,
            "player_id": "d",
            "team": "PHI",
            "draft_score": 0.8,
            "matched_history": True,
            "prev_target_share": 0.18,
        },
        {
            "name": "Epsilon TE",
            "pos": "TE",
            "adp": 5.1,
            "p_model": 0.60,
            "p_market": 0.55,
            "mispricing": 0.05,
            "e_ppg": 12.0,
            "health_factor": 1.0,
            "player_id": "e",
            "team": "BAL",
            "draft_score": 0.7,
            "matched_history": True,
            "prev_target_share": 0.22,
        },
        {
            "name": "Zeta WR",
            "pos": "WR",
            "adp": 6.0,
            "p_model": 0.55,
            "p_market": 0.50,
            "mispricing": 0.05,
            "e_ppg": 14.0,
            "health_factor": 1.0,
            "player_id": "f",
            "team": "CIN",
            "draft_score": 0.6,
            "matched_history": True,
            "prev_target_share": 0.16,
        },
    ]


def test_drafted_primary_recomputes(monkeypatch):
    monkeypatch.setattr(
        "ppr_engine.adp_snapshots.freshness_state",
        lambda *a, **k: {"block": False, "warn": False, "age_hours": 1, "ok": True},
    )
    players = _players()
    card1 = dispatch_pick(players, slot=1, overall=1, roster=empty_roster())
    assert card1["take"]
    rest = remaining_after_taken(players, [card1["take"]])
    assert all(p["name"] != card1["take"] for p in rest)
    card2 = dispatch_pick(rest, slot=1, overall=1, roster=empty_roster())
    assert card2["take"]
    assert card2["take"] != card1["take"]
    assert len(card2.get("fallback_players") or []) >= 3


def test_format_card_ignores_nan_live_status():
    text = format_card(
        {
            "overall_pick": 1,
            "slot": 1,
            "round": 1,
            "recommendation_type": "ENGINE",
            "take": "Bijan Robinson",
            "take_pos": "RB",
            "take_adp": 1.7,
            "max_adp_reach": 9,
            "slot_policy_version": "x",
            "next_overall": 16,
            "gone_engine": False,
            "engine_name": "Bijan Robinson",
            "gone_adp": False,
            "adp_name": "Bijan Robinson",
            "why": ["consensus"],
            "blocked": [],
            "family": "engine",
            "roster_rb": 0,
            "roster_wr": 0,
            "roster_te": 0,
            "roster_qb": 0,
            "take_live_status": float("nan"),
            "take_live_avail": float("nan"),
            "take_live_role": float("nan"),
            "take_live_review_required": False,
        }
    )
    assert "ANNOTATION" not in text
    assert "live status nan" not in text
    assert math.isnan(float("nan"))


def test_readiness_gate_wrong_league(monkeypatch):
    from ppr_engine.draft_readiness import readiness_gate

    monkeypatch.setattr(
        "ppr_engine.adp_snapshots.freshness_state",
        lambda *a, **k: {"block": False, "warn": False, "reason": "ADP fresh", "age_hours": 1},
    )
    monkeypatch.setattr("ppr_engine.slot_policy.validate_slot_policy", lambda: [])
    monkeypatch.setattr(
        "ppr_engine.pick_dispatch.load_board_meta",
        lambda: {"n_teams": 8, "slot_policy_version": policy_version()},
    )
    monkeypatch.setattr("ppr_engine.adp_snapshots.latest_snapshot_meta", lambda *a, **k: {})
    issues = readiness_gate(slot=1, n_teams=10, board=pd.DataFrame())
    assert any(i["id"] == "league_slot_mismatch" and i["severity"] == "blocking" for i in issues)
