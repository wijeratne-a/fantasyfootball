from ppr_engine.live_status import live_pick_action
from ppr_engine.pick_dispatch import _recommendation_type, info_confidence


def test_recommendation_types():
    assert _recommendation_type("CONSENSUS", "engine", "NONE", {"adp": 1.7}, 1, False) == "ENGINE"
    assert _recommendation_type("ENGINE_OVERRIDE", "hybrid", "NONE", {"adp": 20}, 17, False) == "HYBRID_OVERRIDE"
    assert _recommendation_type("FOLLOW_ADP", "hybrid", "NONE", {"adp": 16}, 17, False) == "ADP"
    assert _recommendation_type("ENGINE_OVERRIDE", "engine", "BLOCKED", {"adp": 21, "live_status": "pup"}, 17, False) == "BLOCKED"
    assert _recommendation_type("ENGINE_OVERRIDE", "engine", "ADP_ONLY", {"adp": 30}, 17, False) == "MANUAL_REVIEW"
    assert _recommendation_type("CONSENSUS", "engine", "NONE", {"adp": 1.7}, 1, True) == "MANUAL_REVIEW"


def test_low_info_confidence():
    p = {"name": "Jeremiyah Love", "pos": "RB", "adp": None, "player_id": None, "team": ""}
    assert info_confidence(p) == "low"
    complete = {
        "name": "Bijan Robinson",
        "pos": "RB",
        "adp": 1.7,
        "player_id": "x",
        "team": "ATL",
        "health_factor": 1.0,
        "prev_target_share": 0.2,
        "matched_history": True,
    }
    assert info_confidence(complete) == "high"


def test_live_actions_match_protocol():
    assert live_pick_action("out", "draft-ready", "manual_decision_required") == "BLOCKED"
    assert live_pick_action("ir", "draft-ready", "manual_decision_required") == "BLOCKED"
    assert live_pick_action("questionable", "draft-ready", "manual_decision_required") == "ADP_ONLY"
    assert live_pick_action("haircut", "needs_review", "annotation_only") == "ANNOTATION"
