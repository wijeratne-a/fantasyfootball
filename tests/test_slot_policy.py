from ppr_engine.config import follow_for_slot, profile_for_slot
from ppr_engine.slot_policy import load_slot_policy, policy_version, r16_for_slot, validate_slot_policy


def test_all_slots_have_one_follow_mode():
    pol = load_slot_policy()
    assert set(pol["slots"]) == set(range(1, 9))
    expected = {1: "engine", 2: "hybrid", 3: "hybrid", 4: "adp", 5: "engine", 6: "hybrid", 7: "adp", 8: "adp"}
    for s, mode in expected.items():
        assert follow_for_slot(s) == mode
        assert pol["slots"][s]["follow_mode"] == mode


def test_slot6_te_prefer_and_conflict():
    rec = load_slot_policy()["slots"][6]
    assert rec["policy_conflict"] is True
    assert rec["follow_mode"] == "hybrid"
    r16 = r16_for_slot(6)
    assert r16["te_early"] == "prefer"
    assert r16["te_allow_reach"] is False
    assert profile_for_slot(6)["r16"]["te_early"] == "prefer"


def test_policy_version_stable():
    v1 = policy_version()
    v2 = policy_version()
    assert v1 == v2
    assert len(v1) == 16


def test_validate_acknowledges_slot6_conflict():
    errs = validate_slot_policy()
    assert errs == []
