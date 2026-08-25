import pandas as pd

from ppr_engine.live_status import (
    apply_live_status,
    classify_live_effect,
    live_pick_action,
)


def _board():
    return pd.DataFrame(
        [
            {
                "name": "Christian McCaffrey",
                "pos": "RB",
                "player_id": "00-0033280",
                "adp": 6.2,
                "health_factor": 0.86,
                "ppg_prior": 24.0,
            },
            {
                "name": "Chris Olave",
                "pos": "WR",
                "player_id": "00-0037239",
                "adp": 21.4,
                "health_factor": 0.84,
                "ppg_prior": 15.0,
            },
            {
                "name": "Malik Nabers",
                "pos": "WR",
                "player_id": "00-0039337",
                "adp": 29.5,
                "health_factor": 0.35,
                "ppg_prior": 16.0,
            },
        ]
    )


def _overrides():
    return pd.DataFrame(
        [
            {
                "season": 2026,
                "player_id": "00-0033280",
                "name": "Christian McCaffrey",
                "team": "SF",
                "position": "RB",
                "status": "haircut",
                "availability_class": "injury",
                "health_mult": 1.0,
                "role_mult": 1.0,
                "confidence": 0.3,
                "source_type": "beat",
                "source_url": "https://example.test/cmc",
                "source_published_at": "2026-08-17",
                "as_of": "2026-08-21",
                "expires_at": "2026-09-01",
                "analyst_note": "camp tightness",
                "review_status": "needs_review",
            },
            {
                "season": 2026,
                "player_id": "00-0037239",
                "name": "Chris Olave",
                "team": "NO",
                "position": "WR",
                "status": "questionable",
                "availability_class": "injury",
                "health_mult": 0.70,
                "role_mult": 1.0,
                "confidence": 0.7,
                "source_type": "reputable_outlet",
                "source_url": "https://example.test/olave",
                "source_published_at": "2026-08-17",
                "as_of": "2026-08-21",
                "expires_at": "2026-09-15",
                "analyst_note": "medical",
                "review_status": "draft-ready",
            },
            {
                "season": 2026,
                "player_id": "00-0039337",
                "name": "Malik Nabers",
                "team": "NYG",
                "position": "WR",
                "status": "pup",
                "availability_class": "pup",
                "health_mult": 0.80,
                "role_mult": 0.95,
                "confidence": 0.75,
                "source_type": "reputable_outlet",
                "source_url": "https://example.test/nabers",
                "source_published_at": "2026-08-01",
                "as_of": "2026-08-21",
                "expires_at": "2026-09-15",
                "analyst_note": "PUP",
                "review_status": "draft-ready",
            },
        ]
    )


def test_needs_review_appears_on_board():
    out = apply_live_status(_board(), overrides=_overrides(), season=2026, production=False, policy="off")
    cmc = out[out["name"] == "Christian McCaffrey"].iloc[0]
    assert cmc["live_status"] == "haircut"
    assert cmc["live_effect"] == "annotation_only"
    assert bool(cmc["manual_review_required"])
    assert abs(float(cmc["score_health_factor"]) - 0.86) < 1e-9


def test_annotation_does_not_change_draftscore_health():
    out = apply_live_status(_board(), overrides=_overrides(), season=2026, production=False, policy="off")
    olave = out[out["name"] == "Chris Olave"].iloc[0]
    assert float(olave["live_availability_mult"]) == 0.70
    assert abs(float(olave["score_health_factor"]) - 0.84) < 1e-9
    assert abs(float(olave["health_factor"]) - 0.84) < 1e-9


def test_official_pup_is_blocked_action():
    assert live_pick_action("pup", "draft-ready", "manual_decision_required") == "BLOCKED"
    assert live_pick_action("questionable", "draft-ready", "manual_decision_required") == "ADP_ONLY"
    assert live_pick_action("haircut", "needs_review", "annotation_only") == "ANNOTATION"


def test_expired_overlay_hidden():
    ov = _overrides()
    ov.loc[ov["name"] == "Christian McCaffrey", "expires_at"] = "2026-08-01"
    out = apply_live_status(_board(), overrides=ov, season=2026, production=False, policy="off")
    cmc = out[out["name"] == "Christian McCaffrey"].iloc[0]
    assert str(cmc["live_status"] or "") in ("", "nan")


def test_player_id_match_beats_name():
    ov = _overrides()
    ov.loc[ov["player_id"] == "00-0033280", "name"] = "Wrong Name"
    out = apply_live_status(_board(), overrides=ov, season=2026, production=False, policy="off")
    cmc = out[out["name"] == "Christian McCaffrey"].iloc[0]
    assert cmc["live_status"] == "haircut"


def test_classify_effects():
    assert classify_live_effect("pup", "draft-ready") == "manual_decision_required"
    assert classify_live_effect("haircut", "needs_review") == "annotation_only"
    assert classify_live_effect("questionable", "draft-ready") == "manual_decision_required"
