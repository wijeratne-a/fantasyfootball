"""Versioned league scoring. Hash this into every Projection V2 artifact."""

from __future__ import annotations

import hashlib
import json

from ppr_engine.config import (
    FUM_LOST_PTS,
    INT_PTS,
    PASS_TD_PTS,
    PASS_YD_PTS,
    REC_PTS,
    REC_TD_PTS,
    REC_YD_PTS,
    RUSH_TD_PTS,
    RUSH_YD_PTS,
    TWO_PT_PTS,
    LEAGUE_TEAMS,
    ROSTER,
    SUPERFLEX,
    DRAFT_ROUNDS,
    PLAYOFF_FORMAT_NAME,
)


SCORING_SPEC_VERSION = "ppr_8team_v1"
LOCKED_HASH = "dae0e05e986e5fe0"


def scoring_spec() -> dict:
    return {
        "version": SCORING_SPEC_VERSION,
        "league_teams": LEAGUE_TEAMS,
        "roster": dict(ROSTER),
        "superflex": SUPERFLEX,
        "draft_rounds": DRAFT_ROUNDS,
        "playoff_format": PLAYOFF_FORMAT_NAME,
        "pass_yd": PASS_YD_PTS,
        "pass_td": PASS_TD_PTS,
        "int": INT_PTS,
        "rush_yd": RUSH_YD_PTS,
        "rush_td": RUSH_TD_PTS,
        "rec_yd": REC_YD_PTS,
        "rec_td": REC_TD_PTS,
        "rec": REC_PTS,
        "fum_lost": FUM_LOST_PTS,
        "two_pt": TWO_PT_PTS,
        "ppr": True,
    }


def scoring_hash(spec: dict | None = None) -> str:
    payload = json.dumps(spec or scoring_spec(), sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def assert_locked_scoring(*, where: str = "") -> str:
    """Fail closed if league scoring drifted. Call before writing any PPR total/MAE artifact."""
    h = scoring_hash()
    loc = f" ({where})" if where else ""
    if h != LOCKED_HASH:
        raise SystemExit(f"Scoring hash mismatch{loc}: code={h} required={LOCKED_HASH}")
    return h
