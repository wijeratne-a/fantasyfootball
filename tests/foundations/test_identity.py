"""Identity crosswalk: no silent collision resolve."""

from __future__ import annotations

import pandas as pd
import pytest

from ppr_engine.foundations.identity import (
    IdentityCollision,
    build_pfr_to_gsis,
    load_overrides,
    never_silent_pick,
    validate_override_row,
)


def test_unique_mapping_ok():
    t = pd.DataFrame({"pfr_id": ["A00", "B00"], "gsis_id": ["00-1", "00-2"]})
    r = build_pfr_to_gsis([t], overrides=pd.DataFrame(columns=["gsis_id", "pfr_id", "author", "reason", "date", "status"]))
    assert r.mapping["A00"] == "00-1"
    assert r.collisions_blocked == 0


def test_collision_unresolved_without_override():
    t = pd.DataFrame({"pfr_id": ["A00", "A00"], "gsis_id": ["00-1", "00-2"]})
    r = build_pfr_to_gsis([t], overrides=pd.DataFrame(columns=["gsis_id", "pfr_id", "author", "reason", "date", "status"]))
    assert "A00" not in r.mapping
    assert r.collisions_blocked == 1
    assert r.unresolved[0].reason == "collision_no_override"


def test_override_requires_author_reason_date():
    with pytest.raises(ValueError):
        validate_override_row({"gsis_id": "00-1", "pfr_id": "A00", "author": "", "reason": "x", "date": "2026-08-01"})
    ov = pd.DataFrame(
        [
            {
                "gsis_id": "00-1",
                "pfr_id": "A00",
                "author": "foundations",
                "reason": "duplicate dump; keep primary gsis",
                "date": "2026-08-28",
                "status": "active",
            }
        ]
    )
    t = pd.DataFrame({"pfr_id": ["A00", "A00"], "gsis_id": ["00-1", "00-2"]})
    r = build_pfr_to_gsis([t], overrides=ov)
    assert r.mapping["A00"] == "00-1"
    assert r.overrides_applied


def test_never_silent_pick_raises():
    with pytest.raises(IdentityCollision):
        never_silent_pick(["00-1", "00-2"], key="A00")
    assert never_silent_pick(["00-1", "00-1"], key="A00") == "00-1"


def test_override_file_schema_exists():
    df = load_overrides()
    for col in ("gsis_id", "pfr_id", "author", "reason", "date", "status"):
        assert col in df.columns
