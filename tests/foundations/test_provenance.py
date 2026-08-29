"""Provenance envelope and feature catalog."""

from __future__ import annotations

import pytest

from ppr_engine.foundations.provenance import envelope
from ppr_engine.foundations.validation import provenance_ok


def test_envelope_research_only():
    env = envelope("demo", sha256="abc", pit_status="pit_valid", row_count=3)
    assert provenance_ok(env)
    assert env["research_only"] is True
    assert env["production_consumers"] == []


def test_unknown_pit_status_rejected():
    with pytest.raises(ValueError):
        envelope("demo", pit_status="healthy")
