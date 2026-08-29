"""Isolation AST tests for the foundations package."""

from __future__ import annotations

from pathlib import Path

from ppr_engine.config import DRAFT_ROUNDS, LEAGUE_TEAMS, ROSTER
from ppr_engine.foundations.isolation import isolation_report, iter_foundation_py
from ppr_engine.foundations.provenance import write_research_table
from ppr_engine.scoring_spec import LOCKED_HASH, scoring_hash
from ppr_engine.foundations._paths import FORBIDDEN_WRITE_NAMES

import pandas as pd
import pytest


def test_foundations_do_not_import_forbidden_modules():
    offenders = isolation_report()
    assert offenders == {}, f"foundations isolation failed: {offenders}"


def test_foundations_package_has_modules():
    names = {p.name for p in iter_foundation_py()}
    for required in (
        "opportunity.py",
        "injuries.py",
        "routes.py",
        "team_context.py",
        "touchdowns.py",
        "rookies.py",
        "external_projections.py",
        "simulations.py",
        "post_draft.py",
        "explainability.py",
        "pit.py",
        "identity.py",
    ):
        assert required in names


def test_frozen_scoring_and_roster_untouched():
    assert scoring_hash() == LOCKED_HASH
    assert LEAGUE_TEAMS == 8
    assert DRAFT_ROUNDS == 15
    assert ROSTER == {"QB": 1, "RB": 2, "WR": 2, "FLEX": 2, "TE": 1}


def test_cannot_write_production_board_names(tmp_path, monkeypatch):
    from ppr_engine.foundations import _paths
    from ppr_engine.foundations import provenance

    monkeypatch.setattr(provenance, "FOUNDATIONS_OUTPUT", tmp_path)
    monkeypatch.setattr(_paths, "FOUNDATIONS_OUTPUT", tmp_path)
    with pytest.raises(PermissionError):
        _paths.assert_not_production_write(tmp_path / "board_2026.csv")
    for name in FORBIDDEN_WRITE_NAMES:
        with pytest.raises(PermissionError):
            _paths.assert_not_production_write(Path(name))
    path = write_research_table(pd.DataFrame({"a": [1]}), "ok_table", fmt="csv")
    assert path.name != "board_2026.csv"
