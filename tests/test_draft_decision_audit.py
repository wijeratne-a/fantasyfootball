"""Draft-decision audit: ADP-greedy primary baseline, no frozen-surface writes."""

from __future__ import annotations

import ast
from pathlib import Path

from ppr_engine.draft_decision_audit import MODEL_VERSION, REQUIRED_HASH, _title_ci
from ppr_engine.scoring_spec import LOCKED_HASH


def test_hash_and_version():
    assert REQUIRED_HASH == LOCKED_HASH
    assert "draft_decision_audit" in MODEL_VERSION


def test_title_ci_engine_worse():
    eng = [0.0] * 15
    adp = [1.0] * 15
    d, lo, hi = _title_ci(eng, adp, seed=2026)
    assert d < 0
    assert hi < 0


def test_does_not_import_pick_dispatch():
    src = Path(__file__).resolve().parents[1] / "src" / "ppr_engine" / "draft_decision_audit.py"
    tree = ast.parse(src.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "ppr_engine.pick_dispatch"
            assert not (node.module == "ppr_engine" and any(a.name == "pick_dispatch" for a in node.names))
        if isinstance(node, ast.Import):
            assert all("pick_dispatch" not in a.name for a in node.names)
