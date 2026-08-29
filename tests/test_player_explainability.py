"""Explainability is research-only and must reproduce the three manual 2025 cases."""

from __future__ import annotations

import ast

import pandas as pd
import pytest

from ppr_engine.paths import CACHE_DIR, PACKAGE_DIR
from ppr_engine.player_explainability import (
    KNOWN_CASES,
    classify_dominant_driver,
    data_audit_rows,
    rz_vs_volume_ratio,
    validate_known_cases,
)
from ppr_engine.scoring_spec import scoring_hash


def test_module_does_not_import_pick_surfaces():
    path = PACKAGE_DIR / "player_explainability.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    banned = {
        "ppr_engine.pick_dispatch",
        "ppr_engine.draft_score",
        "ppr_engine.slot_policy",
        "ppr_engine.live_status",
        "ppr_engine.model",
    }
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in banned or any(alias.name.startswith(b + ".") for b in banned):
                    hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod in banned:
                hits.append(mod)
            if any(a.name in {"pick_dispatch", "draft_score", "slot_policy"} for a in node.names):
                hits.append(mod)
    assert hits == []


def test_audit_never_marks_unavailable_without_source():
    rows = data_audit_rows()
    assert rows
    for r in rows:
        assert r["access_restriction"] != "unavailable"
        if r["currently_cached"] == "no":
            assert r["external_source_if_no"]
            assert r["acquisition_method"]


def test_classify_walker_style_committee():
    row = pd.Series(
        {
            "n_weeks_snap_lt_45": 4,
            "n_weeks_snap_gt_52": 5,
            "n_snap_breaks": 4,
            "mean_snap_share": 0.46,
            "pos": "RB",
            "carry_share": 0.46,
            "rz_vs_volume_ratio": 0.64,
            "delta_actual_vs_expected": -0.3,
        }
    )
    assert classify_dominant_driver(row) == "role_change"


def test_classify_bijan_style_rz_gap():
    row = pd.Series(
        {
            "n_weeks_snap_lt_45": 0,
            "n_weeks_snap_gt_52": 16,
            "n_snap_breaks": 1,
            "mean_snap_share": 0.82,
            "pos": "RB",
            "carry_share": 0.64,
            "inside5_carry_share": 0.50,
            "rz_vs_volume_ratio": 0.78,
            "delta_actual_vs_expected": -2.4,
        }
    )
    assert rz_vs_volume_ratio(row) == pytest.approx(0.50 / 0.64)
    assert classify_dominant_driver(row) == "role_rz_gap"


def test_classify_jefferson_style_efficiency():
    row = pd.Series(
        {
            "n_weeks_snap_lt_45": 0,
            "n_weeks_snap_gt_52": 17,
            "n_snap_breaks": 1,
            "mean_snap_share": 0.92,
            "pos": "WR",
            "target_share": 0.30,
            "rz_vs_volume_ratio": 1.1,
            "delta_actual_vs_expected": -4.8,
        }
    )
    assert classify_dominant_driver(row) == "efficiency_under"


def test_classify_normal_variance():
    row = pd.Series(
        {
            "n_weeks_snap_lt_45": 0,
            "n_weeks_snap_gt_52": 12,
            "n_snap_breaks": 0,
            "mean_snap_share": 0.70,
            "pos": "WR",
            "target_share": 0.14,
            "rz_vs_volume_ratio": 0.95,
            "delta_actual_vs_expected": 0.4,
            "expected_ppg_from_volume_role": 10.0,
            "pos_year_expected_p75": 14.0,
        }
    )
    assert classify_dominant_driver(row) == "normal_variance"


@pytest.mark.skipif(not (CACHE_DIR / "pbp_slim.parquet").exists(), reason="needs local nflverse cache")
def test_known_2025_cases_match_manual_diagnosis():
    from ppr_engine.player_explainability import compute_explainability_table

    assert scoring_hash() == "dae0e05e986e5fe0"
    hist = compute_explainability_table()
    results = validate_known_cases(hist)
    failed = [r for r in results if not r["pass"]]
    assert not failed, failed
    assert { (r["player_id"], r["season"]) for r in results } == set(KNOWN_CASES)
