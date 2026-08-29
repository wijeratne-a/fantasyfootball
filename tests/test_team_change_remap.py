"""P3 team-change remap: incumbent, no pick_dispatch, honest-minimum is display-only."""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

from ppr_engine.scoring_spec import LOCKED_HASH, scoring_hash
from ppr_engine.team_change_remap import (
    CANDIDATE_DEPTH,
    CANDIDATE_HONEST,
    CANDIDATE_VACATED,
    INCUMBENT,
    decide,
    depth_chart_status,
    remap_vacated_shrink,
)
from ppr_engine.trust_flags import TEAM_CHANGE_DOWNGRADE_REASON, attach_trust_flags, downgrade_completeness_tier


def test_scoring_hash_locked():
    assert scoring_hash() == LOCKED_HASH


def test_incumbent_is_keep_n1_not_a_remap():
    assert INCUMBENT == "keep_n1_share"
    assert INCUMBENT != CANDIDATE_VACATED
    assert CANDIDATE_HONEST == "widen_downgrade"


def test_module_does_not_import_pick_dispatch():
    src = Path(__file__).resolve().parents[1] / "src" / "ppr_engine" / "team_change_remap.py"
    tree = ast.parse(src.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "ppr_engine.pick_dispatch"
            assert not (node.module == "ppr_engine" and any(a.name == "pick_dispatch" for a in node.names))
        if isinstance(node, ast.Import):
            assert all("pick_dispatch" not in a.name for a in node.names)


def test_depth_chart_not_simulated_from_stale_year():
    dc = pd.DataFrame({"season": [2023, 2024]})
    st = depth_chart_status(dc)
    assert st["buildable"] is False
    assert st["max_season"] == 2024
    assert "2026" in st["reason"] or "Not buildable" in st["reason"]


def test_vacated_shrink_uses_n1_when_vacated_unknown():
    hold = pd.DataFrame(
        {
            "pos": ["WR", "WR"],
            "team_change": [True, True],
            "prev_target_share": [0.22, 0.18],
            "prev_air_yards_share": [0.25, 0.20],
            "vacated_target_share": [float("nan"), 0.12],
        }
    )
    out = remap_vacated_shrink(hold)
    assert abs(float(out.loc[0, "prev_target_share"]) - 0.22) < 1e-9
    # vacated known: blend toward 0.12, away from 0.18
    assert float(out.loc[1, "prev_target_share"]) < 0.18
    assert float(out.loc[1, "prev_target_share"]) > 0.12


def test_decide_requires_ci_excluding_zero():
    card = pd.DataFrame(
        {
            "candidate": [CANDIDATE_VACATED, CANDIDATE_DEPTH],
            "cohort": ["veteran_role_change", "veteran_role_change"],
            "sub_slice": ["team_change", "team_change"],
            "beats_incumbent": ["no", "no"],
        }
    )
    d = decide(card)
    assert d["remap_is_promotion_candidate"] is False
    assert d["implement_remap_in_this_task"] is False
    assert d["ship_honest_minimum"] is True


def test_honest_minimum_downgrades_completeness_not_scores():
    assert downgrade_completeness_tier("high") == "medium"
    assert downgrade_completeness_tier("medium") == "low"
    assert downgrade_completeness_tier("low") == "low"
    board = pd.DataFrame(
        {
            "name": ["Mover", "Stay"],
            "pos": ["WR", "WR"],
            "team": ["NE", "PHI"],
            "player_id": ["p1", "p2"],
            "matched_history": [True, True],
            "short_sample": [False, False],
            "years_exp": [8, 8],
            "e_ppg": [13.3, 10.0],
            "e_games": [12.6, 14.0],
            "e_points": [13.3 * 12.6, 140.0],
            "information_confidence": ["high", "high"],
            "confidence_reasons": ["", ""],
            "live_status": ["", ""],
            "live_overlay_production": [False, False],
        }
    )
    hist = pd.DataFrame({"season": [2025, 2025], "player_id": ["p1", "p2"], "team": ["PHI", "PHI"]})
    out = attach_trust_flags(board, hist=hist, rosters=None, overrides=None)
    assert bool(out.loc[0, "team_change"]) is True
    assert out.loc[0, "information_confidence"] == "medium"
    assert TEAM_CHANGE_DOWNGRADE_REASON in str(out.loc[0, "confidence_reasons"])
    assert out.loc[1, "information_confidence"] == "high"
    assert out["e_ppg"].tolist() == [13.3, 10.0]
    # idempotent: second pass does not high→medium→low
    out2 = attach_trust_flags(out, hist=hist, rosters=None, overrides=None)
    assert out2.loc[0, "information_confidence"] == "medium"
