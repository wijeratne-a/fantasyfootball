"""P5 as-of bus: published_at required, fail-closed scores, no pick_dispatch."""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
import pytest

from ppr_engine.asof_bus import (
    AsOfGated,
    AsOfRejected,
    apply_item_to_board,
    ingest_item,
)
from ppr_engine.scoring_spec import LOCKED_HASH, scoring_hash


def test_scoring_hash_locked():
    assert scoring_hash() == LOCKED_HASH


def test_no_published_at_rejected():
    with pytest.raises(AsOfRejected, match="published_at"):
        ingest_item({"source_type": "transaction", "effect_type": "label_only", "player_id": "x"})


def test_label_only_cannot_write_e_games():
    board = pd.DataFrame({"player_id": ["p1"], "e_games": [14.0], "live_status": [""]})
    item = {
        "player_id": "p1",
        "published_at": "2026-08-21T00:00:00Z",
        "source_type": "rumor",
        "effect_type": "label_only",
        "e_games": 8.0,
        "writes": ["e_games"],
    }
    with pytest.raises(AsOfGated, match="label_only"):
        apply_item_to_board(board, item, overlay_gate={"passed": False}, columns=["e_games"])
    assert float(board.loc[0, "e_games"]) == 14.0


def test_gated_source_cannot_write_scores_without_backtest():
    board = pd.DataFrame({"player_id": ["p1"], "e_games": [14.0], "e_ppg": [10.0]})
    item = {
        "player_id": "p1",
        "published_at": "2025-09-07T00:00:00Z",
        "source_type": "official_injury_report",
        "effect_type": "e_games_multiplier_candidate",
        "e_games": 8.0,
    }
    with pytest.raises(AsOfGated, match="backtest"):
        apply_item_to_board(board, item, overlay_gate={"passed": False, "production": False}, columns=["e_games"])
    role = {
        "player_id": "p1",
        "published_at": "2026-08-21T00:00:00Z",
        "source_type": "depth_chart",
        "effect_type": "role_remap_candidate",
        "prev_target_share": 0.3,
    }
    with pytest.raises(AsOfGated, match="backtest"):
        apply_item_to_board(board, role, overlay_gate={"passed": False}, columns=["prev_target_share"])


def test_label_only_can_write_live_status():
    board = pd.DataFrame({"player_id": ["p1"], "e_games": [14.0], "live_status": [""]})
    item = {
        "player_id": "p1",
        "published_at": "2026-08-17T00:00:00Z",
        "source_type": "rumor",
        "effect_type": "label_only",
        "live_status": "haircut",
    }
    out = apply_item_to_board(board, item, overlay_gate={"passed": False}, columns=["live_status"])
    assert out.loc[0, "live_status"] == "haircut"
    assert float(out.loc[0, "e_games"]) == 14.0


def test_module_does_not_import_pick_dispatch():
    src = Path(__file__).resolve().parents[1] / "src" / "ppr_engine" / "asof_bus.py"
    tree = ast.parse(src.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "ppr_engine.pick_dispatch"
        if isinstance(node, ast.Import):
            assert all("pick_dispatch" not in a.name for a in node.names)
