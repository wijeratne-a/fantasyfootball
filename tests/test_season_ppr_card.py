"""Season-PPR metric card: incumbent, four arms, oracles, research isolation."""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

from ppr_engine.scoring_spec import LOCKED_HASH, scoring_hash
from ppr_engine.season_ppr_card import (
    ARMS,
    INCUMBENT_ARM,
    PPG_COL,
    PRODUCTION_ARM,
    beats_incumbent,
    build_card,
)


def test_scoring_hash_locked():
    assert scoring_hash() == LOCKED_HASH


def test_incumbent_is_prior_ppg_x_bins_not_ridge():
    assert INCUMBENT_ARM == "prior_ppg_x_bins"
    assert PRODUCTION_ARM == "ridge_x_bins"
    assert INCUMBENT_ARM != PRODUCTION_ARM


def test_exactly_four_arms_no_hazard():
    assert ARMS == (
        "prior_ppg_x_bins",
        "v4_blend_x_bins",
        "v6a_hybrid_x_bins",
        "ridge_x_bins",
    )
    assert len(ARMS) == 4
    assert all("hazard" not in a for a in ARMS)
    assert set(PPG_COL) == set(ARMS)


def test_oracle_columns_on_every_card_row():
    panel = pd.DataFrame(
        {
            "player_id": ["a", "b", "c", "d"] * 4,
            "season": [2018, 2019, 2020, 2021] * 4,
            "pos": ["RB"] * 16,
            "cohort": ["veteran_stable"] * 16,
            "ppg": [10.0] * 16,
            "games": [14.0] * 16,
            "season_ppr": [140.0] * 16,
            "ppg_prior": [11.0] * 16,
            "ppg_v4": [10.5] * 16,
            "ppg_v6a": [10.4] * 16,
            "ppg_ridge": [12.0] * 16,
            "e_games_bins": [13.0] * 16,
            "veteran": [True] * 16,
        }
    )
    card = build_card(panel)
    assert not card.empty
    for col in ("oracle_games_mae", "oracle_ppg_mae", "mae_vs_incumbent_delta", "delta_ci_lower", "delta_ci_upper"):
        assert col in card.columns
    scored = card[card["mae"].notna()]
    assert scored["oracle_games_mae"].notna().all()
    assert scored["oracle_ppg_mae"].notna().all()
    assert set(card["arm"].unique()) <= set(ARMS)
    assert "hazard" not in set(card["arm"])
    inc = card[
        (card["arm"].eq(INCUMBENT_ARM))
        & (card["position"].eq("ALL"))
        & (card["cohort"].eq("ALL"))
    ]
    assert (inc["mae_vs_incumbent_delta"] == 0).all()


def test_beats_incumbent_ridge_loses_on_toy_panel():
    panel = pd.DataFrame(
        {
            "player_id": [f"p{i}" for i in range(40)],
            "season": [2018 + (i % 8) for i in range(40)],
            "pos": ["WR"] * 40,
            "cohort": ["veteran_stable"] * 40,
            "ppg": [12.0] * 40,
            "games": [16.0] * 40,
            "season_ppr": [192.0] * 40,
            "ppg_prior": [12.0] * 40,
            "ppg_v4": [12.0] * 40,
            "ppg_v6a": [12.0] * 40,
            "ppg_ridge": [8.0] * 40,
            "e_games_bins": [16.0] * 40,
            "veteran": [True] * 40,
        }
    )
    card = build_card(panel)
    ridge = beats_incumbent(card, "ridge_x_bins", "veteran_only")
    assert ridge["found"]
    assert ridge["beats"] is False
    assert ridge["reversal"] is True


def test_module_does_not_import_pick_dispatch():
    src = Path(__file__).resolve().parents[1] / "src" / "ppr_engine" / "season_ppr_card.py"
    tree = ast.parse(src.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "ppr_engine.pick_dispatch"
            assert not (node.module == "ppr_engine" and any(a.name == "pick_dispatch" for a in node.names))
        if isinstance(node, ast.Import):
            assert all("pick_dispatch" not in a.name for a in node.names)
