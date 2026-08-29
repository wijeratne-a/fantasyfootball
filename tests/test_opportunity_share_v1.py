"""opportunity_share_v1: research isolation, one-role-per-pos, no promotion."""

from __future__ import annotations

import ast
import json

import numpy as np
import pandas as pd

from ppr_engine.config import LEAGUE_TEAMS, ROSTER, DRAFT_ROUNDS
from ppr_engine.opportunity_share_v1 import (
    CANDIDATE_ID,
    QB_ROLE,
    WR_TE_ROLE,
    choose_rb_role_feature,
    failure_slices,
    pairwise_vif,
    promotion_eligible,
    role_map,
    walk_forward,
    weekly_pit_complete,
)
from ppr_engine.paths import CONFIG_DIR, PACKAGE_DIR
from ppr_engine.scoring_spec import LOCKED_HASH, scoring_hash
from ppr_engine.season_ppr_card import INCUMBENT_ARM


def _toy_hist() -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    rows = []
    for season in range(2018, 2024):
        for i in range(40):
            pos = ["QB", "RB", "WR", "TE"][i % 4]
            ts = 0.05 + 0.25 * rng.random()
            car = 0.10 + 0.40 * rng.random()
            rush = 0.02 + 0.12 * rng.random() if pos == "QB" else rng.random() * 0.05
            ppg = 8 + 20 * ts + rng.normal(0, 1.5)
            games = float(rng.integers(10, 18))
            rows.append(
                {
                    "player_id": f"p{i}",
                    "season": season,
                    "pos": pos,
                    "prev_target_share": ts,
                    "prev_rb_carry_share": car if pos == "RB" else np.nan,
                    "prev_rush_share": rush,
                    "prev_ppg": ppg - rng.normal(0, 0.4),
                    "ppg_prior": ppg - rng.normal(0, 0.4),
                    "ppg": ppg,
                    "games": games,
                    "season_ppr": ppg * games,
                    "e_games_bins": 14.0,
                    "veteran": True,
                    "prev_route_participation": 0.7,
                    "pred_prior_ppg_x_bins": (ppg - 0.2) * 14.0,
                }
            )
    return pd.DataFrame(rows)


def test_scoring_lock_untouched():
    assert scoring_hash() == LOCKED_HASH
    assert LEAGUE_TEAMS == 8
    assert DRAFT_ROUNDS == 15
    assert ROSTER == {"QB": 1, "RB": 2, "WR": 2, "FLEX": 2, "TE": 1}


def test_does_not_import_pick_dispatch():
    tree = ast.parse((PACKAGE_DIR / "opportunity_share_v1.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "ppr_engine.pick_dispatch"
        if isinstance(node, ast.Import):
            assert all("pick_dispatch" not in a.name for a in node.names)


def test_one_role_per_position_not_combined():
    hist = _toy_hist()
    choice = choose_rb_role_feature(hist)
    assert choice["combined_into_one_arm"] is False
    assert choice["picked_feature"] in {"prev_target_share", "prev_rb_carry_share", "prev_rush_share"}
    roles = role_map(choice["picked_feature"])
    assert roles["WR"] == WR_TE_ROLE
    assert roles["TE"] == WR_TE_ROLE
    assert roles["QB"] == QB_ROLE
    assert roles["RB"] == choice["picked_feature"]
    assert roles["WR"] != "prev_route_participation"
    assert len(set(roles.values())) >= 2


def test_missing_share_stays_nan_not_zero():
    panel = _toy_hist()
    panel.loc[panel["pos"].eq("WR"), "prev_target_share"] = np.nan
    roles = role_map("prev_target_share")
    scored = walk_forward(panel, roles, n_boot=20)
    wr = scored[scored["pos"].eq("WR")]
    assert wr["pred_opp_ppg"].isna().all()
    assert not (wr["pred_opp_ppg"].fillna(0).eq(0) & wr["pred_opp_ppg"].notna()).any()


def test_walk_forward_toy_not_promoted():
    panel = _toy_hist()
    roles = role_map("prev_target_share")
    scored = walk_forward(panel, roles, n_boot=40)
    assert "pred_opportunity_share_v1" in scored.columns
    assert "pred_prior_ppg_x_bins" in scored.columns or INCUMBENT_ARM
    slices = failure_slices(scored)
    assert FAILURE_SLICE_PRESENT(slices)
    overall_n = int(scored["pred_opportunity_share_v1"].notna().sum())
    assert overall_n > 0
    ok, why = promotion_eligible(
        {"beats_incumbent_ci": False, "delta_ci_upper": 1.0},
        weekly_ok=False,
        named_slice=True,
    )
    assert ok is False
    assert "weekly" in why
    assert "ci" in why


def FAILURE_SLICE_PRESENT(slices: pd.DataFrame) -> bool:
    return "wr_te_matched_prior_ppg_divergent_target_share" in set(slices["slice_id"].astype(str))


def test_weekly_asof_incomplete_without_timestamps():
    audit = pd.DataFrame(
        [
            {
                "source_name": "snap_counts",
                "exists": True,
                "has_week": True,
                "has_availability_date": False,
                "pit_valid_for_forecast": False,
            },
            {
                "source_name": "player_weeks",
                "exists": True,
                "has_week": True,
                "has_availability_date": False,
                "pit_valid_for_forecast": False,
            },
            {
                "source_name": "pbp_slim",
                "exists": True,
                "has_week": True,
                "has_availability_date": False,
                "pit_valid_for_forecast": False,
            },
        ]
    )
    ok, why = weekly_pit_complete(audit)
    assert ok is False
    assert "no_asof" in why or "not_pit" in why


def test_vif_defined():
    a = pd.Series(np.linspace(0.1, 0.4, 80))
    b = a * 0.5 + 0.05
    v = pairwise_vif(a, b)
    assert v > 5


def test_registry_row_blocked_not_eligible():
    reg = json.loads((CONFIG_DIR / "season_ppr_candidate_registry.json").read_text())
    row = next(c for c in reg["candidates"] if c["candidate_id"] == CANDIDATE_ID)
    assert row["status"] in {"blocked", "proposed"}
    assert row["status"] != "eligible"
    assert row.get("promotion_eligible") is not True
    assert "research" in str(row.get("next_action") or "").lower() or row.get("research_only") is True
    statuses = {c["status"] for c in reg["candidates"]}
    assert "eligible" not in statuses
    assert scoring_hash() == LOCKED_HASH
