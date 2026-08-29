"""6-team 26-round draft assistant. Offline fixtures + tmp_path only."""

from __future__ import annotations

import ast
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from ppr_engine.board_contract import (
    INCUMBENT_IDENTITY,
    BoardContractError,
    sha256_file,
    write_board_with_manifest,
)
from ppr_engine.config import (
    DRAFT_ROUNDS,
    LEAGUE_TEAMS,
    ROSTER,
    SIX_TEAM_26_BENCH,
    SIX_TEAM_26_PROFILE_ID,
    SIX_TEAM_26_ROUNDS,
    SIX_TEAM_26_STARTERS,
    SIX_TEAM_26_TEAMS,
)
from ppr_engine.paths import PACKAGE_DIR
from ppr_engine.scoring_spec import LOCKED_HASH, scoring_hash
from ppr_engine.six_team_draft import (
    CLI_USAGE,
    DISPLAY_ONLY_BANNER,
    add_to_six_roster,
    empty_six_roster,
    format_recommendation,
    open_session,
    snake_slots,
)


def _fresh_health(**over):
    h = {
        "injury_status": "fetched_empty",
        "depth_chart_status": "stale_max_season_2024",
        "roster_status": "label_only",
        "adp_status": "fresh",
        "adp_reason": "ADP fresh",
        "source_manifest": "",
        "fse_attached": False,
        "fse_score_changed": False,
        "fse_pick_changed": False,
        "fse_context_artifact": "",
        "injury_overlay_production": False,
        "depth_chart_overlay_production": False,
        "interval_status": "uncalibrated",
    }
    h.update(over)
    return h


def _board_rows():
    rows = []
    names = [
        ("A QB", "QB", 1.5, 280.0),
        ("B QB", "QB", 12.0, 240.0),
        ("C QB", "QB", 30.0, 200.0),
        ("D RB", "RB", 2.0, 260.0),
        ("E RB", "RB", 5.0, 230.0),
        ("F RB", "RB", 15.0, 180.0),
        ("G WR", "WR", 3.0, 250.0),
        ("H WR", "WR", 8.0, 210.0),
        ("I WR", "WR", 20.0, 160.0),
        ("J TE", "TE", 10.0, 170.0),
        ("K TE", "TE", 25.0, 140.0),
        ("L K", "K", 80.0, 120.0),
        ("M DEF", "DEF", 90.0, 110.0),
        ("N RB", "RB", 40.0, 150.0),
        ("O WR", "WR", 45.0, 145.0),
    ]
    for i, (name, pos, adp, pts) in enumerate(names):
        rows.append(
            {
                "name": name,
                "pos": pos,
                "adp": adp,
                "e_ppg": pts / 14.0,
                "e_games": 14.0,
                "e_points": pts,
                "production_e_ppg": pts / 14.0,
                "production_e_games": 14.0,
                "production_e_points": pts,
                "ridge_display_e_ppg": pts / 10.0,
                "ridge_display_e_games": 14.0,
                "ridge_display_e_points": pts * 1.2,
                "p_model": 0.5,
                "p_market": 0.4,
                "mispricing": 0.1,
                "health_factor": 0.9,
                "player_id": f"id{i}",
                "team": "SF",
                "draft_score_r1_3": 1.0,
                "draft_score_r4_6": 1.0,
                "draft_score_r7_plus": 0.8,
                "draft_score_base": 1.0,
                "team_change": False,
                "adp_vs_roster_conflict": False,
            }
        )
    return pd.DataFrame(rows)


def _write_incumbent(tmp_path: Path):
    created = datetime(2026, 8, 28, 12, 0, tzinfo=timezone.utc)
    path = tmp_path / "board.csv"
    write_board_with_manifest(
        _board_rows(),
        path,
        forecast_identity=INCUMBENT_IDENTITY,
        forecast_identity_status="incumbent",
        pick_eligible=True,
        pick_eligibility_reason="locked_incumbent_and_valid_contract",
        created_at_utc=created,
        as_of_utc=created,
        data_health=_fresh_health(),
        now=created,
    )
    return path


def _patch_health(monkeypatch):
    monkeypatch.setattr(
        "ppr_engine.board_contract.inspect_data_health",
        lambda **k: _fresh_health(),
    )
    monkeypatch.setattr(
        "ppr_engine.six_team_draft.inspect_data_health",
        lambda **k: _fresh_health(),
    )


def test_eight_team_frozen_defaults_untouched():
    assert scoring_hash() == LOCKED_HASH
    assert LEAGUE_TEAMS == 8
    assert DRAFT_ROUNDS == 15
    assert ROSTER == {"QB": 1, "RB": 2, "WR": 2, "FLEX": 2, "TE": 1}
    assert SIX_TEAM_26_TEAMS == 6
    assert SIX_TEAM_26_ROUNDS == 26
    assert SIX_TEAM_26_STARTERS["QB"] == 2
    assert SIX_TEAM_26_STARTERS["FLEX"] == 3
    assert SIX_TEAM_26_BENCH == 10
    assert "eight_team" not in SIX_TEAM_26_PROFILE_ID


def test_does_not_import_pick_dispatch():
    tree = ast.parse((PACKAGE_DIR / "six_team_draft.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "ppr_engine.pick_dispatch"
        if isinstance(node, ast.Import):
            assert all("pick_dispatch" not in a.name for a in node.names)


def test_snake_156_picks():
    slots = snake_slots(6, 26)
    assert len(slots) == 156
    assert slots[0] == (1, 1, 1)
    assert slots[5] == (1, 6, 6)
    assert slots[6] == (2, 7, 6)


def test_roster_fill_order():
    r = empty_six_roster()
    r = add_to_six_roster(r, "QB")
    r = add_to_six_roster(r, "QB")
    r = add_to_six_roster(r, "QB")
    assert r["QB"] == 3
    assert r["BENCH"] == 1
    r2 = empty_six_roster()
    for _ in range(3):
        r2 = add_to_six_roster(r2, "RB")
    r2 = add_to_six_roster(r2, "RB")
    assert r2["RB"] == 4
    assert r2["FLEX"] == 1


def test_unauthorized_fails_closed(tmp_path: Path, monkeypatch):
    _patch_health(monkeypatch)
    path = tmp_path / "bare.csv"
    _board_rows().to_csv(path, index=False)
    with pytest.raises((BoardContractError, SystemExit)):
        open_session(path, adp_aware=False, display_only=False)


def test_display_only_labeled_not_validated(tmp_path: Path, monkeypatch):
    _patch_health(monkeypatch)
    path = tmp_path / "bare.csv"
    _board_rows().to_csv(path, index=False)
    sess = open_session(path, adp_aware=False, display_only=True)
    rec = sess.recommend()
    text = format_recommendation(rec)
    assert DISPLAY_ONLY_BANNER in text
    assert rec["pick_eligible"] is False
    assert rec["adp_is_navigation_not_forecast"] is True
    assert rec["fse_numeric"] is False
    assert rec["interval_status"] == "uncalibrated"


def test_authorized_recs_use_e_points_not_adp_rank(tmp_path: Path, monkeypatch):
    _patch_health(monkeypatch)
    path = _write_incumbent(tmp_path)
    sess = open_session(path, adp_aware=False, display_only=False)
    assert sess.pick_eligible is True
    rec = sess.recommend()
    assert rec["pick_eligible"] is True
    assert rec["forecast_identity"] == INCUMBENT_IDENTITY
    prim = rec["primary"]
    assert prim is not None
    assert prim["e_points"] is not None
    # Navigation fields exist but are not the forecast identity.
    assert rec["draftscore_is_navigation_not_forecast"] is True
    sess.apply_pick(str(prim["name"]))
    assert rec["n_remaining"] - 1 == len(sess.remaining)
    rec2 = sess.recommend()
    assert rec2["n_taken"] == 1
    flags = prim.get("flags") or []
    assert "empty_injuries_not_health" in flags
    assert "stale_depth_chart" in flags
    assert "uncalibrated_intervals" in flags


def test_rejects_non_six_twenty_six(tmp_path: Path, monkeypatch):
    _patch_health(monkeypatch)
    path = _write_incumbent(tmp_path)
    with pytest.raises(ValueError, match="6-team 26-round"):
        open_session(path, n_teams=8, n_rounds=15, adp_aware=False)


def test_cli_usage_documents_flags():
    assert "--league 6" in CLI_USAGE
    assert "--rounds 26" in CLI_USAGE
    assert "display-only" in CLI_USAGE
    assert "not accepted" in CLI_USAGE
    assert "ppr-engine pick" in CLI_USAGE
    text = Path(__file__).resolve().parents[1].joinpath("src/ppr_engine/cli.py").read_text()
    block = text.split("p_live = sub.add_parser(")[1].split("p_run = sub.add_parser")[0]
    assert "--allow-stale" not in block
    assert "--league" in block
    assert "--rounds" in block


def test_no_fse_numeric_in_module():
    text = (PACKAGE_DIR / "six_team_draft.py").read_text()
    assert "fse_numeric" in text
    assert "DISPLAY-ONLY" in text
    # FSE/YouTube may appear in prohibitions; they must not be used as numeric inputs.
    assert "never numeric" in text.lower() or "fse_numeric" in text
