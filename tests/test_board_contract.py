"""Fail-closed board authorization contract and pick-gate tests. Offline fixtures only."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from ppr_engine.board_contract import (
    INCUMBENT_IDENTITY,
    RIDGE_DISPLAY_IDENTITY,
    REQUIRED_INCUMBENT_FINGERPRINT,
    BoardContractError,
    IncumbentUnavailable,
    apply_production_columns,
    assign_incumbent_and_ridge_display,
    attach_identity_aliases,
    audit_board,
    build_manifest,
    format_validation_report,
    inspect_data_health,
    load_incumbent_lock,
    sha256_file,
    validate_pick_board_contract,
    write_board_with_manifest,
)
from ppr_engine.pick_dispatch import authorize_pick_board, run_pick
from ppr_engine.promotion import (
    PromotionAuthorizationError,
    evaluate,
    verify_authorized_decision,
    write_authorized_decision,
)
from ppr_engine.scoring_spec import scoring_hash
from ppr_engine.slot_policy import policy_version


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


def _toy_rows():
    return pd.DataFrame(
        [
            {
                "name": "Alpha RB",
                "pos": "RB",
                "adp": 1.5,
                "e_ppg": 12.0,
                "e_games": 14.0,
                "e_points": 168.0,
                "production_e_ppg": 12.0,
                "production_e_games": 14.0,
                "production_e_points": 168.0,
                "ridge_display_e_ppg": 20.0,
                "ridge_display_e_games": 14.0,
                "ridge_display_e_points": 280.0,
                "p_model": 0.9,
                "p_market": 0.8,
                "mispricing": 0.1,
                "health_factor": 0.9,
                "player_id": "a",
                "team": "SF",
                "draft_score_r1_3": 2.0,
                "draft_score_r4_6": 2.0,
                "draft_score_r7_plus": 1.5,
            },
            {
                "name": "Beta WR",
                "pos": "WR",
                "adp": 2.5,
                "e_ppg": 11.0,
                "e_games": 15.0,
                "e_points": 165.0,
                "production_e_ppg": 11.0,
                "production_e_games": 15.0,
                "production_e_points": 165.0,
                "ridge_display_e_ppg": 19.0,
                "ridge_display_e_games": 15.0,
                "ridge_display_e_points": 285.0,
                "p_model": 0.7,
                "p_market": 0.6,
                "mispricing": 0.1,
                "health_factor": 0.85,
                "player_id": "b",
                "team": "DAL",
                "draft_score_r1_3": 1.8,
                "draft_score_r4_6": 1.8,
                "draft_score_r7_plus": 1.4,
            },
        ]
    )


def _write_incumbent(tmp_path: Path, board: pd.DataFrame | None = None, **man_over):
    board = _toy_rows() if board is None else board
    created = datetime(2026, 8, 28, 12, 0, tzinfo=timezone.utc)
    path = tmp_path / "board.csv"
    man = write_board_with_manifest(
        board,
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
    if man_over:
        man.update(man_over)
        (tmp_path / "board.csv.manifest.json").write_text(json.dumps(man, indent=2) + "\n")
        man["board_sha256"] = sha256_file(path)
        if "board_sha256" not in man_over:
            (tmp_path / "board.csv.manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    return path, man


def _fresh_adp(monkeypatch):
    monkeypatch.setattr(
        "ppr_engine.board_contract.inspect_data_health",
        lambda **k: _fresh_health(),
    )


def test_incumbent_lock_fingerprint():
    lock = load_incumbent_lock()
    assert lock["forecast_identity"] == INCUMBENT_IDENTITY
    assert lock["mae"] == 45.05
    assert REQUIRED_INCUMBENT_FINGERPRINT


def test_mutated_incumbent_lock_fails(tmp_path, monkeypatch):
    from ppr_engine import board_contract as bc

    p = tmp_path / "lock.json"
    p.write_text(json.dumps({"forecast_identity": "ridge_x_bins", "scoring_lock_hash": "nope"}))
    monkeypatch.setattr(bc, "INCUMBENT_LOCK_PATH", p)
    with pytest.raises(BoardContractError):
        load_incumbent_lock(p)


def test_assign_incumbent_not_ridge():
    df = pd.DataFrame({"ppg": [12.0, 8.0], "pos": ["RB", "WR"]})
    out = assign_incumbent_and_ridge_display(df, pd.Series([20.0, 19.0], index=df.index))
    assert list(out["e_ppg"]) == [12.0, 8.0]
    assert list(out["ridge_display_e_ppg"]) == [20.0, 19.0]
    assert (out["production_forecast_identity"] == INCUMBENT_IDENTITY).all()


def test_assign_incumbent_missing_prior_fails_closed():
    df = pd.DataFrame({"pos": ["RB"]})
    with pytest.raises(IncumbentUnavailable):
        assign_incumbent_and_ridge_display(df, pd.Series([20.0]))


def test_attach_identity_aliases_separates_ridge():
    df = pd.DataFrame(
        {
            "e_ppg": [10.0],
            "e_games": [12.0],
            "ridge_display_e_ppg": [18.0],
        }
    )
    out = attach_identity_aliases(df)
    assert float(out["production_e_points"].iloc[0]) == 120.0
    assert float(out["ridge_display_e_points"].iloc[0]) == 216.0


def test_valid_incumbent_board_accepted(tmp_path, monkeypatch):
    _fresh_adp(monkeypatch)
    path, _ = _write_incumbent(tmp_path)
    now = datetime(2026, 8, 28, 18, 0, tzinfo=timezone.utc)
    result = validate_pick_board_contract(path, now_utc=now, requested_as_of=now)
    assert result.ok, result.errors
    assert result.pick_eligible is True
    text = format_validation_report(result, for_pick=True)
    assert "prior_ppg_x_bins" in text
    assert "NOT a health" in text
    assert "uncalibrated" in text
    assert "confidence" not in text.lower() or "not confidence" in text.lower()
    assert "unproven" in text
    assert "did not change this ranking" in text


def test_pick_uses_mapped_production_columns_not_ridge_trap(tmp_path, monkeypatch):
    _fresh_adp(monkeypatch)
    board = _toy_rows()
    board["e_ppg"] = 99.0
    board["production_e_ppg"] = 12.0
    path = tmp_path / "board.csv"
    created = datetime(2026, 8, 28, 12, 0, tzinfo=timezone.utc)
    write_board_with_manifest(
        board,
        path,
        forecast_identity=INCUMBENT_IDENTITY,
        forecast_identity_status="incumbent",
        pick_eligible=True,
        pick_eligibility_reason="locked_incumbent_and_valid_contract",
        prediction_columns={"e_ppg": "production_e_ppg", "e_games": "e_games", "e_points": "e_points"},
        created_at_utc=created,
        as_of_utc=created,
        data_health=_fresh_health(),
        now=created,
    )
    result = validate_pick_board_contract(
        path, now_utc=created, requested_as_of=created
    )
    assert result.ok, result.errors
    mapped = apply_production_columns(pd.read_csv(path), result.manifest)
    assert float(mapped.iloc[0]["e_ppg"]) == 12.0
    assert 99.0 not in list(mapped["e_ppg"].astype(float))


def test_ridge_display_only_rejected(tmp_path, monkeypatch):
    _fresh_adp(monkeypatch)
    created = datetime(2026, 8, 28, 12, 0, tzinfo=timezone.utc)
    path = tmp_path / "ridge.csv"
    write_board_with_manifest(
        _toy_rows(),
        path,
        forecast_identity=RIDGE_DISPLAY_IDENTITY,
        forecast_identity_status="display_only",
        pick_eligible=False,
        pick_eligibility_reason="ridge_display_only",
        created_at_utc=created,
        as_of_utc=created,
        data_health=_fresh_health(),
        now=created,
        promotion={
            "required": True,
            "status": "not_approved",
            "decision_id": None,
            "decision_artifact": None,
            "authorized_by": None,
            "authorized_at_utc": None,
        },
    )
    result = validate_pick_board_contract(path, now_utc=created, requested_as_of=created)
    assert result.ok is False
    assert any("display_only" in e for e in result.errors)


def test_research_only_and_legacy_rejected(tmp_path, monkeypatch):
    _fresh_adp(monkeypatch)
    created = datetime(2026, 8, 28, 12, 0, tzinfo=timezone.utc)
    for status in ("research_only", "legacy_unverified"):
        path = tmp_path / f"{status}.csv"
        write_board_with_manifest(
            _toy_rows(),
            path,
            forecast_identity=INCUMBENT_IDENTITY,
            forecast_identity_status=status,
            pick_eligible=False,
            pick_eligibility_reason=status,
            created_at_utc=created,
            as_of_utc=created,
            data_health=_fresh_health(),
            now=created,
        )
        result = validate_pick_board_contract(path, now_utc=created, requested_as_of=created)
        assert result.ok is False


def test_missing_identity_rejected(tmp_path, monkeypatch):
    _fresh_adp(monkeypatch)
    path, man = _write_incumbent(tmp_path)
    del man["forecast_identity"]
    del man["forecast_identity_status"]
    path.with_name(path.name + ".manifest.json").write_text(json.dumps(man) + "\n")
    result = validate_pick_board_contract(
        path, now_utc=datetime(2026, 8, 28, tzinfo=timezone.utc)
    )
    assert result.ok is False


def test_missing_manifest_rejected(tmp_path, monkeypatch):
    _fresh_adp(monkeypatch)
    path = tmp_path / "legacy.csv"
    _toy_rows().to_csv(path, index=False)
    result = audit_board(path, now_utc=datetime(2026, 8, 28, tzinfo=timezone.utc))
    assert result.ok is False
    assert any("manifest absent" in e for e in result.errors)


def test_hash_mismatch_rejected(tmp_path, monkeypatch):
    _fresh_adp(monkeypatch)
    path, man = _write_incumbent(tmp_path)
    path.write_text(path.read_text() + " ")
    result = validate_pick_board_contract(
        path, now_utc=datetime(2026, 8, 28, 18, tzinfo=timezone.utc)
    )
    assert result.ok is False
    assert any("SHA-256" in e for e in result.errors)


def test_scoring_lock_mismatch_rejected(tmp_path, monkeypatch):
    _fresh_adp(monkeypatch)
    path, man = _write_incumbent(tmp_path)
    man["scoring_lock_hash"] = "deadbeefdeadbeef"
    path.with_name(path.name + ".manifest.json").write_text(json.dumps(man) + "\n")
    result = validate_pick_board_contract(
        path, now_utc=datetime(2026, 8, 28, 18, tzinfo=timezone.utc)
    )
    assert result.ok is False


def test_missing_prediction_columns_rejected(tmp_path, monkeypatch):
    _fresh_adp(monkeypatch)
    path, man = _write_incumbent(tmp_path)
    man["prediction_columns"] = {"e_ppg": "not_a_column"}
    path.with_name(path.name + ".manifest.json").write_text(json.dumps(man) + "\n")
    result = validate_pick_board_contract(
        path, now_utc=datetime(2026, 8, 28, 18, tzinfo=timezone.utc)
    )
    assert result.ok is False


def test_non_incumbent_without_promotion_rejected(tmp_path, monkeypatch):
    _fresh_adp(monkeypatch)
    created = datetime(2026, 8, 28, 12, 0, tzinfo=timezone.utc)
    path = tmp_path / "cand.csv"
    write_board_with_manifest(
        _toy_rows(),
        path,
        forecast_identity="v6a_hybrid_x_bins",
        forecast_identity_status="approved_candidate",
        pick_eligible=True,
        pick_eligibility_reason="claimed",
        created_at_utc=created,
        as_of_utc=created,
        data_health=_fresh_health(),
        now=created,
        promotion={
            "required": True,
            "status": "approved",
            "decision_id": None,
            "decision_artifact": None,
            "authorized_by": None,
            "authorized_at_utc": None,
        },
    )
    result = validate_pick_board_contract(path, now_utc=created, requested_as_of=created)
    assert result.ok is False


def _pass_artifact(**over):
    art = {
        "name": "toy_pass",
        "forecast_identity": "v6a_hybrid_x_bins",
        "scoring_hash": scoring_hash(),
        "mae": 2.70,
        "mae_incumbent": 2.85,
        "mae_delta_ci_hi": -0.04,
        "year_block_ci_lo": -0.10,
        "year_block_ci_hi": -0.04,
        "championship_delta_lo": 0.01,
        "championship_delta_hi": 0.05,
        "disruption_pct": 0.20,
        "cohorts": {"veteran_all": True},
        "required_cohorts": ["veteran_all"],
        "production_live": False,
    }
    art.update(over)
    return art


def test_approved_candidate_requires_registry_and_fingerprint(tmp_path, monkeypatch):
    _fresh_adp(monkeypatch)
    rec = write_authorized_decision(_pass_artifact(), dest_dir=tmp_path / "decisions")
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps({"approved_decision_ids": [rec["decision_id"]]})
    )
    created = datetime(2026, 8, 28, 12, 0, tzinfo=timezone.utc)
    path = tmp_path / "cand.csv"
    write_board_with_manifest(
        _toy_rows(),
        path,
        forecast_identity="v6a_hybrid_x_bins",
        forecast_identity_status="approved_candidate",
        pick_eligible=True,
        pick_eligibility_reason="approved_candidate_contract",
        created_at_utc=created,
        as_of_utc=created,
        data_health=_fresh_health(),
        now=created,
        promotion={
            "required": True,
            "status": "approved",
            "decision_id": rec["decision_id"],
            "decision_artifact": rec["decision_artifact"],
            "authorized_by": "promotion.write_authorized_decision",
            "authorized_at_utc": created.isoformat(),
        },
    )
    ok = validate_pick_board_contract(
        path,
        now_utc=created,
        requested_as_of=created,
        registry_path=registry,
    )
    assert ok.ok, ok.errors

    mutated = Path(rec["decision_artifact"])
    payload = json.loads(mutated.read_text())
    payload["forecast_identity"] = "ridge_x_bins"
    mutated.write_text(json.dumps(payload) + "\n")
    bad, why = verify_authorized_decision(
        rec["decision_id"],
        expected_identity="v6a_hybrid_x_bins",
        decision_path=mutated,
        registry_path=registry,
    )
    assert bad is False
    assert "fingerprint" in why or "identity" in why


def test_hand_authored_decision_not_in_registry_fails(tmp_path):
    rec = write_authorized_decision(_pass_artifact(), dest_dir=tmp_path / "decisions")
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"approved_decision_ids": []}))
    ok, why = verify_authorized_decision(
        rec["decision_id"],
        expected_identity="v6a_hybrid_x_bins",
        decision_path=Path(rec["decision_artifact"]),
        registry_path=empty,
    )
    assert ok is False
    assert "registry" in why


def test_future_as_of_rejected(tmp_path, monkeypatch):
    _fresh_adp(monkeypatch)
    path, _ = _write_incumbent(tmp_path)
    now = datetime(2026, 8, 1, tzinfo=timezone.utc)
    result = validate_pick_board_contract(path, now_utc=now, requested_as_of=now)
    assert result.ok is False
    assert any("future" in e or "after requested" in e for e in result.errors)


def test_pick_eligible_false_rejected(tmp_path, monkeypatch):
    _fresh_adp(monkeypatch)
    path, man = _write_incumbent(tmp_path)
    man["pick_eligible"] = False
    man["pick_eligibility_reason"] = "operator hold"
    path.with_name(path.name + ".manifest.json").write_text(json.dumps(man) + "\n")
    result = validate_pick_board_contract(
        path, now_utc=datetime(2026, 8, 28, 18, tzinfo=timezone.utc)
    )
    assert result.ok is False
    assert any("pick_eligible" in e for e in result.errors)


def test_sha_matches_exact_bytes(tmp_path):
    path, man = _write_incumbent(tmp_path)
    assert man["board_sha256"] == sha256_file(path)


def test_fse_true_flags_cannot_be_pick_eligible():
    created = datetime(2026, 8, 28, tzinfo=timezone.utc)
    with pytest.raises(BoardContractError):
        build_manifest(
            board_path=Path("output/board_2026.csv"),
            board_sha256="abc",
            forecast_identity=INCUMBENT_IDENTITY,
            forecast_identity_status="incumbent",
            pick_eligible=True,
            pick_eligibility_reason="x",
            created_at_utc=created,
            as_of_utc=created,
            prediction_columns={"e_ppg": "e_ppg", "e_games": "e_games", "e_points": "e_points"},
            promotion={"required": False, "status": "incumbent_locked", "decision_id": None},
            data_health=_fresh_health(fse_score_changed=True, fse_attached=True),
            forecast_identity_version="v1",
            n_rows=1,
        )


def test_empty_injury_health_warning_not_healthy(tmp_path, monkeypatch):
    _fresh_adp(monkeypatch)
    path, _ = _write_incumbent(tmp_path)
    result = validate_pick_board_contract(
        path, now_utc=datetime(2026, 8, 28, 18, tzinfo=timezone.utc)
    )
    text = format_validation_report(result, for_pick=True)
    assert "NOT a health" in text
    assert "stale_max_season_2024" in text or "depth_chart" in text


def test_stale_adp_blocks_adp_aware_pick(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "ppr_engine.board_contract.inspect_data_health",
        lambda **k: _fresh_health(adp_status="stale_over_72h"),
    )
    path, _ = _write_incumbent(tmp_path)
    result = validate_pick_board_contract(
        path, now_utc=datetime(2026, 8, 28, 18, tzinfo=timezone.utc), adp_aware=True
    )
    assert result.ok is False
    assert any("72-hour" in e for e in result.errors)


def test_allow_stale_is_not_a_bypass(tmp_path, monkeypatch):
    _fresh_adp(monkeypatch)
    path, _ = _write_incumbent(tmp_path)
    with pytest.raises(BoardContractError, match="not a contract"):
        authorize_pick_board(board_path=path, allow_stale=True)


def test_no_undocumented_pick_bypass():
    from ppr_engine import pick_dispatch
    from ppr_engine import board_contract

    src = Path(pick_dispatch.__file__).read_text() + Path(board_contract.__file__).read_text()
    assert "IGNORE_LOCK" not in src
    assert "PPR_FORCE_PICK" not in src
    assert "--force" not in src


def test_run_pick_consumes_authorized_incumbent(tmp_path, monkeypatch):
    _fresh_adp(monkeypatch)
    path, _ = _write_incumbent(tmp_path)
    monkeypatch.setattr(
        "ppr_engine.pick_dispatch.load_board_meta",
        lambda: {"n_teams": 8, "slot_policy_version": policy_version()},
    )
    monkeypatch.setattr("ppr_engine.pick_dispatch.OUTPUT_DIR", tmp_path)
    rec = run_pick(
        slot=1,
        overall=1,
        taken="Nobody",
        n_teams=8,
        write_replay=False,
        board_path=path,
        now_utc=datetime(2026, 8, 28, 18, tzinfo=timezone.utc),
    )
    assert rec.get("take")
    assert rec["authorization"]["manifest"]["forecast_identity"] == INCUMBENT_IDENTITY
    assert float(rec.get("take_e_ppg") or 0) in {12.0, 11.0}


def test_run_pick_blocks_legacy_board(tmp_path, monkeypatch):
    _fresh_adp(monkeypatch)
    path = tmp_path / "legacy.csv"
    _toy_rows().to_csv(path, index=False)
    monkeypatch.setattr(
        "ppr_engine.pick_dispatch.load_board_meta",
        lambda: {"n_teams": 8, "slot_policy_version": policy_version()},
    )
    with pytest.raises(BoardContractError):
        run_pick(slot=1, overall=1, taken="Nobody", board_path=path, write_replay=False)


def test_apply_cannot_claim_pick_without_manifest_authorization():
    src = (Path(__file__).resolve().parents[1] / "src" / "ppr_engine" / "apply_2026.py").read_text()
    assert "write_board_with_manifest" in src
    assert "assign_incumbent_and_ridge_display" in src


def test_promotion_evaluate_does_not_write_pick():
    d = evaluate(_pass_artifact())
    assert d.writes_pick_dispatch is False
    with pytest.raises(PromotionAuthorizationError):
        write_authorized_decision(_pass_artifact(forecast_identity=INCUMBENT_IDENTITY))


def test_fse_label_join_does_not_change_scores():
    from ppr_engine.fse_transcript_monitor import join_draft_prep_context

    board = _toy_rows().rename(columns={"name": "player_name"})
    board["player_id"] = board["player_id"]
    claims = pd.DataFrame(
        [
            {
                "player_id": "a",
                "player_name": "Alpha RB",
                "primary_claim_type": "injury",
                "current_alert": False,
                "verification_status": "no_official_source_found",
            }
        ]
    )
    before = board[["e_ppg", "e_games", "e_points"]].copy()
    ctx = join_draft_prep_context(board, claims)
    after = ctx[["e_ppg", "e_games", "e_points"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        before.reset_index(drop=True).astype(float),
        after.astype(float),
        check_dtype=False,
    )
    assert (ctx["score_changed_by_fse"] == False).all()  # noqa: E712
    assert (ctx["pick_changed_by_fse"] == False).all()  # noqa: E712


def test_board_contract_module_does_not_import_pick_dispatch():
    import ast

    from ppr_engine.paths import PACKAGE_DIR

    tree = ast.parse((PACKAGE_DIR / "board_contract.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "pick_dispatch" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            assert "pick_dispatch" not in (node.module or "")
            assert all(a.name != "pick_dispatch" for a in node.names)
