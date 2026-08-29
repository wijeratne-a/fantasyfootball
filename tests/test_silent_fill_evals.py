"""Silent-fill evals 1.1–1.4 wired into the standard pytest suite.

These run every `uv run pytest tests/` invocation. There is no optional path.
"""

from __future__ import annotations

import json

from ppr_engine.paths import CONFIG_DIR, OUTPUT_DIR, PACKAGE_DIR
from ppr_engine.silent_fill_evals import (
    SYNTHETIC_INJURY_POST_FIX,
    SYNTHETIC_INJURY_PRE_FIX,
    SYNTHETIC_RB_POST_FIX,
    SYNTHETIC_RB_PRE_FIX,
    draftscore_uses_only_e_ppg_z,
    join_match_rate_report,
    match_rate_failures,
    monotonicity_board,
    monotonicity_failures,
    monotonicity_from_delta_file,
    monotonicity_from_factors,
    retroactive_validation,
    run_all,
    scan_source,
    unallowlisted_flags,
)

FROZEN = {"model.py", "draft_score.py", "slot_policy.py", "live_status.py", "pick_dispatch.py"}


def test_eval_11_synthetic_injury_pre_fix_is_flagged():
    rows = scan_source(SYNTHETIC_INJURY_PRE_FIX, file_path="synthetic_injury_pre_fix.py")
    kinds = {r["check_type"] for r in rows if r["status"] == "flagged"}
    assert "left_join_unmarked_return" in kinds


def test_eval_11_synthetic_rb_pre_fix_is_flagged():
    rows = scan_source(SYNTHETIC_RB_PRE_FIX, file_path="synthetic_rb_pre_fix.py")
    cols = {r["filled_column"] for r in rows if r["status"] == "flagged"}
    assert "rb_carry_share" in cols or "backfield_touch_share" in cols


def test_eval_11_synthetic_post_fix_is_clean():
    inj = [r for r in scan_source(SYNTHETIC_INJURY_POST_FIX) if r["status"] == "flagged"]
    rb = [r for r in scan_source(SYNTHETIC_RB_POST_FIX) if r["status"] == "flagged"]
    assert inj == []
    assert rb == []


def test_eval_12_synthetic_bin_nan_without_intent_is_flagged():
    rows = scan_source(SYNTHETIC_INJURY_PRE_FIX)
    assert any(r["check_type"] == "binning_nan_handling" and r["status"] == "flagged" for r in rows)


def test_eval_12_synthetic_bin_nan_with_intent_passes():
    rows = scan_source(SYNTHETIC_INJURY_POST_FIX)
    bins = [r for r in rows if r["check_type"] == "binning_nan_handling"]
    assert bins
    assert all(r["status"] == "passed" for r in bins)


def test_eval_12_live_bin_injury_documents_nan_intent():
    src = (PACKAGE_DIR / "availability.py").read_text()
    rows = scan_source(src, file_path="availability.py")
    inj = [r for r in rows if r["join_variable"] == "_bin_injury"]
    assert inj
    assert all(r["status"] == "passed" for r in inj)


def test_eval_13_match_rates_within_baseline_or_explained():
    report = join_match_rate_report()
    fails = match_rate_failures(report)
    assert not fails, "\n".join(fails)
    inj = report[report.feature_name.eq("injury_out_weeks")].iloc[0]
    assert float(inj["current_match_rate"]) == 1.0
    assert str(inj["explained"]) == "yes"


def test_eval_14_synthetic_unk_below_zero_fails():
    rows = monotonicity_from_factors({"0": 1.15, "1-3": 1.0, "4+": 0.80, "unk": 0.877})
    unk = next(r for r in rows if r["bin_or_category"] == "unk_vs_0")
    assert unk["monotonic"] == "no"


def test_eval_14_synthetic_healthy_order_passes():
    rows = monotonicity_from_factors({"0": 1.078, "1-3": 1.0, "4+": 0.80})
    assert all(r["monotonic"] == "yes" for r in rows)


def test_eval_14_pre_fix_delta_file_is_inverted():
    rows = monotonicity_from_delta_file()
    pre = next(r for r in rows if r["bin_or_category"] == "pre_fix_never_listed_vs_explicit_0")
    assert pre["monotonic"] == "no"
    post = next(r for r in rows if r["bin_or_category"] == "post_fix_never_listed_vs_explicit_0")
    assert post["monotonic"] == "yes"


def test_eval_14_current_board_has_no_veteran_unk():
    import pandas as pd
    from ppr_engine.paths import OUTPUT_DIR

    board = pd.read_csv(OUTPUT_DIR / "board_2026_8.csv")
    report = monotonicity_board(board)
    fails = monotonicity_failures(report, include_pre_fix=False)
    assert not fails, "\n".join(fails)


def test_allowlist_entries_have_justification():
    data = json.loads((CONFIG_DIR / "silent_fill_allowlist.json").read_text())
    assert data["entries"]
    for e in data["entries"]:
        assert e.get("justification", "").strip(), e
        assert e.get("file_path")
        assert e.get("check_type")


def test_unallowlisted_static_flags_are_zero_and_artifacts_written():
    result = run_all(write=True)
    assert result["unallowlisted"] == [], "\n".join(result["unallowlisted"])
    assert result["rate_failures"] == [], "\n".join(result["rate_failures"])
    assert result["mono_failures"] == [], "\n".join(result["mono_failures"])
    for name in (
        "silent_fill_scan.csv",
        "join_match_rate_report.csv",
        "monotonicity_check.csv",
        "eval_retroactive_validation.csv",
        "part3_new_fills_found.csv",
    ):
        assert (OUTPUT_DIR / name).exists(), name


def test_retroactive_validation_catches_both_historical_bugs():
    retro = retroactive_validation()
    assert (retro["synthetic_test_passes"] == "yes").all(), retro.to_string(index=False)
    inj = retro.set_index("eval_name")["would_have_caught_injury_bug"]
    rb = retro.set_index("eval_name")["would_have_caught_rb_touch_share_bug"]
    assert inj["1.1_left_join_fillna"] == "yes"
    assert inj["1.2_binning_nan_handling"] == "yes"
    assert inj["1.4_monotonicity"] == "yes"
    assert rb["1.1_left_join_fillna"] == "yes"
    assert rb["1.3_join_match_rate"] == "yes"


def test_draftscore_delta_is_e_ppg_z_only():
    info = draftscore_uses_only_e_ppg_z()
    assert info["has_e_ppg_z_arg"] is True
    assert info["uses_e_ppg_z"] is True
    assert info["uses_e_games"] is False
    assert info["uses_e_points"] is False
    assert info["uses_prev_injury_out_weeks"] is False


def test_frozen_production_files_have_no_unallowlisted_flags():
    result = run_all(write=False)
    scan = result["scan"]
    if scan is None or scan.empty:
        return
    frozen_flags = scan[scan.file_path.isin(FROZEN) & scan.status.eq("flagged")]
    assert frozen_flags.empty, frozen_flags.to_string(index=False)
