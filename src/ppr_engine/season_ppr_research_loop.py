"""Fail-closed season-PPR research loop. Display and measurement only.

Does not import pick_dispatch, draft_score, or slot_policy.
Does not write apply_2026 e_ppg / e_games / e_points.
Does not auto-tune rejected candidates. Eligible experiments only.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ppr_engine.config import APPLY_SEASON, LEAGUE_TEAMS
from ppr_engine.ingest import load_table
from ppr_engine.live_refresh_report import classify_payload
from ppr_engine.paths import CACHE_DIR, CONFIG_DIR, OUTPUT_DIR, REPORTS_DIR, ROOT, ensure_dirs
from ppr_engine.rookie_features import run_rookie_foundation
from ppr_engine.scoring_spec import assert_locked_scoring, scoring_hash
from ppr_engine.season_ppr_card import (
    INCUMBENT_ARM,
    PRODUCTION_ARM,
    attach_arm_predictions,
    load_panel,
)
from ppr_engine.season_ppr_failure_audit import PUBLISHED, reconfirm_published

MODEL_VERSION = "season_ppr_research_loop_2026.08.28"
REQUIRED_HASH = "dae0e05e986e5fe0"
REGISTRY_PATH = CONFIG_DIR / "season_ppr_candidate_registry.json"
DRIFT_ABS = 0.05
INTERVAL_STATUS_DEFAULT = "uncalibrated"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _pid(s: pd.Series) -> pd.Series:
    out = s.fillna("").astype(str).str.strip()
    return out.where(~out.str.lower().isin(["", "nan", "none", "<na>"]), other="")


def file_hash(path: Path, n: int = 16) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256(path.read_bytes())
    return h.hexdigest()[:n]


def load_registry() -> dict:
    if not REGISTRY_PATH.exists():
        raise FileNotFoundError(REGISTRY_PATH)
    return json.loads(REGISTRY_PATH.read_text())


def eligible_candidates(reg: dict) -> list[dict]:
    return [c for c in reg.get("candidates") or [] if str(c.get("status")) == "eligible"]


def phase_a_pytest(*, skip: bool) -> dict:
    if skip:
        return {"skipped": True, "passed": None, "returncode": None}
    print("  Phase A: pytest…", flush=True)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-q", "--tb=line"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    passed = proc.returncode == 0
    if not passed:
        print(proc.stdout[-2000:] if proc.stdout else "")
        print(proc.stderr[-2000:] if proc.stderr else "")
    return {"skipped": False, "passed": passed, "returncode": proc.returncode}


def phase_a_integrity() -> dict:
    checks = []

    def add(name, ok, finding, severity="blocker"):
        checks.append(
            {
                "check_name": name,
                "pass_fail": "pass" if ok else "fail",
                "finding": finding,
                "severity": severity if not ok else "info",
            }
        )

    add("scoring_hash", scoring_hash() == REQUIRED_HASH, scoring_hash())
    try:
        from ppr_engine.silent_fill_evals import apply_allowlist, scan_package, unallowlisted_flags

        flags = unallowlisted_flags(apply_allowlist(scan_package()))
        add("silent_fill_unallowlisted", len(flags) == 0, f"n={len(flags)}")
    except Exception as exc:  # noqa: BLE001
        add("silent_fill_unallowlisted", False, f"error:{exc}")
    add("incumbent_is_prior", INCUMBENT_ARM == "prior_ppg_x_bins", INCUMBENT_ARM)
    add("production_is_ridge_not_incumbent", PRODUCTION_ARM == "ridge_x_bins", PRODUCTION_ARM)
    panel = None
    try:
        panel = attach_arm_predictions(load_panel())
        dups = int(panel.duplicated(["player_id", "season"]).sum())
        add("unique_player_season_panel", dups == 0, f"dups={dups}")
    except Exception as exc:  # noqa: BLE001
        add("unique_player_season_panel", False, str(exc))
    critical_fail = any(c["pass_fail"] == "fail" and c["severity"] == "blocker" for c in checks)
    # silent fill fail is blocker
    for c in checks:
        if c["check_name"] == "silent_fill_unallowlisted" and c["pass_fail"] == "fail":
            critical_fail = True
    return {"checks": checks, "critical_fail": critical_fail, "panel": panel}


def phase_b_benchmark(panel: pd.DataFrame) -> dict:
    rec = reconfirm_published(panel)
    row = {
        "generated_utc": utc_now().isoformat(),
        "model_version": MODEL_VERSION,
        "scoring_hash": scoring_hash(),
        "oos_audit_hash": file_hash(OUTPUT_DIR / "ppr_prediction_audit_oos.csv"),
        "n": rec["n"],
        "prior_season_mae": rec["prior_season_mae"],
        "ridge_season_mae": rec["ridge_season_mae"],
        "prior_ppg_mae": rec["prior_ppg_mae"],
        "ridge_ppg_mae": rec["ridge_ppg_mae"],
        "v4_ppg_mae": rec["v4_ppg_mae"],
        "v6a_ppg_mae": rec["v6a_ppg_mae"],
        "oracle_games_mae": rec["oracle_games_mae"],
        "oracle_ppg_mae": rec["oracle_ppg_mae"],
        "stable": rec["stable"],
        "drift": "; ".join(rec.get("drift") or []) or "none",
        "incumbent_arm": INCUMBENT_ARM,
        "display_arm": PRODUCTION_ARM,
        "season_ppr_more_accurate_than_incumbent_by_ci": False,
        "picks_affected": False,
    }
    hist_path = OUTPUT_DIR / "season_ppr_benchmark_history.csv"
    hist = pd.read_csv(hist_path) if hist_path.exists() else pd.DataFrame()
    hist = pd.concat([hist, pd.DataFrame([row])], ignore_index=True)
    hist.to_csv(hist_path, index=False)
    return {"reconfirm": rec, "row": row, "history_n": int(len(hist))}


def phase_c_select(reg: dict) -> list[dict]:
    elig = eligible_candidates(reg)
    for c in elig:
        if not c.get("precise_failure_mechanism") or not c.get("point_in_time_source_and_coverage"):
            c["_invalid"] = True
    return [c for c in elig if not c.get("_invalid")]


def phase_d_run_eligible(cands: list[dict], as_of: str) -> list[dict]:
    """Isolated walk-forward experiments. None on first loop — by design."""
    results = []
    for c in cands:
        # Safety: refuse frozen-matrix complexity and rejected families.
        cid = str(c.get("candidate_id") or "")
        if cid.startswith("REJ-") or cid.startswith("BLK-"):
            results.append({"candidate_id": cid, "disposition": "blocked", "reason": "not_eligible_status"})
            continue
        results.append(
            {
                "candidate_id": cid,
                "disposition": "not_implemented",
                "reason": "eligible_runner_requires_a_named_module; none registered",
                "as_of": as_of,
            }
        )
    return results


def source_freshness_ledger(as_of: str) -> pd.DataFrame:
    rows = []
    mapping = [
        ("injuries_2026", CACHE_DIR / "injuries.parquet", False, "official_injury_report", "e_games_multiplier_candidate"),
        ("depth_charts", CACHE_DIR / "depth_charts.parquet", False, "depth_chart", "role_remap_candidate"),
        ("rosters", CACHE_DIR / "rosters.parquet", False, "transaction", "label_only"),
        ("draft_picks", CACHE_DIR / "draft_picks.parquet", False, "draft", "label_only"),
        ("feature_matrix", CACHE_DIR / "feature_matrix.parquet", True, "derived", "label_only"),
        ("adp", OUTPUT_DIR / "board_2026_8.csv", False, "adp", "label_only"),
    ]
    for name, path, static, source_type, effect in mapping:
        missing = not path.exists()
        df = None
        try:
            if name in {"injuries_2026", "depth_charts", "rosters", "draft_picks", "feature_matrix"}:
                key = "injuries" if name == "injuries_2026" else name
                if name == "injuries_2026":
                    try:
                        raw = load_table("injuries")
                        raw["season"] = pd.to_numeric(raw.get("season"), errors="coerce")
                        df = raw[raw["season"] == APPLY_SEASON]
                    except FileNotFoundError:
                        df = pd.DataFrame()
                        missing = True
                else:
                    df = load_table(key)
            elif path.exists() and path.suffix == ".csv":
                df = pd.read_csv(path)
        except FileNotFoundError:
            missing = True
            df = pd.DataFrame()
        status, through = classify_payload(name, df, file_missing=missing, static=static)
        n = 0 if df is None else int(len(df))
        pit = "yes" if status in {"live", "static_by_design"} else "no"
        if name == "injuries_2026" and status == "fetched_empty":
            pit = "no"
        if name == "depth_charts" and "stale" in status:
            pit = "no"
        rows.append(
            {
                "source_name": name,
                "source_type": source_type,
                "published_at_or_as_of": through or "",
                "fetched_at": utc_now().isoformat(),
                "data_current_through": through or "",
                "coverage_start": "",
                "coverage_end": "",
                "row_count": n,
                "freshness_status": status,
                "point_in_time_valid_for_forecast": pit,
                "allowed_effect_type": effect if status == "live" else "label_only",
                "forecast_as_of": as_of,
                "mtime_is_not_freshness": True,
            }
        )
    return pd.DataFrame(rows)


def build_current_board(as_of: str, freshness: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    prod = pd.read_csv(OUTPUT_DIR / "board_2026_8.csv")
    defn = OUTPUT_DIR / "definitive_player_board.csv"
    d = pd.read_csv(defn) if defn.exists() else pd.DataFrame()
    prod["player_id"] = _pid(prod["player_id"])
    if not d.empty:
        d["player_id"] = _pid(d["player_id"])
        extra = d[
            [
                c
                for c in [
                    "player_id",
                    "p10_e_points",
                    "p50_e_points",
                    "p90_e_points",
                    "data_completeness_tier",
                    "dominant_uncertainty_driver",
                    "residual_source",
                ]
                if c in d.columns
            ]
        ]
        prod = prod.merge(extra, on="player_id", how="left")
    g = pd.to_numeric(prod.get("e_games"), errors="coerce")
    prior = pd.to_numeric(prod.get("prev_ppg", prod.get("ppg_prior")), errors="coerce")
    prod["incumbent_veteran_season_ppr"] = prior * g
    prod["display_ridge_season_ppr"] = pd.to_numeric(prod.get("e_points"), errors="coerce")
    # Honest display: live identity stays ridge; incumbent is shown beside it. Not a swap.
    prod["expected_season_ppr"] = prod["display_ridge_season_ppr"]
    prod["e_ppg_when_active"] = pd.to_numeric(prod.get("e_ppg"), errors="coerce")
    prod["season_ppr_interval_lower"] = prod.get("p10_e_points")
    prod["season_ppr_interval_median"] = prod.get("p50_e_points", prod["expected_season_ppr"])
    prod["season_ppr_interval_upper"] = prod.get("p90_e_points")
    prod["interval_status"] = INTERVAL_STATUS_DEFAULT
    prod["forecast_as_of"] = as_of
    inj_row = freshness[freshness["source_name"].eq("injuries_2026")]
    inj_status = str(inj_row["freshness_status"].iloc[0]) if len(inj_row) else "unknown"
    prod["injury_or_eligibility_status"] = (
        "label_only_fetched_empty" if inj_status == "fetched_empty" else f"label_only_{inj_status}"
    )
    overlay = prod.get("overlay_applied_to_e_games", pd.Series(False, index=prod.index))
    prod["overlay_applied_to_e_games"] = overlay
    prod["role_summary"] = prod.get("archetype", "")
    prod["role_scenario_if_applicable"] = np.where(
        pd.to_numeric(prod.get("years_exp"), errors="coerce").fillna(99).eq(0),
        "rookie_unweighted_scenarios_see_rookie_forecast_board",
        "",
    )
    reasons = prod.get("confidence_reasons", pd.Series("", index=prod.index)).astype(str)
    flags = []
    for i in prod.index:
        bits = []
        tc = prod.at[i, "team_change"] if "team_change" in prod.columns else False
        if str(tc).lower() in {"true", "1"} or tc is True:
            bits.append("team_change")
        ac = prod.at[i, "adp_vs_roster_conflict"] if "adp_vs_roster_conflict" in prod.columns else False
        if str(ac).lower() in {"true", "1"} or ac is True:
            bits.append("adp_roster_conflict")
        bits.append(reasons.at[i] if pd.notna(reasons.at[i]) else "")
        flags.append(";".join(x for x in bits if x and x != "nan"))
    prod["major_uncertainty_sources"] = flags
    prod["source_freshness_summary"] = f"injuries={inj_status}; intervals={INTERVAL_STATUS_DEFAULT}"
    prod["model_version"] = MODEL_VERSION
    prod["scoring_hash"] = scoring_hash()
    prod["NFL_team"] = prod.get("team")
    prod["player_name"] = prod.get("name")
    prod["position"] = prod.get("pos")
    prod["data_completeness_tier"] = prod.get("data_completeness", prod.get("data_completeness_tier", ""))
    prod["team_change_flag"] = prod.get("team_change", False)
    prod["roster_adp_conflict_flag"] = prod.get("adp_vs_roster_conflict", False)
    cols = [
        "player_id",
        "player_name",
        "position",
        "NFL_team",
        "adp",
        "forecast_as_of",
        "e_ppg_when_active",
        "e_games",
        "expected_season_ppr",
        "incumbent_veteran_season_ppr",
        "display_ridge_season_ppr",
        "season_ppr_interval_lower",
        "season_ppr_interval_median",
        "season_ppr_interval_upper",
        "interval_status",
        "data_completeness_tier",
        "team_change_flag",
        "roster_adp_conflict_flag",
        "injury_or_eligibility_status",
        "overlay_applied_to_e_games",
        "role_summary",
        "role_scenario_if_applicable",
        "major_uncertainty_sources",
        "source_freshness_summary",
        "model_version",
        "scoring_hash",
    ]
    out = prod[[c for c in cols if c in prod.columns]].copy()
    prev_path = OUTPUT_DIR / "current_season_ppr_board.csv"
    changelog = []
    if prev_path.exists():
        prev = pd.read_csv(prev_path)
        prev["player_id"] = _pid(prev["player_id"])
        merged = out.merge(prev[["player_id", "expected_season_ppr"]], on="player_id", how="outer", suffixes=("", "_prev"))
        for _, r in merged.iterrows():
            a = r.get("expected_season_ppr")
            b = r.get("expected_season_ppr_prev")
            if pd.isna(a) and pd.notna(b):
                changelog.append({"player_id": r["player_id"], "change": "dropped", "as_of": as_of})
            elif pd.notna(a) and pd.isna(b):
                changelog.append({"player_id": r["player_id"], "change": "added", "as_of": as_of})
            elif pd.notna(a) and pd.notna(b) and abs(float(a) - float(b)) > 0.05:
                changelog.append(
                    {
                        "player_id": r["player_id"],
                        "change": "expected_season_ppr_delta",
                        "delta": float(a) - float(b),
                        "as_of": as_of,
                    }
                )
    else:
        changelog.append({"player_id": "", "change": "first_board_write", "n": int(len(out)), "as_of": as_of})
    clog = pd.DataFrame(changelog)
    return out, clog


def recovery_plan_from_registry(reg: dict) -> pd.DataFrame:
    rows = []
    pri = 1
    rows.append(
        {
            "priority": pri,
            "proposal": "Keep prior_ppg × bins as veteran season-PPR incumbent; freeze EP_FEATURES",
            "failure_mechanism": "volume/efficiency/age displacement of prev_ppg",
            "required_data": "none",
            "data_status": "available",
            "smallest_falsifiable_test": "already measured",
            "incumbent": "prior_ppg × bins 45.05",
            "success_criterion": "n/a_policy",
            "recommendation": "no_eligible_experiment",
        }
    )
    for c in reg.get("candidates") or []:
        if c.get("status") not in {"blocked", "proposed", "eligible"}:
            continue
        pri += 1
        rows.append(
            {
                "priority": pri,
                "proposal": c.get("candidate_id"),
                "failure_mechanism": c.get("precise_failure_mechanism"),
                "required_data": c.get("feature_or_data_definition"),
                "data_status": c.get("status"),
                "smallest_falsifiable_test": c.get("pre_registered_success_criteria"),
                "incumbent": c.get("base_model_and_incumbent"),
                "success_criterion": c.get("pre_registered_success_criteria"),
                "recommendation": c.get("next_action"),
            }
        )
    return pd.DataFrame(rows)


def write_reports(ctx: dict) -> None:
    rec = ctx["benchmark"]["reconfirm"]
    elig = ctx["eligible"]
    pytest_ok = ctx["pytest"].get("passed")
    pytest_txt = "skipped" if ctx["pytest"].get("skipped") else ("passed" if pytest_ok else "FAILED")
    stop = ctx["stop_reason"]
    rook = ctx["rookie"]
    inc = rook.get("incumbent") or {}
    inc_mae = inc.get("mae")
    inc_mae_s = f"{float(inc_mae):.2f}" if inc_mae is not None and np.isfinite(float(inc_mae)) else "n/a"
    fresh = ctx["freshness"]
    inj = fresh[fresh["source_name"].eq("injuries_2026")]
    inj_s = str(inj["freshness_status"].iloc[0]) if len(inj) else "unknown"
    dc = fresh[fresh["source_name"].eq("depth_charts")]
    dc_s = str(dc["freshness_status"].iloc[0]) if len(dc) else "unknown"
    n_elig = len(elig)
    by_status = ctx["status_counts"]
    md = f"""# Continuous Season-PPR Research Status

Generated {ctx['generated_utc']}. Loop `{MODEL_VERSION}`. Scoring lock `ppr_8team_v1` hash `{scoring_hash()}`. As-of `{ctx['as_of']}`.

## Direct status

| Question | Answer |
|---|---|
| Is the season-PPR forecast more accurate than the incumbent, proven by CI? | **No.** Incumbent prior×bins MAE **{rec['prior_season_mae']:.2f}**. Live ridge×bins **{rec['ridge_season_mae']:.2f}**. No eligible candidate ran. |
| Is uncertainty calibrated at the displayed granularity? | **No.** `interval_status=uncalibrated` (P4 coverage failed). Not labeled confidence. |
| Which inputs are current / stale / empty? | Injuries 2026: **{inj_s}**. Depth charts: **{dc_s}**. Empty injury is not health. |
| Did any change affect picks, or only the display board? | **Neither pick nor display identity swapped.** Research board shows ridge as live display and prior×bins as veteran incumbent side-by-side. |
| Did all tests pass? | Phase A pytest: **{pytest_txt}**. Integrity critical_fail={ctx['integrity']['critical_fail']}. |

{stop}

## Benchmark (matched veterans)

| Arm | Season-PPR MAE | Isolated PPG MAE | Role |
|---|---:|---:|---|
| prior_ppg × bins | {rec['prior_season_mae']:.2f} | {rec['prior_ppg_mae']:.3f} | **incumbent** |
| ridge × bins | {rec['ridge_season_mae']:.2f} | {rec['ridge_ppg_mae']:.3f} | live display identity (worse) |
| v4 / v6a PPG | n/a (do not × bins-claim) | {rec['v4_ppg_mae']:.3f} / {rec['v6a_ppg_mae']:.3f} | isolated PPG only; P2 season CI includes 0 |
| oracle games / oracle PPG | {rec['oracle_games_mae']:.2f} / {rec['oracle_ppg_mae']:.2f} | — | remaining-error floors |

Stable vs published lock: **{rec['stable']}**. Drift: `{rec.get('drift') or 'none'}`. n={rec['n']}.

Four artifacts remain separate: rate, availability, season-PPR product, draft-decision titles. Slot-1 title 26.7% vs ADP 20.0% CI includes 0; pooled 9.2% vs 12.5% CI includes 0.

## Candidate registry

Status counts: {by_status}

Eligible this run: **{n_elig}**. The loop does not invent an experiment to stay busy.

Blocked (need new PIT data): charted routes replacing snap proxy; official 2026 depth-chart remap; college box scores; YBC/YAC decomposition; official injury score writes.

Rejected (do not retry): volume/efficiency/age on prior PPG; v4/v6a × bins; trees on frozen matrix; raw xFP; generic OC; vacated-volume shrink; hazard as fifth arm; conformal-as-confidence.

## Rookie program

College production ingested: **{rook.get('college_ingested')}**. 2026 board rows tagged years_exp=0 / unmatched / missing prior PPG: **{rook.get('n_2026_rookies')}** (includes 2025 draftees still labeled 0 on the apply board — not a 2026-only draft class).

Draft-capital incumbent (historical first-year walk-forward pos×round mean season PPR): n={inc.get('n')} MAE={inc_mae_s}. Join of historical GSIS to draft_picks is incomplete, so this is close to a **position mean**. It is the **rookie incumbent definition**, not a claim that college data improved anything.

## Next action

Do not add collinear features to `EP_FEATURES`. Do not buy routes until overlap seasons, as-of snapshots, and cost are known. Do not synthesize 2026 injuries. Re-run `uv run ppr-engine season-ppr-research-loop --league 8` when a registry row is legitimately flipped to `eligible` with a PIT source.
"""
    (REPORTS_DIR / "continuous_season_ppr_research_status.md").write_text(md)

    live = f"""# Live Information Status

Generated {ctx['generated_utc']}. As-of `{ctx['as_of']}`.

**Direct:** 2026 official injuries are **{inj_s}** — not a health certificate. Overlay remains fail-closed (`overlay_gate.passed=false`). Depth charts **{dc_s}**. Transactions/roster identity stay **label-only**. Camp/rumors stay **label-only**. Undated items never enter the bus.

A daily refresh can make the board more transparent without making the point estimate more precise. This run did **not** write e_ppg, e_games, e_points, DraftScore, or pick.

See `output/source_freshness_ledger.csv`. File mtime is not freshness.
"""
    (REPORTS_DIR / "live_information_status.md").write_text(live)

    rook_md = f"""# Rookie Forecasting Methodology

Generated {ctx['generated_utc']}. `{rook.get('generated_utc')}`.

**Direct:** There is **no** validated college-to-NFL model. College box scores are not ingested. `BLK-college-rookie-production` stays blocked.

## Architecture

Separate store: `src/ppr_engine/rookie_features.py`. Lineage: `output/rookie_feature_lineage.csv`. 2026 board: `output/rookie_forecast_board.csv`.

Rookies are not scored against veteran `prior_ppg`. The incumbent is walk-forward **position × draft-round mean of historical first-year NFL season PPR**.

Historical incumbent MAE: n={inc.get('n')} MAE={inc_mae_s} (draft-round join on historical first-year rows is incomplete; closer to a position mean until the crosswalk is denser).

## What is observed vs inferred for 2026

Observed when GSIS matches: draft round/overall, NFL team, ADP. Inferred: role scenarios are **unweighted labels** (conservative / central / opportunity) with no post-Week-1 leakage. Missing: college market shares, competition adjustment, official 2026 depth-chart role.

Unmatched ADP names remain incomplete. Do not treat a positional fallback on the live ridge board as a player-specific forecast.

## Gate

A future college model must beat this draft-capital incumbent by position and draft-capital tier with CIs, remain walk-forward by class, and stay research-only until that gate. Neural nets are out of scope.
"""
    (REPORTS_DIR / "rookie_forecasting_methodology.md").write_text(rook_md)
    none_md = f"""# Season-PPR Accuracy Iteration NONE

Generated {ctx['generated_utc']}. As-of `{ctx['as_of']}`.

**Disposition: no experiment ran.** Pre-registration requires an `eligible` registry row with a named failure slice and a point-in-time-valid source. The registry currently contains only rejected and blocked entries. Running an unregistered model would be p-hacking.

Incumbent remains prior_ppg × bins MAE {rec['prior_season_mae']:.2f} (n={rec['n']}). Live ridge × bins MAE {rec['ridge_season_mae']:.2f}.
"""
    (REPORTS_DIR / "season_ppr_accuracy_iteration_NONE.md").write_text(none_md)


def run_season_ppr_research_loop(
    *,
    n_teams: int = LEAGUE_TEAMS,
    as_of: str | None = None,
    skip_pytest: bool = False,
) -> dict:
    ensure_dirs()
    assert_locked_scoring(where="season_ppr_research_loop")
    as_of = as_of or utc_now().strftime("%Y-%m-%d")
    print(f"  research loop as-of {as_of} league={n_teams}", flush=True)

    pytest_res = phase_a_pytest(skip=skip_pytest)
    if pytest_res.get("passed") is False:
        raise SystemExit("Phase A pytest failed; modeling iteration stopped.")

    integrity = phase_a_integrity()
    if integrity["critical_fail"]:
        (OUTPUT_DIR / "research_loop_phase_a_failure.json").write_text(
            json.dumps(integrity["checks"], indent=2, default=str)
        )
        raise SystemExit("Phase A integrity failed; modeling iteration stopped.")

    panel = integrity.get("panel")
    if panel is None:
        panel = attach_arm_predictions(load_panel())
    print("  Phase B: immutable benchmark…", flush=True)
    bench = phase_b_benchmark(panel)
    if not bench["reconfirm"].get("stable"):
        print(f"  DRIFT: {bench['reconfirm'].get('drift')}", flush=True)
        # Drift stops candidate comparison, not the measurement loop.
    print("  Phase C: registry…", flush=True)
    reg = load_registry()
    # Persist a copy under output/ as the machine-readable ledger snapshot.
    (OUTPUT_DIR / "season_ppr_candidate_registry.json").write_text(json.dumps(reg, indent=2))
    elig = phase_c_select(reg)
    print(f"  eligible candidates: {len(elig)}", flush=True)
    print("  Phase D: experiments…", flush=True)
    exp = phase_d_run_eligible(elig, as_of)
    print("  Phase E: freshness, boards, rookies…", flush=True)
    freshness = source_freshness_ledger(as_of)
    freshness.to_csv(OUTPUT_DIR / "source_freshness_ledger.csv", index=False)
    board, clog = build_current_board(as_of, freshness)
    board.to_csv(OUTPUT_DIR / "current_season_ppr_board.csv", index=False)
    clog.to_csv(OUTPUT_DIR / "current_season_ppr_change_log.csv", index=False)
    rook = run_rookie_foundation(pd.read_csv(OUTPUT_DIR / "board_2026_8.csv"))
    plan = recovery_plan_from_registry(reg)
    plan.to_csv(OUTPUT_DIR / "season_ppr_recovery_plan.csv", index=False)

    counts: dict[str, int] = {}
    for c in reg.get("candidates") or []:
        counts[str(c.get("status"))] = counts.get(str(c.get("status")), 0) + 1

    if len(elig) == 0:
        stop = (
            "**Stop condition met:** No eligible candidate remains with a named failure "
            "mechanism and valid point-in-time data. "
            "No validated route to a more accurate season-PPR forecast exists with the "
            "current point-in-time data. This is an acceptable conclusion. Standards were not lowered."
        )
    else:
        stop = f"{len(elig)} eligible candidate(s) selected; see experiment rows."

    loop_status = pd.DataFrame(
        [
            {
                "as_of": as_of,
                "generated_utc": utc_now().isoformat(),
                "pytest": pytest_res.get("passed") if not pytest_res.get("skipped") else "skipped",
                "integrity_critical_fail": integrity["critical_fail"],
                "benchmark_stable": bench["reconfirm"].get("stable"),
                "n_eligible": len(elig),
                "n_experiments": len(exp),
                "season_ppr_beaten_by_ci": False,
                "intervals_calibrated": False,
                "picks_affected": False,
                "stop_reason": stop,
                "scoring_hash": scoring_hash(),
                "model_version": MODEL_VERSION,
            }
        ]
    )
    loop_status.to_csv(OUTPUT_DIR / "research_loop_status.csv", index=False)

    ctx = {
        "generated_utc": utc_now().strftime("%Y-%m-%d %H:%M UTC"),
        "as_of": as_of,
        "pytest": pytest_res,
        "integrity": integrity,
        "benchmark": bench,
        "eligible": elig,
        "experiments": exp,
        "freshness": freshness,
        "rookie": rook,
        "stop_reason": stop,
        "status_counts": counts,
        "n_board": int(len(board)),
    }
    write_reports(ctx)
    print(f"  wrote reports/continuous_season_ppr_research_status.md", flush=True)
    return ctx
