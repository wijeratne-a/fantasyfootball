"""P4 walk-forward conformal intervals for display season-PPR.

Research/display. Does not import pick_dispatch. Does not write Spec A,
DraftScore, slot policy, overlay, or live e_ppg.

Method choice (feasibility, then simplest that is walk-forward validatable):

- Quantile regression (linear or tree): extra fitted models per quantile, would
  need a linear-vs-tree bake-off, no finite-sample coverage guarantee. Ruled out
  as the first ship.
- Hierarchical/Bayesian from P1 hazard: would reintroduce a championship-rejected
  games model as a live uncertainty source. Out of scope (P1 closed; this task
  must not reopen hazard).
- Split conformal on walk-forward residuals, calibration = seasons < year:
  tractable, coverage is the pass criterion, time-aware so we do not assume
  global exchangeability across a non-stationary panel. Chosen.

Point center: the LIVE displayed identity (ridge e_ppg × bins e_games =
pred_prod_points). P2 found this loses to prior_ppg × bins (45.05) and forbade
implementing that swap here. Intervals that do not contain the number on the
board are dishonest. Coverage around prior_ppg × bins is reported as a
sensitivity, not as the shipped center.

P10(ppg)×P10(games) is forbidden; intervals are on the joint season-PPR residual.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ppr_engine.config import BACKTEST_SEASONS, MIN_GAMES, SKILL_POSITIONS
from ppr_engine.ingest import load_table
from ppr_engine.paths import OUTPUT_DIR, ensure_dirs
from ppr_engine.scoring_spec import assert_locked_scoring, scoring_hash
from ppr_engine.team_change_remap import flag_historical_team_change
from ppr_engine.trust_flags import downgrade_completeness_tier

MODEL_VERSION = "conformal_intervals_2026.08.27"
REQUIRED_HASH = "dae0e05e986e5fe0"
NOMINAL_P10 = 0.10
NOMINAL_P90 = 0.10
TOL_LO = 0.07
TOL_HI = 0.13
MIN_SLICE_N = 80
CENTER_COL = "pred_prod_points"
SENSITIVITY_CENTER = "pred_prior_x_egames"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _pid(s: pd.Series) -> pd.Series:
    out = s.fillna("").astype(str).str.strip()
    return out.where(~out.str.lower().isin(["", "nan", "none", "<na>"]), other="")


def conformal_quantile(x: np.ndarray, p: float) -> float:
    """Finite-sample split-conformal quantile. x is the calibration residual."""
    v = np.sort(np.asarray(x, dtype=float))
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0
    n = int(v.size)
    k = int(np.ceil((n + 1) * p) - 1)
    k = min(n - 1, max(0, k))
    return float(v[k])


def historical_completeness(df: pd.DataFrame) -> pd.Series:
    """Join/sample completeness, not interval calibration. Same holes as the board."""
    n = len(df)
    pid_ok = _pid(df["player_id"]).ne("") if "player_id" in df.columns else pd.Series(False, index=df.index)
    pos = df["pos"].astype(str) if "pos" in df.columns else pd.Series("", index=df.index)
    ts = pd.to_numeric(df.get("prev_target_share"), errors="coerce") if "prev_target_share" in df.columns else pd.Series(np.nan, index=df.index)
    vac = pd.to_numeric(df.get("vacated_target_share"), errors="coerce") if "vacated_target_share" in df.columns else pd.Series(np.nan, index=df.index)
    tch = pd.to_numeric(df.get("prev_backfield_touch_share"), errors="coerce") if "prev_backfield_touch_share" in df.columns else pd.Series(np.nan, index=df.index)
    role_missing = pos.isin(["WR", "TE"]) & ts.isna() & vac.isna()
    role_missing = role_missing | (pos.eq("RB") & tch.isna() & vac.isna())
    short = df["short_sample"].fillna(False) if "short_sample" in df.columns else pd.Series(False, index=df.index)
    if not pd.api.types.is_bool_dtype(short):
        short = short.astype(str).str.lower().isin(["true", "1", "yes"])
    tier = pd.Series(["high"] * n, index=df.index)
    tier = tier.where(~short, other="medium")
    tier = tier.where(pid_ok & ~role_missing, other="low")
    movers = df["team_change"].fillna(False) if "team_change" in df.columns else pd.Series(False, index=df.index)
    if not pd.api.types.is_bool_dtype(movers):
        movers = movers.astype(str).str.lower().isin(["true", "1", "yes"])
    tier = pd.Series(
        [downgrade_completeness_tier(t) if bool(m) else t for t, m in zip(tier, movers)],
        index=df.index,
    )
    return tier


def load_interval_panel() -> pd.DataFrame:
    oos = pd.read_csv(OUTPUT_DIR / "ppr_prediction_audit_oos.csv")
    oos["player_id"] = _pid(oos["player_id"])
    oos["season"] = pd.to_numeric(oos["season"], errors="coerce")
    fm = load_table("feature_matrix")
    fm = flag_historical_team_change(fm)
    keep = [
        c
        for c in (
            "player_id",
            "season",
            "short_sample",
            "prev_target_share",
            "prev_backfield_touch_share",
            "vacated_target_share",
            "team_change",
        )
        if c in fm.columns
    ]
    fm["player_id"] = _pid(fm["player_id"])
    fm["season"] = pd.to_numeric(fm["season"], errors="coerce")
    out = oos.merge(fm[keep], on=["player_id", "season"], how="left")
    if "team_change" not in out.columns:
        out["team_change"] = False
    out["team_change"] = out["team_change"].fillna(False).astype(bool)
    out["season_ppr"] = pd.to_numeric(out["season_ppr"], errors="coerce")
    out[CENTER_COL] = pd.to_numeric(out[CENTER_COL], errors="coerce")
    out[SENSITIVITY_CENTER] = pd.to_numeric(out[SENSITIVITY_CENTER], errors="coerce")
    out["data_completeness"] = historical_completeness(out)
    out["resid"] = out["season_ppr"] - out[CENTER_COL]
    out["resid_prior"] = out["season_ppr"] - out[SENSITIVITY_CENTER]
    return out


def _q_for(cal: pd.DataFrame, *, movers: bool | None, pos: str | None, resid_col: str) -> tuple[float, float]:
    sub = cal
    if pos is not None:
        sub = sub[sub["pos"].astype(str).eq(pos)]
    if movers is True:
        sub = sub[sub["team_change"].fillna(False).astype(bool)]
    r = pd.to_numeric(sub[resid_col], errors="coerce").dropna()
    if len(r) < 30:
        r = pd.to_numeric(cal[resid_col], errors="coerce").dropna()
    return conformal_quantile(r.to_numpy(), 0.10), conformal_quantile(r.to_numpy(), 0.90)


def walkforward_intervals(panel: pd.DataFrame, *, resid_col: str = "resid", pred_col: str = CENTER_COL) -> pd.DataFrame:
    """For each year t, conformal quantiles from seasons < t. Team-change uses its own pool when n≥30."""
    years = [y for y in BACKTEST_SEASONS if y in set(panel["season"].dropna().astype(int))]
    parts = []
    for year in years:
        cal = panel[panel["season"] < year]
        hold = panel[panel["season"] == year].copy()
        if hold.empty or cal.empty:
            continue
        q10_all, q90_all = _q_for(cal, movers=None, pos=None, resid_col=resid_col)
        q10_m, q90_m = _q_for(cal, movers=True, pos=None, resid_col=resid_col)
        pos_q = {p: _q_for(cal, movers=None, pos=p, resid_col=resid_col) for p in SKILL_POSITIONS}
        p10 = np.full(len(hold), np.nan)
        p90 = np.full(len(hold), np.nan)
        pred = pd.to_numeric(hold[pred_col], errors="coerce").to_numpy()
        mover = hold["team_change"].fillna(False).astype(bool).to_numpy()
        pos = hold["pos"].astype(str).to_numpy()
        for i in range(len(hold)):
            q10, q90 = pos_q.get(pos[i], (q10_all, q90_all))
            if mover[i]:
                # Wider of position band and mover-specific band (honest minimum, coverage-driven).
                lo = min(q10, q10_m)
                hi = max(q90, q90_m)
            else:
                lo, hi = q10, q90
            p10[i] = pred[i] + lo if np.isfinite(pred[i]) else np.nan
            p90[i] = pred[i] + hi if np.isfinite(pred[i]) else np.nan
        hold["p10"] = np.maximum(p10, 0.0)
        hold["p90"] = np.maximum(p90, 0.0)
        hold["width"] = hold["p90"] - hold["p10"]
        parts.append(hold)
    if not parts:
        return panel.iloc[0:0].copy()
    return pd.concat(parts, ignore_index=True)


def _within(actual: float) -> str:
    if not np.isfinite(actual):
        return "no"
    return "yes" if TOL_LO <= actual <= TOL_HI else "no"


def coverage_table(wf: pd.DataFrame) -> pd.DataFrame:
    y = pd.to_numeric(wf["season_ppr"], errors="coerce")
    p10 = pd.to_numeric(wf["p10"], errors="coerce")
    p90 = pd.to_numeric(wf["p90"], errors="coerce")
    ok = y.notna() & p10.notna() & p90.notna()
    rows = []

    def add(position: str, tier: str, mask: pd.Series) -> None:
        m = ok & mask
        n = int(m.sum())
        if n < 1:
            return
        a10 = float((y[m] < p10[m]).mean())
        a90 = float((y[m] > p90[m]).mean())
        both = "yes" if n >= MIN_SLICE_N and _within(a10) == "yes" and _within(a90) == "yes" else (
            "n_lt_80" if n < MIN_SLICE_N else "no"
        )
        rows.append(
            {
                "position": position,
                "data_completeness_tier": tier,
                "n": n,
                "nominal_p10_coverage": NOMINAL_P10,
                "actual_p10_coverage": a10,
                "nominal_p90_coverage": NOMINAL_P90,
                "actual_p90_coverage": a90,
                "within_tolerance": both,
            }
        )

    add("ALL", "ALL", pd.Series(True, index=wf.index))
    for pos in SKILL_POSITIONS:
        add(pos, "ALL", wf["pos"].astype(str).eq(pos))
    for tier in ("high", "medium", "low"):
        add("ALL", tier, wf["data_completeness"].astype(str).eq(tier))
        for pos in SKILL_POSITIONS:
            add(pos, tier, wf["pos"].astype(str).eq(pos) & wf["data_completeness"].astype(str).eq(tier))
    add("ALL", "team_change", wf["team_change"].fillna(False).astype(bool))
    add("ALL", "not_team_change", ~wf["team_change"].fillna(False).astype(bool))
    return pd.DataFrame(rows)


def anti_gaming(cov: pd.DataFrame) -> dict:
    """High-completeness must not buy aggregate coverage with a too-narrow band."""
    tiers = cov[cov["position"].eq("ALL") & cov["data_completeness_tier"].isin(["high", "medium", "low"])]
    scored = tiers[tiers["n"] >= MIN_SLICE_N]
    if scored.empty:
        return {"pass": False, "reason": "no tier with n>=80"}
    bad = []
    for _, r in scored.iterrows():
        if r["within_tolerance"] != "yes":
            bad.append(f"{r['data_completeness_tier']} p10={r['actual_p10_coverage']:.3f} p90={r['actual_p90_coverage']:.3f}")
    return {
        "pass": not bad,
        "reason": "all completeness tiers within 7–13% on both tails" if not bad else "; ".join(bad),
        "n_tiers": int(len(scored)),
    }


def team_change_width_check(wf: pd.DataFrame) -> dict:
    w = pd.to_numeric(wf["width"], errors="coerce")
    mv = wf["team_change"].fillna(False).astype(bool)
    a = w[mv].dropna()
    b = w[~mv].dropna()
    mean_m = float(a.mean()) if len(a) else float("nan")
    mean_n = float(b.mean()) if len(b) else float("nan")
    wider = bool(np.isfinite(mean_m) and np.isfinite(mean_n) and mean_m > mean_n)
    return {
        "n_movers": int(len(a)),
        "n_stayers": int(len(b)),
        "mean_width_movers": mean_m,
        "mean_width_stayers": mean_n,
        "movers_wider": wider,
    }


def calibration_quantiles_for_board(panel: pd.DataFrame) -> dict:
    """2026 board: conformal quantiles from all walk-forward years (season < APPLY_SEASON)."""
    q10_all, q90_all = _q_for(panel, movers=None, pos=None, resid_col="resid")
    q10_m, q90_m = _q_for(panel, movers=True, pos=None, resid_col="resid")
    pos_q = {p: _q_for(panel, movers=None, pos=p, resid_col="resid") for p in SKILL_POSITIONS}
    return {"all": (q10_all, q90_all), "movers": (q10_m, q90_m), "pos": pos_q}


def apply_board_intervals(board: pd.DataFrame, q: dict) -> pd.DataFrame:
    out = board.copy()
    pred = pd.to_numeric(out.get("e_points"), errors="coerce")
    pos = out["pos"].astype(str) if "pos" in out.columns else out.get("position", pd.Series("", index=out.index)).astype(str)
    movers = out["team_change"].fillna(False) if "team_change" in out.columns else pd.Series(False, index=out.index)
    if not pd.api.types.is_bool_dtype(movers):
        movers = movers.astype(str).str.lower().isin(["true", "1", "yes"])
    q10_all, q90_all = q["all"]
    q10_m, q90_m = q["movers"]
    p10 = []
    p90 = []
    for i in out.index:
        qq = q["pos"].get(str(pos.loc[i]), (q10_all, q90_all))
        lo, hi = qq
        if bool(movers.loc[i]):
            lo, hi = min(lo, q10_m), max(hi, q90_m)
        e = pred.loc[i]
        p10.append(max(0.0, float(e + lo)) if pd.notna(e) else np.nan)
        p90.append(max(0.0, float(e + hi)) if pd.notna(e) else np.nan)
    out["p10_e_points"] = p10
    out["p90_e_points"] = p90
    out["p50_e_points"] = pred
    return out


def run_calibrated_intervals() -> dict:
    assert_locked_scoring()
    if scoring_hash() != REQUIRED_HASH:
        raise SystemExit(f"scoring hash {scoring_hash()} != {REQUIRED_HASH}")
    ensure_dirs()
    print("  load OOS + historical team_change / completeness…", flush=True)
    panel = load_interval_panel()
    print("  walk-forward conformal around displayed ridge × bins…", flush=True)
    wf = walkforward_intervals(panel)
    cov = coverage_table(wf)
    cov.to_csv(OUTPUT_DIR / "interval_coverage_report.csv", index=False)
    ag = anti_gaming(cov)
    tw = team_change_width_check(wf)
    scored = cov[(cov["n"] >= MIN_SLICE_N) & (cov["data_completeness_tier"].eq("ALL"))]
    pos_ok = bool(len(scored) and scored["within_tolerance"].eq("yes").all())
    coverage_passed = bool(pos_ok and ag["pass"])
    print("  sensitivity: same conformal around prior_ppg × bins…", flush=True)
    wf_prior = walkforward_intervals(panel, resid_col="resid_prior", pred_col=SENSITIVITY_CENTER)
    cov_prior = coverage_table(wf_prior)
    cov_prior.to_csv(OUTPUT_DIR / "interval_coverage_prior_center.csv", index=False)
    q = calibration_quantiles_for_board(panel)
    payload = {
        "generated_utc": utc_now().isoformat(),
        "scoring_hash": scoring_hash(),
        "model_version": MODEL_VERSION,
        "method": "walk_forward_split_conformal",
        "center": CENTER_COL,
        "coverage_passed": coverage_passed,
        "anti_gaming": ag,
        "team_change_width": tw,
        "q10_all": q["all"][0],
        "q90_all": q["all"][1],
        "q10_movers": q["movers"][0],
        "q90_movers": q["movers"][1],
        "introduce_interval_confidence_field": False if not coverage_passed else True,
        "n_wf": int(len(wf)),
    }
    print(
        f"  coverage_passed={coverage_passed} anti_gaming={ag['pass']} "
        f"movers_wider={tw['movers_wider']}",
        flush=True,
    )
    print("  wrote output/interval_coverage_report.csv", flush=True)
    return payload
