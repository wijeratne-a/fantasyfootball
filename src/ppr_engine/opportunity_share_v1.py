"""opportunity_share_v1: one role variable per position, then locked-scoring PPR.

Research only. Does not import pick_dispatch, draft_score, or slot_policy.
Does not write apply_2026 e_ppg / e_games / e_points or pick-eligible boards.
Does not use FSE/YouTube as numeric inputs. Does not attach calibrated P10/P90.
Does not promote itself. e_games stays at production bins.

First arm is one role feature BY POSITION:
  RB: prior target share OR carry share after collinearity (one of them).
  WR/TE: prior target share (charted routes remain blocked).
  QB: prior rushing-attempt share.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ppr_engine.config import (
    APPLY_SEASON,
    BACKTEST_SEASONS,
    MIN_GAMES,
    REC_PTS,
    REC_TD_PTS,
    REC_YD_PTS,
    RUSH_TD_PTS,
    RUSH_YD_PTS,
    SKILL_POSITIONS,
)
from ppr_engine.ingest import load_table
from ppr_engine.paths import CACHE_DIR, CONFIG_DIR, OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.ppg_v4 import BOOT_SEED, N_BOOT, _metrics, year_block_delta_ci
from ppr_engine.scoring_spec import LOCKED_HASH, assert_locked_scoring, scoring_hash
from ppr_engine.season_ppr_card import INCUMBENT_ARM, PUBLISHED_VETERAN_INCUMBENT_MAE, attach_arm_predictions, load_panel

MODEL_VERSION = "opportunity_share_v1_2026.08.28"
CANDIDATE_ID = "opportunity_share_v1"
REQUIRED_HASH = LOCKED_HASH
REGISTRY_PATH = CONFIG_DIR / "season_ppr_candidate_registry.json"
MANIFEST_PATH = OUTPUT_DIR / "opportunity_share_v1_source_manifest.json"
FAILURE_SLICE_ID = "wr_te_matched_prior_ppg_divergent_target_share"

# Season-lagged PIT columns already on feature_matrix. Not weekly as-of snapshots.
WR_TE_ROLE = "prev_target_share"
QB_ROLE = "prev_rush_share"
RB_TARGET = "prev_target_share"
RB_CARRY = "prev_rb_carry_share"
RB_CARRY_FALLBACK = "prev_rush_share"

# Weekly / seasonal cache tables to audit. No network.
AUDIT_TABLES = (
    "snap_counts",
    "player_weeks",
    "pbp_slim",
    "pbp_player_features",
    "feature_matrix",
    "ff_opportunity",
    "ftn_charting",
    "injuries",
    "injuries_2026",
    "depth_charts",
)


def _fmt(v: Any, nd: int = 2) -> str:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(x):
        return "n/a"
    return f"{x:.{nd}f}"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _pid(s: pd.Series) -> pd.Series:
    out = s.fillna("").astype(str).str.strip()
    return out.where(~out.str.lower().isin(["", "nan", "none", "<na>"]), other="")


def _num(s: pd.Series | pd.DataFrame | None) -> pd.Series:
    if s is None:
        return pd.Series(dtype=float)
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return pd.to_numeric(s, errors="coerce")


def pairwise_vif(a: pd.Series, b: pd.Series) -> float:
    """Two-column VIF = 1 / (1 - r^2). NaN if undefined."""
    both = pd.DataFrame({"a": _num(a), "b": _num(b)}).dropna()
    if len(both) < 30:
        return float("nan")
    r = float(both["a"].corr(both["b"]))
    if not np.isfinite(r) or abs(r) >= 0.999:
        return float("inf") if np.isfinite(r) else float("nan")
    return float(1.0 / (1.0 - r * r))


def vif_matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    use = [c for c in cols if c in df.columns]
    sub = df[use].apply(pd.to_numeric, errors="coerce").dropna()
    if sub.empty or sub.shape[1] < 2 or len(sub) < 30:
        return pd.DataFrame(columns=["feature", "vif", "n"])
    z = (sub - sub.mean()) / sub.std().replace(0, np.nan)
    z = z.dropna(axis=1, how="any")
    if z.shape[1] < 2:
        return pd.DataFrame(columns=["feature", "vif", "n"])
    corr = np.corrcoef(z.to_numpy(), rowvar=False)
    try:
        inv = np.linalg.pinv(corr)
        vif = np.diag(inv)
    except np.linalg.LinAlgError:
        vif = np.full(z.shape[1], np.nan)
    return pd.DataFrame({"feature": z.columns, "vif": vif, "n": int(len(sub))})


def _peek_parquet(name: str) -> dict[str, Any]:
    path = CACHE_DIR / f"{name}.parquet"
    row: dict[str, Any] = {
        "source_name": name,
        "path": str(path.relative_to(path.anchor) if False else path.as_posix()),
        "exists": path.exists(),
        "row_count": 0,
        "columns": [],
        "seasons": [],
        "has_season": False,
        "has_week": False,
        "has_player_id": False,
        "has_team_id": False,
        "has_availability_date": False,
        "has_source_timestamp": False,
        "target_season_cutoff_rule": "season < target_season (lagged); same-season week stats are leakage",
        "pit_valid_for_forecast": False,
        "gap": "",
        "mtime_is_not_freshness": True,
    }
    if not path.exists():
        row["gap"] = "cache_missing"
        return row
    try:
        df = pd.read_parquet(path)
    except Exception as exc:  # noqa: BLE001
        row["gap"] = f"unreadable:{exc}"
        return row
    cols = [str(c) for c in df.columns]
    row["columns"] = cols[:80]
    row["row_count"] = int(len(df))
    row["has_season"] = any(c.lower() in {"season"} for c in cols)
    row["has_week"] = any(c.lower() in {"week"} for c in cols)
    id_hits = {"player_id", "gsis_id", "receiver_player_id", "rusher_player_id", "pfr_player_id"}
    row["has_player_id"] = any(c.lower() in id_hits or c in id_hits for c in cols)
    row["has_team_id"] = any(c.lower() in {"team", "posteam", "recent_team"} for c in cols)
    asof_hits = {"availability_date", "as_of", "as_of_utc", "published_at", "source_timestamp", "fetched_at"}
    row["has_availability_date"] = any(c.lower() in asof_hits for c in cols)
    row["has_source_timestamp"] = row["has_availability_date"]
    if row["has_season"] and "season" in df.columns:
        seas = pd.to_numeric(df["season"], errors="coerce").dropna()
        if not seas.empty:
            row["seasons"] = [int(seas.min()), int(seas.max())]
    if name == "injuries_2026":
        row["gap"] = "fetched_empty" if df.empty else ""
        row["pit_valid_for_forecast"] = False
        row["note"] = "Empty 2026 injuries ≠ healthy."
    elif name == "depth_charts":
        mx = row["seasons"][1] if row["seasons"] else None
        row["gap"] = "stale_max_season_2024" if mx is not None and mx <= 2024 else row["gap"]
        row["pit_valid_for_forecast"] = False
        row["note"] = "Stale depth charts (max 2024) ≠ 2026 truth."
    elif name == "feature_matrix":
        # Lagged prev_* columns are PIT for forecasting season T from T-1.
        row["pit_valid_for_forecast"] = True
        row["target_season_cutoff_rule"] = "prev_* = season T-1; rookies have no prior row"
        row["gap"] = "season_lagged_not_weekly_asof"
    elif name == "ff_opportunity":
        row["pit_valid_for_forecast"] = False
        row["gap"] = "weekly_exists_but_no_asof; REJ-raw-xfp already lost on xFP from this family"
        row["note"] = "Not used as a numeric input for this candidate."
    elif name in {"snap_counts", "player_weeks", "pbp_slim"}:
        row["pit_valid_for_forecast"] = False
        row["gap"] = "historical_weekly_present_but_no_row_level_availability_date_or_source_timestamp"
    elif name == "ftn_charting":
        row["pit_valid_for_forecast"] = False
        row["gap"] = "charted_routes_not_promoted; BLK-charted-routes-replace-snap-proxy"
    else:
        row["pit_valid_for_forecast"] = False
        row["gap"] = row["gap"] or "not_asof_snapshotted"
    return row


def audit_sources() -> pd.DataFrame:
    """Inventory cache tables. File mtime is not freshness."""
    ingest_ts = ""
    man = CACHE_DIR / "ingest_manifest.json"
    if man.exists():
        try:
            ingest_ts = str(json.loads(man.read_text()).get("fetched_at") or "")
        except (OSError, json.JSONDecodeError):
            ingest_ts = ""
    rows = []
    for name in AUDIT_TABLES:
        rec = _peek_parquet(name)
        rec["ingest_fetched_at"] = ingest_ts
        rec["forecast_as_of_rule"] = f"only season < {APPLY_SEASON} (and lagged prev_* for live {APPLY_SEASON})"
        rec["numeric_input_allowed"] = bool(name == "feature_matrix" and rec.get("pit_valid_for_forecast"))
        rows.append(rec)
    return pd.DataFrame(rows)


def weekly_pit_complete(audit: pd.DataFrame) -> tuple[bool, str]:
    """Weekly snap/carry/target share with as-of timestamps is required for a full store."""
    needed = ("snap_counts", "player_weeks", "pbp_slim")
    bits = []
    for name in needed:
        sub = audit[audit["source_name"].eq(name)]
        if sub.empty or not bool(sub["exists"].iloc[0]):
            bits.append(f"{name}:missing")
            continue
        if not bool(sub["has_week"].iloc[0]):
            bits.append(f"{name}:no_week")
        if not bool(sub["has_availability_date"].iloc[0]):
            bits.append(f"{name}:no_asof")
        if not bool(sub["pit_valid_for_forecast"].iloc[0]):
            bits.append(f"{name}:not_pit")
    if bits:
        return False, "; ".join(bits)
    return True, "weekly_asof_complete"


def choose_rb_role_feature(hist: pd.DataFrame) -> dict[str, Any]:
    """Pick RB target share OR carry share. Do not combine them on the first arm."""
    rb = hist[hist["pos"].astype(str).eq("RB")].copy()
    carry_col = RB_CARRY if RB_CARRY in rb.columns and _num(rb[RB_CARRY]).notna().sum() >= 50 else RB_CARRY_FALLBACK
    tgt = _num(rb[RB_TARGET]) if RB_TARGET in rb.columns else pd.Series(np.nan, index=rb.index)
    car = _num(rb[carry_col]) if carry_col in rb.columns else pd.Series(np.nan, index=rb.index)
    ppg = _num(rb["prev_ppg"]) if "prev_ppg" in rb.columns else pd.Series(np.nan, index=rb.index)
    vif_tgt = pairwise_vif(tgt, ppg)
    vif_car = pairwise_vif(car, ppg)
    vif_pair = pairwise_vif(tgt, car)
    n_tgt = int(tgt.notna().sum())
    n_car = int(car.notna().sum())
    # Prefer the share that is less collinear with the incumbent (more residual signal).
    # If one is missing, take the other. Never stack both.
    pick = RB_TARGET
    reason = "default_target_share"
    if n_car >= 50 and n_tgt >= 50:
        if np.isfinite(vif_car) and np.isfinite(vif_tgt) and vif_car < vif_tgt:
            pick = carry_col
            reason = f"lower_vif_vs_prev_ppg carry={vif_car:.2f} target={vif_tgt:.2f}"
        else:
            pick = RB_TARGET
            reason = f"lower_or_tied_vif_vs_prev_ppg target={vif_tgt:.2f} carry={vif_car:.2f}"
    elif n_car >= 50:
        pick = carry_col
        reason = "target_share_coverage_insufficient"
    elif n_tgt >= 50:
        pick = RB_TARGET
        reason = "carry_share_coverage_insufficient"
    else:
        pick = RB_TARGET
        reason = "both_sparse; using_target_share"
    return {
        "position": "RB",
        "picked_feature": pick,
        "carry_column_used": carry_col,
        "vif_target_vs_prev_ppg": vif_tgt,
        "vif_carry_vs_prev_ppg": vif_car,
        "vif_target_vs_carry": vif_pair,
        "n_target": n_tgt,
        "n_carry": n_car,
        "reason": reason,
        "combined_into_one_arm": False,
    }


def role_map(rb_pick: str) -> dict[str, str]:
    return {
        "QB": QB_ROLE,
        "RB": rb_pick,
        "WR": WR_TE_ROLE,
        "TE": WR_TE_ROLE,
    }


def _fit_ols_share(train: pd.DataFrame, feat: str, ycol: str = "ppg") -> dict[str, float]:
    """Intercept + slope: locked-scoring PPG from one role share. No prev_ppg."""
    x = _num(train[feat]) if feat in train.columns else pd.Series(dtype=float)
    y = _num(train[ycol]) if ycol in train.columns else pd.Series(dtype=float)
    g = _num(train["games"]) if "games" in train.columns else pd.Series(MIN_GAMES, index=train.index)
    m = x.notna() & y.notna() & g.ge(MIN_GAMES)
    n = int(m.sum())
    mean_y = float(y[m].mean()) if n else 12.0
    if n < 25:
        return {"kind": "mean", "intercept": mean_y, "slope": 0.0, "n": n, "unit_ppr": float("nan")}
    xv = x[m].to_numpy(dtype=float)
    yv = y[m].to_numpy(dtype=float)
    A = np.column_stack([np.ones(n), xv])
    try:
        w, *_ = np.linalg.lstsq(A, yv, rcond=None)
    except np.linalg.LinAlgError:
        return {"kind": "mean", "intercept": mean_y, "slope": 0.0, "n": n, "unit_ppr": float("nan")}
    unit = float(yv[xv > 0.02].mean() / xv[xv > 0.02].mean()) if (xv > 0.02).any() else float("nan")
    return {
        "kind": "ols",
        "intercept": float(w[0]),
        "slope": float(w[1]),
        "n": n,
        "unit_ppr": unit,
        "scoring_hash": scoring_hash(),
        "rec_pts": REC_PTS,
        "rec_yd_pts": REC_YD_PTS,
        "rec_td_pts": REC_TD_PTS,
        "rush_yd_pts": RUSH_YD_PTS,
        "rush_td_pts": RUSH_TD_PTS,
    }


def _predict_ols(sub: pd.DataFrame, feat: str, model: dict[str, float]) -> pd.Series:
    x = _num(sub[feat]) if feat in sub.columns else pd.Series(np.nan, index=sub.index)
    pred = model["intercept"] + model["slope"] * x
    pred = pred.where(x.notna(), other=np.nan)
    return pred


def join_role_features(panel: pd.DataFrame, hist: pd.DataFrame | None = None) -> pd.DataFrame:
    out = panel.copy()
    out["player_id"] = _pid(out["player_id"])
    out["season"] = pd.to_numeric(out["season"], errors="coerce")
    if hist is None:
        hist = load_table("feature_matrix")
    h = hist.copy()
    h["player_id"] = _pid(h["player_id"])
    h["season"] = pd.to_numeric(h["season"], errors="coerce")
    keep = [
        c
        for c in (
            "player_id",
            "season",
            "pos",
            WR_TE_ROLE,
            RB_CARRY,
            RB_CARRY_FALLBACK,
            QB_ROLE,
            "prev_ppg",
            "prev_games",
            "prev_sum_carries",
            "prev_sum_targets",
            "prev_sum_passing_attempts",
            "prev_route_participation",
        )
        if c in h.columns
    ]
    extra = [c for c in keep if c not in ("player_id", "season", "pos")]
    merged = out.merge(
        h[keep].drop_duplicates(["player_id", "season"]),
        on=["player_id", "season"],
        how="left",
        suffixes=("", "_fm"),
    )
    if merged.columns.duplicated().any():
        merged = merged.loc[:, ~merged.columns.duplicated()]
    for c in extra:
        fm = f"{c}_fm"
        if c in merged.columns and fm in merged.columns:
            merged[c] = _num(merged[c]).fillna(_num(merged[fm]))
            merged = merged.drop(columns=[fm])
        elif fm in merged.columns and c not in merged.columns:
            merged = merged.rename(columns={fm: c})
    if "pos" not in merged.columns or merged["pos"].isna().all():
        if "pos_fm" in merged.columns:
            merged["pos"] = merged["pos"].fillna(merged["pos_fm"])
    return merged


def walk_forward(
    panel: pd.DataFrame,
    roles: dict[str, str],
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> pd.DataFrame:
    """Expanding-window: train seasons < T, predict T. e_games frozen at bins."""
    scored = attach_arm_predictions(panel) if f"pred_{INCUMBENT_ARM}" not in panel.columns else panel.copy()
    scored["pred_opp_ppg"] = np.nan
    years = sorted(pd.to_numeric(scored["season"], errors="coerce").dropna().unique())
    for year in years:
        hold = scored[pd.to_numeric(scored["season"], errors="coerce") == year]
        train = scored[pd.to_numeric(scored["season"], errors="coerce") < year]
        if hold.empty:
            continue
        for pos in SKILL_POSITIONS:
            feat = roles[pos]
            tr = train[train["pos"].astype(str).eq(pos)]
            ho = hold[hold["pos"].astype(str).eq(pos)]
            if ho.empty:
                continue
            model = _fit_ols_share(tr, feat)
            pred = _predict_ols(ho, feat, model)
            scored.loc[ho.index, "pred_opp_ppg"] = pred.to_numpy()
            scored.loc[ho.index, "opp_role_feature"] = feat
    g = _num(scored["e_games_bins"])
    scored["pred_opportunity_share_v1"] = _num(scored["pred_opp_ppg"]) * g
    return scored


def _precision_at_k(y: pd.Series, pred: pd.Series, k: int) -> float:
    both = pd.DataFrame({"y": _num(y), "p": _num(pred)}).dropna()
    if len(both) < k:
        return float("nan")
    top_p = set(both.nlargest(k, "p").index)
    top_y = set(both.nlargest(k, "y").index)
    return float(len(top_p & top_y) / k)


def slice_metrics(sub: pd.DataFrame) -> dict[str, Any]:
    y = _num(sub["season_ppr"])
    p = _num(sub["pred_opportunity_share_v1"])
    inc = _num(sub[f"pred_{INCUMBENT_ARM}"])
    met = _metrics(y, p)
    inc_m = _metrics(y, inc)
    m = y.notna() & p.notna()
    err = p[m] - y[m]
    return {
        "n": met["n"],
        "mae": met["mae"],
        "median_ae": float(err.abs().median()) if int(m.sum()) else float("nan"),
        "bias": float(err.mean()) if int(m.sum()) else float("nan"),
        "rmse": met["rmse"],
        "spearman": met["spearman"],
        "incumbent_mae": inc_m["mae"],
        "top12_precision": _precision_at_k(y, p, 12),
        "top24_precision": _precision_at_k(y, p, 24),
        "incumbent_top12_precision": _precision_at_k(y, inc, 12),
        "incumbent_top24_precision": _precision_at_k(y, inc, 24),
    }


def failure_slices(scored: pd.DataFrame) -> pd.DataFrame:
    """Pre-registered slices. Not a fishing expedition."""
    vets = scored[scored["veteran"]].copy()
    rows = []
    # WR/TE similar prior PPG, different target shares.
    rec = vets[vets["pos"].astype(str).isin(["WR", "TE"])].copy()
    rec["ppg_q"] = pd.qcut(_num(rec["ppg_prior"]), 5, labels=False, duplicates="drop")
    rec["ts"] = _num(rec.get(WR_TE_ROLE))
    parts = []
    for (pos, q), g in rec.groupby(["pos", "ppg_q"], dropna=False):
        if len(g) < 20 or int(g["ts"].notna().sum()) < 20:
            continue
        med = g["ts"].median()
        hi = g[g["ts"] >= med]
        lo = g[g["ts"] < med]
        if len(hi) >= 8 and len(lo) >= 8:
            parts.append(pd.concat([hi, lo]))
    wrte = pd.concat(parts, ignore_index=False) if parts else rec.iloc[0:0]
    wrte = wrte.loc[~wrte.index.duplicated()]
    m = slice_metrics(wrte)
    m.update(
        {
            "slice_id": FAILURE_SLICE_ID,
            "position": "WR+TE",
            "definition": "same prior-PPG quintile, split by prior target share vs within-quintile median",
        }
    )
    rows.append(m)

    qb = vets[vets["pos"].astype(str).eq("QB")].copy()
    rush = _num(qb.get(QB_ROLE))
    med_r = rush.median()
    mobile = qb[rush >= med_r]
    m2 = slice_metrics(mobile)
    m2.update(
        {
            "slice_id": "mobile_qb_high_prior_rush_share",
            "position": "QB",
            "definition": f"QB prev_rush_share >= median ({float(med_r):.4f})" if pd.notna(med_r) else "QB high rush share",
        }
    )
    rows.append(m2)

    # Missed games with stable per-game opportunity: prior role above median, actual games <= 14.
    stable = vets.copy()
    role = pd.Series(np.nan, index=stable.index)
    rec_mask = stable["pos"].astype(str).isin(["WR", "TE"])
    rb_mask = stable["pos"].astype(str).eq("RB")
    if WR_TE_ROLE in stable.columns:
        role.loc[rec_mask] = _num(stable.loc[rec_mask, WR_TE_ROLE])
        role.loc[rb_mask] = _num(stable.loc[rb_mask, WR_TE_ROLE])
    if RB_CARRY in stable.columns:
        role.loc[rb_mask] = role.loc[rb_mask].fillna(_num(stable.loc[rb_mask, RB_CARRY]))
    games = _num(stable["games"])
    missed = stable[(games <= 14) & role.ge(role.median())]
    m3 = slice_metrics(missed)
    m3.update(
        {
            "slice_id": "missed_games_stable_opportunity",
            "position": "ALL",
            "definition": "actual games<=14 and prior role share >= population median",
        }
    )
    rows.append(m3)
    return pd.DataFrame(rows)


def overall_vs_incumbent(scored: pd.DataFrame, *, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict[str, Any]:
    vets = scored[scored["veteran"] & scored["pred_opportunity_share_v1"].notna()].copy()
    met = slice_metrics(vets)
    d = lo = hi = float("nan")
    if vets["season"].nunique() >= 2 and int(met["n"] or 0) >= 20:
        d, lo, hi = year_block_delta_ci(
            vets,
            f"pred_{INCUMBENT_ARM}",
            "pred_opportunity_share_v1",
            ycol="season_ppr",
            n_boot=n_boot,
            seed=seed,
        )
    per_pos = []
    for pos in SKILL_POSITIONS:
        sub = vets[vets["pos"].astype(str).eq(pos)]
        row = slice_metrics(sub)
        row["position"] = pos
        per_pos.append(row)
    ci_win = bool(np.isfinite(hi) and hi < 0 and np.isfinite(d) and d < 0)
    return {
        "n": met["n"],
        "mae": met["mae"],
        "median_ae": met["median_ae"],
        "bias": met["bias"],
        "spearman": met["spearman"],
        "top12_precision": met["top12_precision"],
        "top24_precision": met["top24_precision"],
        "incumbent_mae": met["incumbent_mae"],
        "incumbent_n_published": 6534,
        "incumbent_mae_published": PUBLISHED_VETERAN_INCUMBENT_MAE,
        "delta_vs_incumbent": d,
        "delta_ci_lower": lo,
        "delta_ci_upper": hi,
        "beats_incumbent_ci": ci_win,
        "per_pos": per_pos,
        "e_games_source": "production_bins",
        "intervals_attached": False,
        "interval_status": "uncalibrated_not_attached",
    }


def promotion_eligible(overall: dict[str, Any], weekly_ok: bool, named_slice: bool) -> tuple[bool, str]:
    """CI hi<0 is necessary, not sufficient. No auto-promotion."""
    reasons = []
    if not named_slice:
        reasons.append("no_named_failure_slice")
    if not weekly_ok:
        reasons.append("weekly_asof_pit_incomplete; lagged_eval_is_research_only")
    if not overall.get("beats_incumbent_ci"):
        reasons.append("ci_upper_not_lt_0_vs_prior_ppg_x_bins")
    if not reasons:
        reasons.append("ci_win_but_not_promoted; remains_research_only")
    return False, "; ".join(reasons)


def write_source_manifest(audit: pd.DataFrame, rb_choice: dict[str, Any], weekly_ok: bool, weekly_why: str) -> dict[str, Any]:
    body = {
        "manifest_id": "opportunity_share_v1_sources",
        "generated_utc": utc_now().isoformat(),
        "model_version": MODEL_VERSION,
        "scoring_hash": scoring_hash(),
        "candidate_id": CANDIDATE_ID,
        "research_only": True,
        "pick_eligible": False,
        "weekly_asof_complete": weekly_ok,
        "weekly_asof_reason": weekly_why,
        "mtime_is_not_freshness": True,
        "empty_2026_injuries_are_not_health": True,
        "stale_depth_charts_are_not_2026_truth": True,
        "fse_youtube_numeric": False,
        "routes_status": "blocked_charted_routes_not_pit_promoted",
        "rb_role_choice": rb_choice,
        "role_by_position": role_map(str(rb_choice.get("picked_feature") or RB_TARGET)),
        "row_schema_required": [
            "season",
            "week",
            "availability_date",
            "source_timestamp",
            "player_id",
            "team_id",
            "target_season_cutoff_rule",
        ],
        "tables": audit.to_dict(orient="records"),
        "evaluation_inputs": {
            "primary": "feature_matrix lagged prev_* (PIT for season T from T-1)",
            "caveat": "Not a weekly as-of opportunity store. Same-season week shares would leak.",
        },
    }
    ensure_dirs()
    MANIFEST_PATH.write_text(json.dumps(body, indent=2, default=str) + "\n")
    audit.to_csv(OUTPUT_DIR / "opportunity_share_v1_source_audit.csv", index=False)
    return body


def update_registry_row(
    *,
    status: str,
    rb_choice: dict[str, Any],
    overall: dict[str, Any] | None,
    weekly_why: str,
    eligible_reason: str,
) -> dict[str, Any]:
    reg = json.loads(REGISTRY_PATH.read_text())
    mae = overall.get("mae") if overall else None
    dhi = overall.get("delta_ci_upper") if overall else None
    row = {
        "candidate_id": CANDIDATE_ID,
        "status": status,
        "precise_failure_mechanism": (
            "Veterans with similar prior PPG can have different target/carry/rush shares; "
            "prior_ppg collapses role into a rate and misses stable opportunity that should "
            "convert through locked PPR. First arm is ONE role variable per position, not a stacked volume block."
        ),
        "target_population_or_error_slice": (
            f"{FAILURE_SLICE_ID}; mobile_qb_high_prior_rush_share; missed_games_stable_opportunity"
        ),
        "base_model_and_incumbent": "prior_ppg_x_bins",
        "feature_or_data_definition": (
            f"QB={QB_ROLE}; WR/TE={WR_TE_ROLE}; RB={rb_choice.get('picked_feature')} "
            f"(not combined with the other RB share). Walk-forward OLS PPG ~ intercept+share, "
            f"then × production bins e_games. Routes not used."
        ),
        "point_in_time_source_and_coverage": (
            f"Lagged feature_matrix prev_* is PIT for season T. Weekly snap/carry/target as-of "
            f"snapshots: incomplete ({weekly_why})."
        ),
        "expected_direction": "unknown_until_walk_forward",
        "pre_registered_success_criteria": "veteran season-PPR MAE CI upper < 0 vs prior_ppg x bins; no position reversal; VIF vs unused RB share documented; not stacked onto prev_ppg",
        "known_risks": (
            "REJ-volume-on-prior-ppg already lost when stacking shares onto prev_ppg. This arm "
            "replaces prev_ppg rather than stacking, but may still lose. Weekly as-of missing. "
            "QB rush-share ignores passing volume except via intercept."
        ),
        "why_prior_failed_attempts_do_not_already_rule_it_out": (
            "Volume-on-prior-ppg stacked collinear shares under L2. This candidate is "
            "role-first conversion with one feature per position and frozen bins e_games."
        ),
        "next_action": "remain_research_only; do_not_promote; do_not_write_production_board",
        "evaluation_mae": mae,
        "evaluation_delta_ci_upper": dhi,
        "evaluation_beats_incumbent_ci": bool(overall.get("beats_incumbent_ci")) if overall else False,
        "promotion_eligible": False,
        "promotion_eligible_reason": eligible_reason,
        "research_only": True,
    }
    found = False
    out = []
    for c in reg.get("candidates") or []:
        if c.get("candidate_id") == CANDIDATE_ID:
            out.append(row)
            found = True
        else:
            out.append(c)
    if not found:
        out.append(row)
    reg["candidates"] = out
    REGISTRY_PATH.write_text(json.dumps(reg, indent=2) + "\n")
    return row


def write_report(
    *,
    audit: pd.DataFrame,
    rb_choice: dict[str, Any],
    overall: dict[str, Any],
    slices: pd.DataFrame,
    vif: pd.DataFrame,
    weekly_ok: bool,
    weekly_why: str,
    status: str,
    eligible_reason: str,
) -> Path:
    ensure_dirs()
    per = overall.get("per_pos") or []
    pos_lines = "\n".join(
        f"| {r.get('position')} | {r.get('n')} | {_fmt(r.get('mae'))} | {_fmt(r.get('incumbent_mae'))} |"
        for r in per
    )
    sl_lines = "\n".join(
        f"| {r.get('slice_id')} | {r.get('n')} | {_fmt(r.get('mae'))} | {_fmt(r.get('incumbent_mae'))} | {r.get('definition')} |"
        for r in slices.to_dict(orient="records")
    )
    vif_lines = "\n".join(
        f"| {r.get('feature')} | {_fmt(r.get('vif'))} | {r.get('n')} |"
        for r in vif.to_dict(orient="records")
    ) or "| (none) | | |"
    ci_win = overall.get("beats_incumbent_ci")
    md = f"""# opportunity_share_v1 (research only)

Generated {utc_now().strftime("%Y-%m-%d %H:%M UTC")}. `{MODEL_VERSION}`. Scoring lock `ppr_8team_v1` / `{scoring_hash()}`.

**Disposition: not promoted. Registry status `{status}`.** Pick-eligible: **no**. `{eligible_reason}`.

This candidate is **research only**. It must not be used as a production board, pick, or approved forecast identity. `opportunity_share_v1` cannot become pick-eligible without a later registry flip, PIT source, walk-forward CI win, and `promotion.evaluate()`.

## Candidate

Opportunity / role first, then convert to PPR via locked scoring. **One role variable per position** (not a combined volume block, not stacked onto `prev_ppg`):

| Position | Role variable | Notes |
|---|---|---|
| QB | `{QB_ROLE}` | Prior rushing-attempt share. Passing sits in the OLS intercept. |
| RB | `{rb_choice.get("picked_feature")}` | Collinearity vs the unused share: VIF target-vs-carry={_fmt(rb_choice.get("vif_target_vs_carry"))}. {rb_choice.get("reason")} |
| WR | `{WR_TE_ROLE}` | Charted routes remain **blocked** (`BLK-charted-routes-replace-snap-proxy`). |
| TE | `{WR_TE_ROLE}` | Same. Snap-proxy routes are not used. |

Conversion: expanding-window OLS of locked-scoring PPG on intercept + the one share, then × **production bins** `e_games`. No calibrated P10/P90. No FSE/YouTube numerics.

This is not `REJ-volume-on-prior-ppg` (that stacked shares onto `prev_ppg` under L2 and lost, MAE 47.84).

## Data

Weekly historic snap / carry / target share / team pass-rush / RZ tables exist in cache as **season+week rows** but **lack row-level availability_date and source_timestamp**. Same-season weeks are leakage. File mtime is not freshness.

Weekly as-of complete: **{weekly_ok}**. Reason: `{weekly_why}`.

Lagged `feature_matrix` `prev_*` columns **are** PIT for forecasting season T from T-1. Evaluation uses those columns with that caveat. Empty 2026 injuries ≠ healthy. Depth charts max 2024 ≠ 2026 truth.

See `output/opportunity_share_v1_source_manifest.json` and `output/opportunity_share_v1_source_audit.csv`.

## Pre-registered failure slices

1. `{FAILURE_SLICE_ID}` — WR/TE in the same prior-PPG quintile with different prior target shares.
2. `mobile_qb_high_prior_rush_share` — QBs at/above median prior rush share.
3. `missed_games_stable_opportunity` — actual games ≤ 14 with prior role share ≥ median.

## Walk-forward vs incumbent `prior_ppg_x_bins`

Incumbent published veteran MAE **{PUBLISHED_VETERAN_INCUMBENT_MAE}** (n=6534). e_games held at production bins.

| Metric | opportunity_share_v1 | incumbent |
|---|---:|---:|
| n (veterans with a role prediction) | {overall.get("n")} | {overall.get("incumbent_n_published")} |
| Season-PPR MAE | {_fmt(overall.get("mae"))} | {_fmt(overall.get("incumbent_mae"))} |
| Median AE | {_fmt(overall.get("median_ae"))} | — |
| Bias (pred − actual) | {_fmt(overall.get("bias"))} | — |
| Spearman | {_fmt(overall.get("spearman"), 3)} | — |
| Top-12 precision | {_fmt(overall.get("top12_precision"), 3)} | — |
| Top-24 precision | {_fmt(overall.get("top24_precision"), 3)} | — |
| Δ MAE vs incumbent (year-block bootstrap) | {_fmt(overall.get("delta_vs_incumbent"))} | 0 |
| Δ CI | [{_fmt(overall.get("delta_ci_lower"))}, {_fmt(overall.get("delta_ci_upper"))}] | — |
| CI hi < 0 (eligible-for-promotion bar) | **{ci_win}** | — |

### Per position

| Pos | n | MAE | Incumbent MAE |
|---|---:|---:|---:|
{pos_lines}

### Failure slices

| Slice | n | MAE | Incumbent MAE | Definition |
|---|---:|---:|---:|---|
{sl_lines}

### VIF (role features vs prev_ppg; not stacked)

| Feature | VIF | n |
|---|---:|---:|
{vif_lines}

## Eligibility / promotion

Must beat incumbent with **CI upper < 0** to even be *eligible* for promotion. This run: **{ci_win}**.

Even a CI win would **not** auto-promote. Registry remains honest. No production board or pick was written from this candidate.

## Residual risks

- Weekly as-of opportunity store still missing.
- QB arm cannot see passing-attempt share by design (one variable: rush share).
- RB unused share is not in the arm; collinearity with `prev_ppg` is high either way.
- Uncalibrated intervals were not attached and are not confidence.
"""
    path = REPORTS_DIR / "opportunity_share_v1.md"
    path.write_text(md)
    return path


def run_opportunity_share_v1(*, n_boot: int = N_BOOT, write_registry: bool = True) -> dict[str, Any]:
    ensure_dirs()
    assert_locked_scoring(where="opportunity_share_v1")
    print("  opportunity_share_v1: source audit…", flush=True)
    audit = audit_sources()
    weekly_ok, weekly_why = weekly_pit_complete(audit)
    print("  load panel + feature_matrix…", flush=True)
    panel = attach_arm_predictions(load_panel())
    hist = load_table("feature_matrix")
    joined = join_role_features(panel, hist)
    rb_choice = choose_rb_role_feature(joined)
    roles = role_map(str(rb_choice["picked_feature"]))
    print(f"  RB role pick: {rb_choice['picked_feature']} ({rb_choice['reason']})", flush=True)
    print("  walk-forward…", flush=True)
    scored = walk_forward(joined, roles, n_boot=n_boot)
    vets = scored[scored["veteran"]]
    vif = vif_matrix(
        vets,
        list(dict.fromkeys([WR_TE_ROLE, str(rb_choice["picked_feature"]), QB_ROLE, "prev_ppg"])),
    )
    overall = overall_vs_incumbent(scored, n_boot=n_boot)
    slices = failure_slices(scored)
    _, eligible_reason = promotion_eligible(overall, weekly_ok, named_slice=True)
    # Honest status: blocked while weekly as-of is incomplete, even if lagged eval ran.
    # Never eligible on this loop unless CI win AND weekly PIT — and even then we do not promote.
    if overall.get("beats_incumbent_ci") and weekly_ok:
        status = "proposed"
    else:
        status = "blocked"
    write_source_manifest(audit, rb_choice, weekly_ok, weekly_why)
    scored[
        [
            c
            for c in (
                "player_id",
                "season",
                "pos",
                "season_ppr",
                "ppg_prior",
                "e_games_bins",
                "pred_prior_ppg_x_bins",
                "pred_opp_ppg",
                "pred_opportunity_share_v1",
                "opp_role_feature",
                WR_TE_ROLE,
                QB_ROLE,
            )
            if c in scored.columns
        ]
    ].to_csv(OUTPUT_DIR / "opportunity_share_v1_oos.csv", index=False)
    pd.DataFrame([overall]).to_csv(OUTPUT_DIR / "opportunity_share_v1_overall.csv", index=False)
    pd.DataFrame(overall.get("per_pos") or []).to_csv(OUTPUT_DIR / "opportunity_share_v1_by_pos.csv", index=False)
    slices.to_csv(OUTPUT_DIR / "opportunity_share_v1_failure_slices.csv", index=False)
    vif.to_csv(OUTPUT_DIR / "opportunity_share_v1_vif.csv", index=False)
    pd.DataFrame([rb_choice]).to_csv(OUTPUT_DIR / "opportunity_share_v1_rb_choice.csv", index=False)
    if write_registry:
        update_registry_row(
            status=status,
            rb_choice=rb_choice,
            overall=overall,
            weekly_why=weekly_why,
            eligible_reason=eligible_reason,
        )
    path = write_report(
        audit=audit,
        rb_choice=rb_choice,
        overall=overall,
        slices=slices,
        vif=vif,
        weekly_ok=weekly_ok,
        weekly_why=weekly_why,
        status=status,
        eligible_reason=eligible_reason,
    )
    print(f"  wrote {path}", flush=True)
    return {
        "status": status,
        "weekly_ok": weekly_ok,
        "weekly_why": weekly_why,
        "rb_choice": rb_choice,
        "overall": overall,
        "eligible_reason": eligible_reason,
        "promotion_eligible": False,
        "scoring_hash": scoring_hash(),
        "report": str(path),
    }
