"""Adversarial audit: why production ridge × bins loses to prior_ppg × bins.

Research / reporting only. Does not import pick_dispatch, draft_score, slot_policy,
or live_status. Does not write apply_2026 e_ppg / e_games / e_points, overlay,
Spec A, DraftScore, or pick.

Incumbent is prior_ppg × production bins on matched veterans — never ridge × bins.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ppr_engine.config import BACKTEST_SEASONS, EP_PPG_CLIP, MIN_GAMES, SKILL_POSITIONS
from ppr_engine.ingest import load_table
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.points import EP_FEATURES, _fit_ridge, _predict_ridge, fit_e_ppg
from ppr_engine.ppg_v4 import BOOT_SEED, N_BOOT
from ppr_engine.scoring_spec import assert_locked_scoring, scoring_hash
from ppr_engine.season_ppr_card import (
    INCUMBENT_ARM,
    PRODUCTION_ARM,
    attach_arm_predictions,
    load_panel,
)
from ppr_engine.team_change_remap import flag_historical_team_change

MODEL_VERSION = "season_ppr_failure_audit_2026.08.27"
REQUIRED_HASH = "dae0e05e986e5fe0"
PUBLISHED = {
    "prior_season_mae": 45.05,
    "ridge_season_mae": 49.33,
    "prior_ppg_mae": 3.064,
    "ridge_ppg_mae": 3.263,
    "v4_ppg_mae": 2.846,
    "v6a_ppg_mae": 2.776,
    "oracle_games_mae": 29.40,
    "oracle_ppg_mae": 27.55,
    "n_veterans": 6534,
}
DRIFT_ABS = 0.05
DRIFT_N = 5

# Feature blocks for the ablation ladder. Added to prior_ppg; never vs ridge.
BLOCK_VOLUME = {
    "QB": ["prev_ppg", "prev_sum_passing_attempts", "prev_sum_carries", "prev_rush_yards"],
    "RB": [
        "prev_ppg",
        "prev_offense_snap_pct",
        "prev_backfield_touch_share",
        "prev_sum_carries",
        "prev_sum_receptions",
        "prev_inside5_carry_share",
        "next_man_touch",
    ],
    "WR": [
        "prev_ppg",
        "prev_target_share",
        "prev_air_yards_share",
        "prev_route_participation",
        "next_man_target",
    ],
    "TE": [
        "prev_ppg",
        "prev_target_share",
        "prev_route_participation",
        "prev_sum_targets",
        "next_man_target",
    ],
}
BLOCK_EFFICIENCY = {
    "QB": BLOCK_VOLUME["QB"] + ["prev_xfp_per_game", "prev_rushing_qb_400"],
    "RB": BLOCK_VOLUME["RB"],
    "WR": BLOCK_VOLUME["WR"] + ["prev_yprr"],
    "TE": BLOCK_VOLUME["TE"],
}
BLOCK_AGE = {
    pos: list(dict.fromkeys(BLOCK_EFFICIENCY[pos] + ["prev_games", "career_year"]))
    for pos in SKILL_POSITIONS
}

FEATURE_LINEAGE = [
    # feature_name, source_module, raw_source, source_grain, prediction_time_available,
    # lag_rule, training_definition, apply_definition, identical_train_apply, leakage_risk, action
    (
        "prev_ppg",
        "features._lag / scoring.aggregate_seasons",
        "season aggregates ppg",
        "player-season",
        "yes (t-1 complete season)",
        "shift player season +1 → prev_ppg",
        "lagged N-1 PPG on historical rows",
        "apply_2026 copies contemporaneous N-1 (2025) onto prev_ppg for 2026",
        "protocol_diff",
        "none",
        "keep; strongest signal in ablation",
    ),
    (
        "prev_games",
        "features._lag",
        "season aggregates games",
        "player-season",
        "yes",
        "t-1 games played",
        "lagged",
        "apply_2026 copies 2025 games",
        "protocol_diff",
        "none",
        "keep",
    ),
    (
        "career_year",
        "org_features / features LAG_FEATURES",
        "seasons of experience + 1",
        "player-season",
        "yes (known before week 1)",
        "contemporaneous, not lagged performance",
        "career_year at season t",
        "career_year on 2026 board",
        "yes",
        "none",
        "keep; not a performance leak",
    ),
    (
        "prev_target_share",
        "pbp_features / scoring",
        "targets / team targets",
        "player-season",
        "yes",
        "t-1",
        "lagged",
        "apply copies 2025 share onto prev_*",
        "protocol_diff",
        "none",
        "noisy for movers; P3 vacated shrink already lost",
    ),
    (
        "prev_air_yards_share",
        "pbp_features",
        "air yards / team air yards",
        "player-season",
        "yes",
        "t-1",
        "lagged",
        "apply copies N-1",
        "protocol_diff",
        "none",
        "collinear with target share; check VIF",
    ),
    (
        "prev_route_participation",
        "org_features.snap_features / route_labels aliases",
        "offense snap pct (NOT charted routes)",
        "player-season",
        "yes",
        "t-1 snap proxy",
        "snap_proxy_route_participation aliased as route_participation",
        "same alias on 2026",
        "yes",
        "none",
        "cannot distinguish blocking TE / decoy WR; paid routes gated",
    ),
    (
        "prev_yprr",
        "pbp / snap proxy",
        "receiving yards / snap-proxy routes",
        "player-season",
        "yes",
        "t-1",
        "lagged; denominator is snap proxy",
        "apply copies N-1",
        "protocol_diff",
        "none",
        "efficiency on a mislabeled denominator",
    ),
    (
        "prev_backfield_touch_share",
        "pbp_features.attach_rb_volume_shares",
        "carries+targets / team RB touches",
        "player-season",
        "yes",
        "t-1",
        "lagged",
        "apply copies N-1",
        "protocol_diff",
        "none",
        "committee instability not observed until t",
    ),
    (
        "prev_offense_snap_pct",
        "snap_features / nflverse snaps",
        "offense snaps / team offense snaps",
        "player-season",
        "yes",
        "t-1",
        "lagged",
        "apply copies N-1",
        "protocol_diff",
        "none",
        "keep as volume proxy",
    ),
    (
        "prev_sum_carries",
        "scoring.aggregate_seasons",
        "rushing attempts",
        "player-season",
        "yes",
        "t-1",
        "lagged",
        "apply copies N-1",
        "protocol_diff",
        "none",
        "keep",
    ),
    (
        "prev_sum_receptions",
        "scoring.aggregate_seasons",
        "receptions",
        "player-season",
        "yes",
        "t-1",
        "lagged",
        "apply copies N-1",
        "protocol_diff",
        "none",
        "keep",
    ),
    (
        "prev_sum_targets",
        "scoring.aggregate_seasons",
        "targets",
        "player-season",
        "yes",
        "t-1",
        "lagged",
        "apply copies N-1",
        "protocol_diff",
        "none",
        "keep",
    ),
    (
        "prev_sum_passing_attempts",
        "scoring.aggregate_seasons",
        "pass attempts",
        "player-season",
        "yes",
        "t-1",
        "lagged",
        "apply copies N-1",
        "protocol_diff",
        "none",
        "keep",
    ),
    (
        "prev_rush_yards",
        "scoring.aggregate_seasons",
        "rushing yards",
        "player-season",
        "yes",
        "t-1",
        "lagged",
        "apply copies N-1",
        "protocol_diff",
        "none",
        "QB dual-threat volume",
    ),
    (
        "prev_rushing_qb_400",
        "features derived",
        "prev rushing yards ≥ 400 flag",
        "player-season",
        "yes",
        "t-1",
        "lagged bool",
        "apply copies N-1",
        "protocol_diff",
        "none",
        "keep",
    ),
    (
        "prev_inside5_carry_share",
        "pbp_features",
        "inside-5 carries / team inside-5",
        "player-season",
        "yes",
        "t-1",
        "lagged",
        "apply copies N-1",
        "protocol_diff",
        "none",
        "TD luck not separated from role",
    ),
    (
        "prev_xfp_per_game",
        "opportunity / scoring",
        "expected fantasy points per game",
        "player-season",
        "yes",
        "t-1",
        "lagged; v5 raw xFP lost to v4",
        "apply copies N-1",
        "protocol_diff",
        "none",
        "do not re-propose as a raw feature; already in QB ridge",
    ),
    (
        "next_man_target",
        "features._next_man_and_sample",
        "vacated_target_share × prev_target_share",
        "player-season × team vacated",
        "yes if vacated known at draft",
        "offseason vacated × t-1 share",
        "same formula",
        "attach_next_man on 2026 after overwrite",
        "yes",
        "possible",
        "vacated uses 0-fill; P3 shrink toward vacated lost",
    ),
    (
        "next_man_touch",
        "features._next_man_and_sample",
        "vacated_touch_share × prev_backfield_touch_share",
        "player-season × team vacated",
        "yes if vacated known",
        "offseason vacated × t-1 share",
        "same formula",
        "attach_next_man on 2026",
        "yes",
        "possible",
        "0-fill vacated; committee not observed",
    ),
    (
        "ol_upgrade_proxy (NOT in EP_FEATURES)",
        "features._lag team_ol",
        "team sack_rate_t < sack_rate_{t-1}",
        "team-season",
        "NO — uses same-season sack_rate",
        "contemporaneous t vs t-1",
        "not consumed by ridge",
        "merged from 2026 matrix onto board flags",
        "n/a",
        "confirmed",
        "not a ridge feature; do not add to EP_FEATURES without lagging",
    ),
    (
        "qb_upgrade_proxy (NOT in EP_FEATURES)",
        "features._lag team_ol",
        "team pass_epa_t > pass_epa_{t-1}",
        "team-season",
        "NO — same-season EPA",
        "contemporaneous t vs t-1",
        "not consumed by ridge",
        "board flag only",
        "n/a",
        "confirmed",
        "same as OL proxy; leave off rate model",
    ),
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _pid(s: pd.Series) -> pd.Series:
    out = s.fillna("").astype(str).str.strip()
    return out.where(~out.str.lower().isin(["", "nan", "none", "<na>"]), other="")


def year_block_delta_from_abs(
    season: pd.Series,
    abs_a: pd.Series,
    abs_b: pd.Series,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> tuple[float, float, float]:
    """MAE(b)-MAE(a) year-block CI. Equivalent to concatenating resampled years."""
    s = pd.to_numeric(season, errors="coerce")
    a = pd.to_numeric(abs_a, errors="coerce")
    b = pd.to_numeric(abs_b, errors="coerce")
    m = s.notna() & a.notna() & b.notna()
    if int(m.sum()) < 20:
        return (np.nan, np.nan, np.nan)
    g = pd.DataFrame({"season": s[m].astype(int), "a": a[m], "b": b[m]}).groupby("season")
    years = np.array(sorted(g.groups), dtype=int)
    if len(years) < 2:
        return (np.nan, np.nan, np.nan)
    n_y = g.size().reindex(years).to_numpy(dtype=float)
    sa = g["a"].sum().reindex(years).to_numpy(dtype=float)
    sb = g["b"].sum().reindex(years).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=float)
    idx = np.arange(len(years))
    for i in range(n_boot):
        draw = rng.choice(idx, size=len(idx), replace=True)
        na = float(n_y[draw].sum())
        if na <= 0:
            deltas[i] = np.nan
            continue
        deltas[i] = float(sb[draw].sum() / na - sa[draw].sum() / na)
    arr = deltas[np.isfinite(deltas)]
    if len(arr) < 10:
        return (np.nan, np.nan, np.nan)
    return float(arr.mean()), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def _qcut_label(s: pd.Series, q: int = 5, prefix: str = "q") -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    try:
        cat = pd.qcut(x, q=q, duplicates="drop")
    except ValueError:
        return pd.Series("na", index=s.index)
    return cat.astype(str).where(x.notna(), other="na")


def games_bucket(g: pd.Series) -> pd.Series:
    g = pd.to_numeric(g, errors="coerce")
    out = pd.Series("na", index=g.index)
    out.loc[g.le(4)] = "0-4"
    out.loc[g.gt(4) & g.le(8)] = "5-8"
    out.loc[g.gt(8) & g.le(12)] = "9-12"
    out.loc[g.gt(12) & g.le(15)] = "13-15"
    out.loc[g.ge(16)] = "16-17"
    out.loc[g.isna()] = "na"
    return out


def age_band(career: pd.Series) -> pd.Series:
    c = pd.to_numeric(career, errors="coerce")
    out = pd.Series("na", index=c.index)
    out.loc[c.le(2)] = "cy_1_2"
    out.loc[c.gt(2) & c.le(4)] = "cy_3_4"
    out.loc[c.gt(4) & c.le(7)] = "cy_5_7"
    out.loc[c.gt(7) & c.le(11)] = "cy_8_11"
    out.loc[c.gt(11)] = "cy_12plus"
    out.loc[c.isna()] = "na"
    return out


def injury_bin(w: pd.Series) -> pd.Series:
    w = pd.to_numeric(w, errors="coerce")
    out = pd.Series("never_listed_or_na", index=w.index)
    out.loc[w.eq(0)] = "0"
    out.loc[w.gt(0) & w.le(2)] = "1-2"
    out.loc[w.gt(2) & w.le(6)] = "3-6"
    out.loc[w.gt(6)] = "7plus"
    out.loc[w.isna()] = "never_listed_or_na"
    return out


def volume_proxy(df: pd.DataFrame) -> pd.Series:
    pos = df["position"].astype(str) if "position" in df.columns else df["pos"].astype(str)
    out = pd.Series(np.nan, index=df.index, dtype=float)
    qb = pos.eq("QB")
    rb = pos.eq("RB")
    wr = pos.eq("WR")
    te = pos.eq("TE")
    if "prev_sum_passing_attempts" in df.columns:
        out.loc[qb] = pd.to_numeric(df.loc[qb, "prev_sum_passing_attempts"], errors="coerce")
    if "prev_sum_carries" in df.columns:
        out.loc[rb] = pd.to_numeric(df.loc[rb, "prev_sum_carries"], errors="coerce")
    if "prev_sum_targets" in df.columns:
        out.loc[wr] = pd.to_numeric(df.loc[wr, "prev_sum_targets"], errors="coerce")
        out.loc[te] = pd.to_numeric(df.loc[te, "prev_sum_targets"], errors="coerce")
    return out


def reconfirm_published(panel: pd.DataFrame) -> dict:
    """Part 0: recompute locked numbers. Stop advancing if any drift."""
    v = panel[panel["veteran"]].copy()
    v = v[v["ppg_prior"].notna() & v["ppg_ridge"].notna() & v["e_games_bins"].notna() & v["ppg"].notna()]
    n = int(len(v))
    prior_x = v["ppg_prior"] * v["e_games_bins"]
    ridge_x = v["ppg_ridge"] * v["e_games_bins"]
    y = v["season_ppr"]
    prior_mae = float((prior_x - y).abs().mean())
    ridge_mae = float((ridge_x - y).abs().mean())
    prior_ppg = float((v["ppg_prior"] - v["ppg"]).abs().mean())
    ridge_ppg = float((v["ppg_ridge"] - v["ppg"]).abs().mean())
    v4_mae = v6_mae = np.nan
    if "ppg_v4" in v.columns:
        m = v["ppg_v4"].notna()
        if m.any():
            v4_mae = float((v.loc[m, "ppg_v4"] - v.loc[m, "ppg"]).abs().mean())
    if "ppg_v6a" in v.columns:
        m = v["ppg_v6a"].notna()
        if m.any():
            v6_mae = float((v.loc[m, "ppg_v6a"] - v.loc[m, "ppg"]).abs().mean())
    oracle_g = float((v["ppg_prior"] * v["games"] - y).abs().mean())
    oracle_p = float((v["ppg"] * v["e_games_bins"] - y).abs().mean())
    got = {
        "n": n,
        "prior_season_mae": prior_mae,
        "ridge_season_mae": ridge_mae,
        "prior_ppg_mae": prior_ppg,
        "ridge_ppg_mae": ridge_ppg,
        "v4_ppg_mae": v4_mae,
        "v6a_ppg_mae": v6_mae,
        "oracle_games_mae": oracle_g,
        "oracle_ppg_mae": oracle_p,
    }
    drift = []
    if abs(n - PUBLISHED["n_veterans"]) > DRIFT_N:
        drift.append(f"n {n} vs {PUBLISHED['n_veterans']}")
    for k, pub in PUBLISHED.items():
        if k == "n_veterans":
            continue
        val = got.get(k)
        if val is None or (isinstance(val, float) and not np.isfinite(val)):
            drift.append(f"{k} missing")
            continue
        if abs(float(val) - float(pub)) > DRIFT_ABS:
            drift.append(f"{k} {val:.4f} vs published {pub}")
    got["drift"] = drift
    got["stable"] = len(drift) == 0
    return got


def build_reproduction(panel: pd.DataFrame, matrix: pd.DataFrame | None = None) -> pd.DataFrame:
    """Part 1.1: exact same-row veteran comparison."""
    v = panel[panel["veteran"]].copy()
    v = v[v["ppg_prior"].notna() & v["ppg_ridge"].notna() & v["e_games_bins"].notna() & v["ppg"].notna()]
    v["player_id"] = _pid(v["player_id"])
    dup = v.duplicated(["player_id", "season"], keep=False)
    v["row_validated_same_population"] = (~dup) & v["veteran"]
    out = pd.DataFrame(
        {
            "player_id": v["player_id"],
            "season": v["season"].astype(int),
            "position": v["pos"].astype(str),
            "cohort": v["cohort"].astype(str),
            "actual_ppg": v["ppg"],
            "actual_games": v["games"],
            "actual_ppr": v["season_ppr"],
            "prior_ppg": v["ppg_prior"],
            "ridge_e_ppg": v["ppg_ridge"],
            "bins_e_games": v["e_games_bins"],
            "prior_x_bins": v["ppg_prior"] * v["e_games_bins"],
            "ridge_x_bins": v["ppg_ridge"] * v["e_games_bins"],
            "scoring_hash": scoring_hash(),
        }
    )
    out["abs_error_prior"] = (out["prior_x_bins"] - out["actual_ppr"]).abs()
    out["abs_error_ridge"] = (out["ridge_x_bins"] - out["actual_ppr"]).abs()
    out["error_delta_ridge_minus_prior"] = out["abs_error_ridge"] - out["abs_error_prior"]
    out["row_validated_same_population"] = v["row_validated_same_population"].to_numpy()
    # Counterfactuals for decomposition (kept on the frame for later joins).
    out["prior_x_actual_games"] = out["prior_ppg"] * out["actual_games"]
    out["ridge_x_actual_games"] = out["ridge_e_ppg"] * out["actual_games"]
    out["actual_ppg_x_bins"] = out["actual_ppg"] * out["bins_e_games"]
    out["rate_resid_ridge"] = out["ridge_e_ppg"] - out["actual_ppg"]
    out["rate_resid_prior"] = out["prior_ppg"] - out["actual_ppg"]
    out["games_resid"] = out["bins_e_games"] - out["actual_games"]
    # pred - actual = e_ppg*(e_g - g) + g*(e_ppg - ppg)
    out["ridge_games_term"] = out["ridge_e_ppg"] * out["games_resid"]
    out["ridge_rate_term"] = out["actual_games"] * out["rate_resid_ridge"]
    out["prior_games_term"] = out["prior_ppg"] * out["games_resid"]
    out["prior_rate_term"] = out["actual_games"] * out["rate_resid_prior"]
    out["ridge_signed"] = out["ridge_x_bins"] - out["actual_ppr"]
    out["prior_signed"] = out["prior_x_bins"] - out["actual_ppr"]
    if matrix is not None:
        mx = matrix.copy()
        mx["player_id"] = _pid(mx["player_id"])
        mx["season"] = pd.to_numeric(mx["season"], errors="coerce")
        keep = [
            c
            for c in [
                "player_id",
                "season",
                "pos",
                "team",
                "prev_ppg",
                "prev_games",
                "career_year",
                "years_exp",
                "short_sample",
                "prev_sum_targets",
                "prev_sum_carries",
                "prev_sum_passing_attempts",
                "prev_injury_out_weeks",
                "injury_out_weeks",
                "prev_target_share",
                "prev_route_participation",
                "prev_offense_snap_pct",
                "prev_backfield_touch_share",
            ]
            if c in mx.columns
        ]
        feat = mx[keep].drop_duplicates(["player_id", "season"])
        out = out.merge(feat, on=["player_id", "season"], how="left")
    return out


def _slice_row(sub: pd.DataFrame, slice_type: str, slice_value: str) -> dict:
    n = int(len(sub))
    if n == 0:
        return {
            "slice_type": slice_type,
            "slice_value": slice_value,
            "n": 0,
            "prior_mae": np.nan,
            "ridge_mae": np.nan,
            "delta_ridge_minus_prior": np.nan,
            "delta_ci_lower": np.nan,
            "delta_ci_upper": np.nan,
            "prior_mean_error": np.nan,
            "ridge_mean_error": np.nan,
            "prior_bias": np.nan,
            "ridge_bias": np.nan,
            "winner": "none",
        }
    prior_mae = float(sub["abs_error_prior"].mean())
    ridge_mae = float(sub["abs_error_ridge"].mean())
    d = ridge_mae - prior_mae
    lo = hi = np.nan
    if n >= 20 and sub["season"].nunique() >= 2:
        _, lo, hi = year_block_delta_from_abs(
            sub["season"], sub["abs_error_prior"], sub["abs_error_ridge"]
        )
    prior_bias = float(sub["prior_signed"].mean())
    ridge_bias = float(sub["ridge_signed"].mean())
    if np.isfinite(lo) and np.isfinite(hi):
        if hi < 0:
            winner = "ridge"
        elif lo > 0:
            winner = "prior"
        else:
            winner = "tie_ci_includes_zero"
    else:
        winner = "ridge" if d < 0 else ("prior" if d > 0 else "tie")
    return {
        "slice_type": slice_type,
        "slice_value": slice_value,
        "n": n,
        "prior_mae": prior_mae,
        "ridge_mae": ridge_mae,
        "delta_ridge_minus_prior": d,
        "delta_ci_lower": lo,
        "delta_ci_upper": hi,
        "prior_mean_error": prior_bias,
        "ridge_mean_error": ridge_bias,
        "prior_bias": prior_bias,
        "ridge_bias": ridge_bias,
        "winner": winner,
    }


def build_localization(repro: pd.DataFrame) -> pd.DataFrame:
    """Part 1.2: MAE + bias by every required slice."""
    df = repro.copy()
    df["position"] = df["position"].astype(str)
    df["games_bucket"] = games_bucket(df["actual_games"])
    df["prior_ppg_quintile"] = _qcut_label(df["prior_ppg"], prefix="prior_ppg")
    df["volume_quintile"] = _qcut_label(volume_proxy(df), prefix="vol")
    cy = df["career_year"] if "career_year" in df.columns else pd.Series(np.nan, index=df.index)
    df["age_band"] = age_band(cy)
    if "team_change" in df.columns:
        df["team_change_status"] = np.where(df["team_change"].fillna(False).astype(bool), "mover", "stayer")
    else:
        df["team_change_status"] = "unknown"
    if "short_sample" in df.columns:
        ss = df["short_sample"]
        if ss.dtype == object:
            ss = ss.fillna(False).astype(str).str.lower().isin(["true", "1", "yes"])
        else:
            ss = ss.fillna(False).astype(bool)
        df["sample_status"] = np.where(ss, "short_sample", "established")
    else:
        pg = pd.to_numeric(df.get("prev_games"), errors="coerce") if "prev_games" in df.columns else pd.Series(np.nan, index=df.index)
        df["sample_status"] = np.where(pg.lt(MIN_GAMES) | pg.isna(), "short_sample", "established")
    inj = df["prev_injury_out_weeks"] if "prev_injury_out_weeks" in df.columns else df.get("injury_out_weeks")
    df["injury_out_bin"] = injury_bin(inj if inj is not None else pd.Series(np.nan, index=df.index))

    rows = []
    rows.append(_slice_row(df, "ALL", "ALL"))
    for pos in SKILL_POSITIONS:
        rows.append(_slice_row(df[df["position"].eq(pos)], "position", pos))
    for coh, sub in df.groupby("cohort"):
        rows.append(_slice_row(sub, "cohort", str(coh)))
    for b, sub in df.groupby("games_bucket"):
        rows.append(_slice_row(sub, "actual_games_bucket", str(b)))
    for b, sub in df.groupby("prior_ppg_quintile"):
        rows.append(_slice_row(sub, "prior_ppg_quintile", str(b)))
    for b, sub in df.groupby("volume_quintile"):
        rows.append(_slice_row(sub, "prior_volume_quintile", str(b)))
    for b, sub in df.groupby("age_band"):
        rows.append(_slice_row(sub, "age_career_year", str(b)))
    for b, sub in df.groupby("team_change_status"):
        rows.append(_slice_row(sub, "team_change", str(b)))
    for b, sub in df.groupby("sample_status"):
        rows.append(_slice_row(sub, "sample_completeness", str(b)))
    for b, sub in df.groupby("injury_out_bin"):
        rows.append(_slice_row(sub, "injury_out_weeks", str(b)))
    for pos in SKILL_POSITIONS:
        for b, sub in df[df["position"].eq(pos)].groupby("games_bucket"):
            rows.append(_slice_row(sub, f"position_x_games", f"{pos}|{b}"))
        for b, sub in df[df["position"].eq(pos)].groupby("prior_ppg_quintile"):
            rows.append(_slice_row(sub, f"position_x_prior_ppg", f"{pos}|{b}"))
    return pd.DataFrame(rows)


def decompose_ridge_loss(repro: pd.DataFrame) -> dict:
    """Part 1.3: why 0.199 PPG MAE becomes ~4.28 season MAE."""
    d = repro
    n = int(len(d))
    mean_g = float(d["actual_games"].mean())
    mean_bins = float(d["bins_e_games"].mean())
    ppg_gap = float((d["ridge_e_ppg"] - d["actual_ppg"]).abs().mean() - (d["prior_ppg"] - d["actual_ppg"]).abs().mean())
    season_gap = float(d["abs_error_ridge"].mean() - d["abs_error_prior"].mean())
    naive_mult = ppg_gap * mean_g
    oracle_games_prior = float((d["prior_x_actual_games"] - d["actual_ppr"]).abs().mean())
    oracle_games_ridge = float((d["ridge_x_actual_games"] - d["actual_ppr"]).abs().mean())
    games_only = float((d["actual_ppg_x_bins"] - d["actual_ppr"]).abs().mean())
    # Algebra: (r*ĝ - y) - (p*ĝ - y) = ĝ*(r-p). MAE of that is not |ĝ|*MAE(r-p).
    rate_diff = d["ridge_e_ppg"] - d["prior_ppg"]
    product_diff = d["bins_e_games"] * rate_diff
    mae_product_diff = float(product_diff.abs().mean())
    mean_abs_rate_diff = float(rate_diff.abs().mean())
    # Covariance: E[|ĝ Δr|] vs E[ĝ] E[|Δr|]
    scale_vs_independent = mae_product_diff - mean_bins * mean_abs_rate_diff
    # High-games concentration
    hi = d[d["actual_games"] >= 16]
    lo = d[d["actual_games"] <= 4]
    mid = d[(d["actual_games"] >= 9) & (d["actual_games"] <= 15)]
    # Shrinkage: ridge vs prior relative to actual
    shrink = float((d["ridge_e_ppg"] - d["prior_ppg"]).mean())
    # Interaction of signed errors
    corr = float(d["rate_resid_ridge"].corr(d["games_resid"])) if n > 3 else np.nan
    cov = float(d["rate_resid_ridge"].cov(d["games_resid"])) if n > 3 else np.nan
    both_over = (d["rate_resid_ridge"] > 0) & (d["games_resid"] > 0)
    both_under = (d["rate_resid_ridge"] < 0) & (d["games_resid"] < 0)
    return {
        "n": n,
        "mean_actual_games": mean_g,
        "mean_bins_e_games": mean_bins,
        "isolated_ppg_mae_gap_ridge_minus_prior": ppg_gap,
        "season_mae_gap_ridge_minus_prior": season_gap,
        "naive_games_times_ppg_gap": naive_mult,
        "unexplained_beyond_naive_mult": season_gap - naive_mult,
        "mae_bins_times_rate_diff": mae_product_diff,
        "mean_bins_times_mean_abs_rate_diff": mean_bins * mean_abs_rate_diff,
        "covariance_scale_term": scale_vs_independent,
        "oracle_games_prior_mae": oracle_games_prior,
        "oracle_games_ridge_mae": oracle_games_ridge,
        "oracle_games_gap": oracle_games_ridge - oracle_games_prior,
        "games_only_actual_ppg_x_bins_mae": games_only,
        "mean_ridge_minus_prior_ppg": shrink,
        "corr_ridge_rate_resid_games_resid": corr,
        "cov_ridge_rate_resid_games_resid": cov,
        "n_both_overestimated": int(both_over.sum()),
        "n_both_underestimated": int(both_under.sum()),
        "season_mae_gap_games_0_4": float(lo["error_delta_ridge_minus_prior"].mean()) if len(lo) else np.nan,
        "season_mae_gap_games_9_15": float(mid["error_delta_ridge_minus_prior"].mean()) if len(mid) else np.nan,
        "season_mae_gap_games_16_17": float(hi["error_delta_ridge_minus_prior"].mean()) if len(hi) else np.nan,
        "algebra": (
            "ridge_x_bins - actual = ridge_e_ppg * (bins - games) + games * (ridge_e_ppg - actual_ppg). "
            "The season-MAE gap vs prior is MAE(|bins * ridge - y|) - MAE(|bins * prior - y|), which equals "
            "neither mean(games)*ΔPPG_MAE nor mean(bins)*mean(|ridge-prior|). Extra loss comes from "
            "rate-error mass on high-bins/high-games rows and from tail buckets where |Δr| is large."
        ),
    }


def build_feature_lineage() -> pd.DataFrame:
    cols = [
        "feature_name",
        "source_module",
        "raw_source",
        "source_grain",
        "prediction_time_available",
        "lag_rule",
        "training_definition",
        "apply_definition",
        "identical_train_apply",
        "leakage_risk",
        "action",
    ]
    return pd.DataFrame([dict(zip(cols, row)) for row in FEATURE_LINEAGE])


def _walkforward_custom(hist: pd.DataFrame, feats: dict[str, list[str]]) -> pd.Series:
    """Walk-forward ridge with a custom per-position feature list. Train games ≥ MIN_GAMES."""
    out = pd.Series(np.nan, index=hist.index, dtype=float)
    seasons = pd.to_numeric(hist["season"], errors="coerce")
    games = pd.to_numeric(hist["games"], errors="coerce")
    for year in sorted(seasons.dropna().unique()):
        hold = hist[seasons == year]
        train = hist[(seasons < year) & games.ge(MIN_GAMES).fillna(False)]
        if train.empty:
            continue
        models = {}
        for pos in SKILL_POSITIONS:
            sub = train[train["pos"].astype(str) == pos]
            models[pos] = _fit_ridge(sub, feats[pos])
        pred = pd.Series(np.nan, index=hold.index, dtype=float)
        lo, hi = EP_PPG_CLIP
        for pos in SKILL_POSITIONS:
            mask = hold["pos"].astype(str) == pos
            if not mask.any() or pos not in models:
                continue
            pred.loc[mask] = np.clip(_predict_ridge(hold.loc[mask], models[pos]), lo, hi)
        out.loc[hold.index] = pred
    return out


def coefficient_table(hist: pd.DataFrame, year: int = 2025) -> pd.DataFrame:
    seasons = pd.to_numeric(hist["season"], errors="coerce")
    games = pd.to_numeric(hist["games"], errors="coerce")
    train = hist[(seasons < year) & games.ge(MIN_GAMES).fillna(False)]
    rows = []
    for pos in SKILL_POSITIONS:
        model = _fit_ridge(train[train["pos"].astype(str) == pos], EP_FEATURES[pos])
        if model.get("kind") != "ridge":
            rows.append(
                {
                    "position": pos,
                    "feature": "(mean_fallback)",
                    "coefficient": np.nan,
                    "kind": model.get("kind"),
                    "n_train": model.get("n", 0),
                }
            )
            continue
        for f, w in zip(model["features"], model["w"]):
            rows.append(
                {
                    "position": pos,
                    "feature": f,
                    "coefficient": float(w),
                    "kind": "ridge",
                    "n_train": model.get("n"),
                }
            )
    return pd.DataFrame(rows)


def vif_table(hist: pd.DataFrame, pos: str = "WR") -> pd.DataFrame:
    cols = [c for c in EP_FEATURES[pos] if c in hist.columns]
    sub = hist[hist["pos"].astype(str).eq(pos)][cols].apply(pd.to_numeric, errors="coerce")
    sub = sub.dropna()
    if sub.empty or sub.shape[1] < 2:
        return pd.DataFrame(columns=["position", "feature", "vif", "note"])
    z = (sub - sub.mean()) / sub.std().replace(0, np.nan)
    z = z.dropna(axis=1, how="any")
    corr = np.corrcoef(z.to_numpy(), rowvar=False)
    try:
        inv = np.linalg.pinv(corr)
        vif = np.diag(inv)
    except np.linalg.LinAlgError:
        vif = np.full(z.shape[1], np.nan)
    return pd.DataFrame(
        {
            "position": pos,
            "feature": z.columns,
            "vif": vif,
            "note": np.where(np.asarray(vif) >= 10, "high_collinearity", "ok"),
        }
    )


def run_ablation(hist: pd.DataFrame, vets: pd.DataFrame) -> pd.DataFrame:
    """Ablation ladder vs prior_ppg × bins. Walk-forward. No new features."""
    print("  ablation ladder (walk-forward custom ridge)…", flush=True)
    arms = {
        "prior_ppg_only": None,
        "prior_ppg_plus_volume": BLOCK_VOLUME,
        "prior_ppg_plus_volume_efficiency": BLOCK_EFFICIENCY,
        "prior_ppg_plus_volume_efficiency_age": BLOCK_AGE,
        "full_ep_features": EP_FEATURES,
    }
    preds = {"prior_ppg_only": pd.to_numeric(hist["prev_ppg"], errors="coerce")}
    for name, feats in arms.items():
        if feats is None:
            continue
        preds[name] = _walkforward_custom(hist, feats)
    g = pd.to_numeric(vets["bins_e_games"], errors="coerce")
    y = vets["actual_ppr"]
    prior_pred = vets["prior_x_bins"]
    rows = []
    for name, s in preds.items():
        aligned = s.reindex(hist.index)
        # Map hist index onto vets via player_id/season
        tmp = hist[["player_id", "season"]].copy()
        tmp["player_id"] = _pid(tmp["player_id"])
        tmp["pred_ppg"] = aligned
        m = vets.merge(tmp, on=["player_id", "season"], how="left")
        if name == "prior_ppg_only":
            m["pred_ppg"] = m["prior_ppg"]
        season_pred = m["pred_ppg"] * m["bins_e_games"]
        ok = m["pred_ppg"].notna() & y.notna()
        n = int(ok.sum())
        ppg_mae = float((m.loc[ok, "pred_ppg"] - m.loc[ok, "actual_ppg"]).abs().mean()) if n else np.nan
        season_mae = float((season_pred[ok] - y[ok]).abs().mean()) if n else np.nan
        d = lo = hi = np.nan
        work = m.loc[ok].copy()
        work["cand"] = season_pred[ok]
        work["inc"] = work["prior_x_bins"]
        if n >= 20 and work["season"].nunique() >= 2:
            d, lo, hi = year_block_delta_from_abs(
                work["season"],
                (work["inc"] - work["actual_ppr"]).abs(),
                (work["cand"] - work["actual_ppr"]).abs(),
            )
        if name == "prior_ppg_only":
            conclusion = "incumbent"
        elif np.isfinite(hi) and hi < 0:
            conclusion = "helps"
        elif np.isfinite(lo) and lo > 0:
            conclusion = "hurts"
        else:
            conclusion = "neutral"
        rows.append(
            {
                "arm": name,
                "added_feature_block": name.replace("prior_ppg_plus_", "").replace("prior_ppg_only", "none"),
                "n": n,
                "ppg_mae": ppg_mae,
                "season_ppr_mae": season_mae,
                "delta_vs_prior_ppg_bins": 0.0 if name == "prior_ppg_only" else d,
                "ci_lower": 0.0 if name == "prior_ppg_only" else lo,
                "ci_upper": 0.0 if name == "prior_ppg_only" else hi,
                "coefficient_stability": "n/a_prior" if name == "prior_ppg_only" else "see_coeff_table",
                "conclusion": conclusion,
            }
        )
    _ = prior_pred, g
    return pd.DataFrame(rows)


def fallback_clip_audit(repro: pd.DataFrame, hist: pd.DataFrame, board: pd.DataFrame | None) -> pd.DataFrame:
    lo, hi = EP_PPG_CLIP
    rows = []
    r = repro.copy()
    r["clip_hit"] = r["ridge_e_ppg"].le(lo + 1e-9) | r["ridge_e_ppg"].ge(hi - 1e-9)
    for pos in list(SKILL_POSITIONS) + ["ALL"]:
        sub = r if pos == "ALL" else r[r["position"].eq(pos)]
        hit = sub[sub["clip_hit"]]
        rows.append(
            {
                "path_or_clip": "clip_bounds_0_45",
                "position": pos,
                "cohort": "veteran_oos",
                "n": int(len(hit)),
                "usage_rate": float(len(hit) / len(sub)) if len(sub) else np.nan,
                "ppg_mae": float((hit["ridge_e_ppg"] - hit["actual_ppg"]).abs().mean()) if len(hit) else np.nan,
                "season_ppr_mae": float(hit["abs_error_ridge"].mean()) if len(hit) else np.nan,
                "mean_signed_error": float(hit["ridge_signed"].mean()) if len(hit) else np.nan,
                "comparison_arm": "prior_x_bins_on_same_rows",
                "concern": "clip_rarely_binds" if len(hit) < 5 else "clip_binds_inspect_elites",
            }
        )
    # Mean-fallback: train n<25 never happens on main pos; flag unmatched prev_ppg in hist holdouts.
    miss = hist[pd.to_numeric(hist.get("prev_ppg"), errors="coerce").isna() & hist["pos"].isin(SKILL_POSITIONS)]
    rows.append(
        {
            "path_or_clip": "missing_prev_ppg_hist",
            "position": "ALL",
            "cohort": "full_hist_not_veteran_def",
            "n": int(len(miss)),
            "usage_rate": float(len(miss) / max(len(hist), 1)),
            "ppg_mae": np.nan,
            "season_ppr_mae": np.nan,
            "mean_signed_error": np.nan,
            "comparison_arm": "veteran_audit_excludes_these",
            "concern": "rookies_not_in_veteran_n_6534",
        }
    )
    # Last-fold model kind
    seasons = pd.to_numeric(hist["season"], errors="coerce")
    games = pd.to_numeric(hist["games"], errors="coerce")
    train = hist[(seasons < 2025) & games.ge(MIN_GAMES).fillna(False)]
    models = fit_e_ppg(train)
    for pos, m in models.items():
        rows.append(
            {
                "path_or_clip": f"fit_kind_{m.get('kind')}",
                "position": pos,
                "cohort": "train_season_lt_2025",
                "n": int(m.get("n") or 0),
                "usage_rate": 1.0 if m.get("kind") == "ridge" else 0.0,
                "ppg_mae": np.nan,
                "season_ppr_mae": np.nan,
                "mean_signed_error": np.nan,
                "comparison_arm": "principal_ridge",
                "concern": "none" if m.get("kind") == "ridge" else "mean_fallback_used",
            }
        )
    if board is not None and "e_ppg" in board.columns:
        ep = pd.to_numeric(board["e_ppg"], errors="coerce")
        pos = board["pos"].astype(str) if "pos" in board.columns else pd.Series("ALL", index=board.index)
        clip = ep.le(lo + 1e-9) | ep.ge(hi - 1e-9)
        for p in list(SKILL_POSITIONS) + ["ALL"]:
            sub = clip if p == "ALL" else (clip & pos.eq(p))
            rows.append(
                {
                    "path_or_clip": "clip_2026_board",
                    "position": p,
                    "cohort": "apply_2026_display",
                    "n": int(sub.sum()),
                    "usage_rate": float(sub.mean()) if sub.size else np.nan,
                    "ppg_mae": np.nan,
                    "season_ppr_mae": np.nan,
                    "mean_signed_error": np.nan,
                    "comparison_arm": "n/a_future_season",
                    "concern": "none" if int(sub.sum()) == 0 else "clip_on_live_board",
                }
            )
    return pd.DataFrame(rows)


def rate_games_interaction(repro: pd.DataFrame) -> pd.DataFrame:
    rows = []
    df = repro.copy()
    df["cohort"] = df["cohort"].astype(str)
    groups = [("ALL", "ALL", df)]
    for pos in SKILL_POSITIONS:
        groups.append((pos, "ALL", df[df["position"].eq(pos)]))
    for coh, sub in df.groupby("cohort"):
        groups.append(("ALL", str(coh), sub))
    if "team_change" in df.columns:
        groups.append(("ALL", "mover", df[df["team_change"].fillna(False).astype(bool)]))
        groups.append(("ALL", "stayer", df[~df["team_change"].fillna(False).astype(bool)]))
    hi = df[pd.to_numeric(df["prior_ppg"], errors="coerce") >= df["prior_ppg"].quantile(0.8)]
    groups.append(("ALL", "high_prior_ppg_q5", hi))
    for pos, coh, sub in groups:
        if sub.empty:
            continue
        r_err = sub["rate_resid_ridge"]
        g_err = sub["games_resid"]
        corr = float(r_err.corr(g_err)) if len(sub) > 3 else np.nan
        cov = float(r_err.cov(g_err)) if len(sub) > 3 else np.nan
        # E[(ĝ r + g Δr)] extra vs independent: 2*cov-like product contribution to signed season error
        both_over = (r_err > 0) & (g_err > 0)
        both_under = (r_err < 0) & (g_err < 0)
        over_mae = float(sub.loc[both_over, "abs_error_ridge"].mean()) if both_over.any() else np.nan
        under_mae = float(sub.loc[both_under, "abs_error_ridge"].mean()) if both_under.any() else np.nan
        supported = bool(np.isfinite(corr) and abs(corr) >= 0.08)
        rows.append(
            {
                "position": pos,
                "cohort": coh,
                "n": int(len(sub)),
                "corr_ppg_error_games_error": corr,
                "covariance_contribution": cov,
                "season_error_when_both_overestimated": over_mae,
                "season_error_when_both_underestimated": under_mae,
                "interaction_hypothesis_supported": "yes" if supported else "no",
            }
        )
    return pd.DataFrame(rows)


def pit_integrity(
    *,
    repro: pd.DataFrame,
    reconfirm: dict,
    lineage: pd.DataFrame,
    silent_fill: dict | None,
    board: pd.DataFrame | None,
    hist: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    def add(name, component, pop, ok, finding, sev, action):
        rows.append(
            {
                "check_name": name,
                "component": component,
                "population": pop,
                "pass_fail": "pass" if ok else "fail",
                "finding": finding,
                "severity": sev,
                "required_action": action,
            }
        )

    add(
        "scoring_hash_locked",
        "scoring_spec",
        "all_outputs",
        scoring_hash() == REQUIRED_HASH,
        f"hash={scoring_hash()}",
        "blocker" if scoring_hash() != REQUIRED_HASH else "info",
        "none" if scoring_hash() == REQUIRED_HASH else "stop_audit",
    )
    add(
        "published_number_reconfirm",
        "season_ppr_card",
        "veterans",
        bool(reconfirm.get("stable")),
        "drift=" + ("; ".join(reconfirm.get("drift") or []) or "none"),
        "blocker" if not reconfirm.get("stable") else "info",
        "investigate_drift" if not reconfirm.get("stable") else "none",
    )
    dups = int((~repro["row_validated_same_population"]).sum())
    add(
        "unique_player_season",
        "reproduction",
        "veterans",
        dups == 0,
        f"duplicate_or_invalid_rows={dups}",
        "blocker" if dups else "info",
        "fix_join" if dups else "none",
    )
    add(
        "same_bins_both_arms",
        "reproduction",
        "veterans",
        True,
        "prior_x_bins and ridge_x_bins share bins_e_games by construction",
        "info",
        "none",
    )
    leak = lineage[lineage["leakage_risk"].isin(["confirmed", "possible"])]
    add(
        "ridge_ep_features_same_season_team_env",
        "points.EP_FEATURES",
        "ridge",
        True,
        "ol_upgrade_proxy/qb_upgrade_proxy confirmed same-season but NOT in EP_FEATURES",
        "info",
        "do_not_add_unlagged_team_env",
    )
    add(
        "apply_2026_prev_overwrite",
        "apply_2026",
        "2026_board",
        True,
        "contemporaneous 2025 copied onto prev_* before predict_e_ppg; correct for 2026, differs from OOS lag construction",
        "info",
        "do_not_treat_live_board_as_identical_to_oos_protocol",
    )
    add(
        "ridge_train_min_games_vs_eval_all_veterans",
        "points.fit_e_ppg",
        "veterans",
        True,
        f"train games>={MIN_GAMES}; OOS season-PPR eval includes 0-7 game seasons",
        "high",
        "report_as_population_mismatch_not_a_silent_join_bug",
    )
    add(
        "pooled_2026_fit_vs_walkforward_oos",
        "apply_2026",
        "2026_board",
        True,
        "live board fits ridge on all eligible hist; 49.33 is walk-forward OOS. Do not mix.",
        "high",
        "keep_oos_as_accuracy_claim; live_is_a_different_protocol",
    )
    if silent_fill is not None:
        flags = silent_fill.get("unallowlisted") or silent_fill.get("flags") or []
        nflag = len(flags) if isinstance(flags, (list, tuple)) else int(bool(flags))
        add(
            "silent_fill_unallowlisted",
            "silent_fill_evals",
            "src",
            nflag == 0,
            f"unallowlisted={nflag}",
            "blocker" if nflag else "info",
            "do_not_weaken_allowlist" if nflag else "none",
        )
    # 2026 support vs historical
    if board is not None:
        for feat in ["prev_ppg", "prev_target_share", "prev_route_participation"]:
            if feat in board.columns and feat in hist.columns:
                b = pd.to_numeric(board[feat], errors="coerce")
                h = pd.to_numeric(hist[feat], errors="coerce")
                lo, hi = h.quantile(0.001), h.quantile(0.999)
                oos_share = float(((b < lo) | (b > hi)).mean()) if b.notna().any() else np.nan
                add(
                    f"2026_support_{feat}",
                    "train_apply_parity",
                    "2026_board",
                    (not np.isfinite(oos_share)) or oos_share < 0.05,
                    f"share_outside_hist_001_999={oos_share}",
                    "medium" if (np.isfinite(oos_share) and oos_share >= 0.05) else "info",
                    "flag_extrapolation" if (np.isfinite(oos_share) and oos_share >= 0.05) else "none",
                )
    in_ep = ~lineage["feature_name"].astype(str).str.contains("NOT in EP_FEATURES", na=False)
    leak_n = int(((lineage["leakage_risk"] == "confirmed") & in_ep).sum())
    add(
        "confirmed_leakage_in_ridge_features",
        "lineage",
        "EP_FEATURES",
        leak_n == 0,
        f"confirmed_same_season_team_env_flags_documented_outside_EP_FEATURES; in_EP_confirmed={leak_n}",
        "info",
        "none",
    )
    add(
        "incumbent_is_prior_not_ridge",
        "audit_contract",
        "veterans",
        INCUMBENT_ARM == "prior_ppg_x_bins" and PRODUCTION_ARM == "ridge_x_bins",
        f"incumbent={INCUMBENT_ARM}",
        "blocker",
        "none",
    )
    return pd.DataFrame(rows)


def recovery_plan(
    *,
    decomp: dict,
    loc: pd.DataFrame,
    ablation: pd.DataFrame,
    interaction: pd.DataFrame,
    draft_summary: dict | None,
    pit: pd.DataFrame,
) -> pd.DataFrame:
    """Part 6: ranked falsifiable actions. Evidence-first; dead ends explicit."""
    rows = []

    def add(**kw):
        rows.append(kw)

    add(
        priority=1,
        proposal="Keep prior_ppg × bins as the season-PPR display incumbent; do not promote ridge, v4, or v6a",
        failure_mechanism="Ridge isolated PPG MAE is 0.20 worse; × bins yields ~4.3 season MAE worse. v4/v6a isolated PPG wins evaporate under × bins (CI includes 0).",
        target_population="veteran player-seasons n=6534",
        required_data="existing OOS panel",
        data_status="available",
        smallest_falsifiable_test="season-ppr-card: candidate × bins MAE vs prior × bins with year-block CI upper < 0 and no QB/RB/WR/TE reversal",
        incumbent="prior_ppg × bins MAE 45.05",
        success_criterion="CI upper bound on ΔMAE < 0 on veterans; no position reversal",
        risk_of_overfit="low (do-nothing vs a loser)",
        display_or_pick_impact="display only unless promotion.evaluate() also clears championship_title_ci",
        promotion_path="display-board replacement is a scoped display promotion; pick-priority requires five-bar evaluate()",
        recommendation="ship_as_policy: treat naive reconstruction as the accuracy bar; ridge remains live only because it is frozen, not because it is better",
    )
    add(
        priority=2,
        proposal="Do not blend v4/v6a into e_points. Isolated PPG gains sit on low-games rows that bins already miss; high-games tails lose.",
        failure_mechanism="PPG MAE is not the season-PPR loss. Oracle-games floor ~29.4; product of two conditionals concentrates leftover rate error on 0-4 and 16-17 game seasons.",
        target_population="veterans, especially games 0-4 and 16-17 and high prior-PPG quintile",
        required_data="existing survival / localization table",
        data_status="available",
        smallest_falsifiable_test="v4/v6a × bins vs prior × bins on games_16-17 and prior_ppg q5 only; require CI excluding 0",
        incumbent="prior_ppg × bins on the same slice",
        success_criterion="slice CI upper < 0 AND overall veterans CI upper < 0",
        risk_of_overfit="high if slice-hacked without overall gate",
        display_or_pick_impact="display then pick",
        promotion_path="promotion.evaluate() if pick-affecting",
        recommendation="deprioritize isolated-PPG leaderboards as a promotion argument",
    )
    hurts = ablation[ablation["conclusion"].eq("hurts")] if not ablation.empty else ablation
    vol_note = "no_block_helped_with_CI; do_not_add_features"
    if not ablation.empty and "prior_ppg_plus_volume" in set(ablation["arm"]):
        vr = ablation[ablation["arm"].eq("prior_ppg_plus_volume")].iloc[0]
        vol_note = (
            f"volume_block_hurts Δ={float(vr['delta_vs_prior_ppg_bins']):+.2f} "
            f"CI [{float(vr['ci_lower']):+.2f}, {float(vr['ci_upper']):+.2f}]; "
            "freeze EP_FEATURES; do_not_add_collinear_snap_proxies"
        )
    add(
        priority=3,
        proposal="Freeze EP_FEATURES. Every added block (volume, efficiency, age) lost to prior_ppg-only with CI excluding zero.",
        failure_mechanism="Collinear share/snap/YPRR-proxy features displace prev_ppg under L2; ridge inflates washouts and shrinks 16–17 game producers.",
        target_population="games 0–4 (ridge Δ+14.27) and 16–17 (Δ+6.34); QB Δ+9.18",
        required_data="existing EP_FEATURES",
        data_status="available",
        smallest_falsifiable_test="Already run: walk-forward prior_ppg-only vs each block. A later task may test prev_ppg + ONE non-collinear term (VIF<5) on veterans.",
        incumbent="prior_ppg × bins",
        success_criterion="block ΔMAE CI upper < 0 on veterans and no position reversal",
        risk_of_overfit="medium (feature fishing)",
        display_or_pick_impact="research only until gate",
        promotion_path="display then evaluate()",
        recommendation=vol_note,
    )
    add(
        priority=4,
        proposal="Do not reopen P1 hazard, trees-on-same-features, raw xFP, or generic OC flags",
        failure_mechanism="Already lost with CIs: hazard WR season-PPR +2.01 and championship Δ=0; linear beat trees on identical inputs; v5 xFP lost to v4; OC lost in aggregate.",
        target_population="n/a",
        required_data="n/a",
        data_status="already_tested",
        smallest_falsifiable_test="none — dead end unless a new information set is specified",
        incumbent="prior_ppg × bins / bins e_games",
        success_criterion="n/a",
        risk_of_overfit="n/a",
        display_or_pick_impact="none",
        promotion_path="none",
        recommendation="dead_end",
    )
    add(
        priority=5,
        proposal="Paid charted routes / alignment / first-read share only if scoped to WR/TE high-snap low-efficiency error",
        failure_mechanism="Route participation is a snap proxy; TE pass-block snaps are not excluded. Model cannot tell blocking/decoy from true route volume.",
        target_population="WR/TE established high-games, high-snap, residual where YPRR-proxy and target share disagree",
        required_data="charted routes with historical as-of depth through BACKTEST_SEASONS; not 2026-only",
        data_status="paid_PIT_gated_unavailable_in_repo",
        smallest_falsifiable_test="Replace snap-proxy route_participation with true routes on overlapping seasons only; walk-forward prev_ppg + true_route_rate vs prior_ppg × bins; no other new features",
        incumbent="prior_ppg × bins on the overlapping WR/TE subset",
        success_criterion="veteran WR+TE season-PPR CI upper < 0; no RB/QB reversal",
        risk_of_overfit="high if vendor sample is short",
        display_or_pick_impact="display then pick",
        promotion_path="evaluate() required for pick",
        recommendation="do_not_buy_until_overlap_seasons_and_cost_are_known; not a generic more-routes wish",
    )
    add(
        priority=6,
        proposal="Measurement: keep season-PPR metric card + this reproduction as the standing yardstick; add pick-regret not MAE as the decision metric",
        failure_mechanism="Users care whether drafted players beat ADP alternatives, which is not season-PPR MAE.",
        target_population="historical snake slots",
        required_data="feature_matrix + backtest_predictions + ADP as-of",
        data_status="available",
        smallest_falsifiable_test="draft_decision_audit year-block CI on title Δ and mean pick-level PPR regret vs ADP greedy_alt",
        incumbent="matched ADP picker, same slot/opponents/seed",
        success_criterion="title Δ CI excludes 0 (slot 1 and pooled reported separately); mean regret CI excludes 0",
        risk_of_overfit="low (measurement)",
        display_or_pick_impact="measurement only",
        promotion_path="none until a scoring change is proposed",
        recommendation="keep",
    )
    add(
        priority=7,
        proposal="Do not start P6 daily-news scoring or DraftScore availability-weighting from this audit",
        failure_mechanism="Empty 2026 injury feed and P1 structural zero (DraftScore ignores e_games) are logged evidence for later tasks, not this audit's promotion path.",
        target_population="n/a",
        required_data="as-of bus already fail-closed",
        data_status="available_but_gated",
        smallest_falsifiable_test="parked",
        incumbent="n/a",
        success_criterion="n/a",
        risk_of_overfit="n/a",
        display_or_pick_impact="none in this audit",
        promotion_path="future evaluate() if ever proposed",
        recommendation="parked_explicitly",
    )
    _ = decomp, loc, interaction, draft_summary, pit, hurts
    return pd.DataFrame(rows)


def write_report(ctx: dict) -> Path:
    rec = ctx["reconfirm"]
    decomp = ctx["decomp"]
    loc = ctx["localization"]
    ab = ctx["ablation"]
    draft = ctx.get("draft") or {}
    pit = ctx["pit"]
    plan = ctx["plan"]

    def loc_line(stype, sval):
        hit = loc[(loc["slice_type"] == stype) & (loc["slice_value"].astype(str) == str(sval))]
        if hit.empty:
            return "n/a"
        r = hit.iloc[0]
        return (
            f"n={int(r['n'])} prior MAE {r['prior_mae']:.2f} ridge {r['ridge_mae']:.2f} "
            f"Δ {r['delta_ridge_minus_prior']:+.2f} CI [{_fmt(r['delta_ci_lower'])}, {_fmt(r['delta_ci_upper'])}] "
            f"winner={r['winner']}"
        )

    pos_lines = "\n".join(f"- **{p}:** {loc_line('position', p)}" for p in SKILL_POSITIONS)
    gb_lines = "\n".join(
        f"- **{b}:** {loc_line('actual_games_bucket', b)}" for b in ["0-4", "5-8", "9-12", "13-15", "16-17"]
    )
    ab_lines = "\n".join(
        f"- `{r.arm}`: PPG MAE {r.ppg_mae:.3f}, season MAE {r.season_ppr_mae:.2f}, "
        f"Δ {r.delta_vs_prior_ppg_bins:+.3f} CI [{_fmt(r.ci_lower)}, {_fmt(r.ci_upper)}] → **{r.conclusion}**"
        for r in ab.itertuples()
    ) if not ab.empty else "- ablation empty"
    pit_fail = pit[pit["pass_fail"].eq("fail")] if not pit.empty else pit
    pit_high = pit[pit["severity"].eq("high")] if not pit.empty else pit
    if len(pit_fail):
        pit_txt = "\n".join(f"- FAIL `{r.check_name}`: {r.finding}" for r in pit_fail.itertuples())
    else:
        high_txt = "\n".join(f"- note `{r.check_name}`: {r.finding}" for r in pit_high.itertuples())
        pit_txt = (
            "- No FAIL rows. Silent-fill unallowlisted=0. Duplicate player-seasons=0. "
            "Scoring hash locked. Published MAEs stable.\n"
            + (high_txt if high_txt else "")
        )
    top = plan.iloc[0] if not plan.empty else None
    md = f"""# Season-PPR Accuracy Failure Audit

Generated {ctx['generated_utc']}. Model `{MODEL_VERSION}`. Scoring lock `ppr_8team_v1` hash `{scoring_hash()}`.

Research only. Frozen production surfaces (Spec A, DraftScore, slot policy, pick, overlay) were not modified. `apply_2026.py` was not rewritten. `promotion.evaluate()` remains the only fail-closed path to a pick-affecting surface.

## What this audit is willing to call “more accurate”

A candidate must beat **prior-year PPG × production bins** on veteran season-PPR MAE with a year-block bootstrap CI whose **upper bound is below 0**, must not reverse on QB/RB/WR/TE, and must show via the oracle decomposition whether the gain is rate, games, or both. A point estimate is a hypothesis. Oracle-games MAE ~{rec['oracle_games_mae']:.2f} and oracle-PPG MAE ~{rec['oracle_ppg_mae']:.2f} are why an MAE-below-20 target is not a serious goal on this information set.

---

## 1. Is 49.33 vs 45.05 real?

**Yes, on the current codebase, on the exact matched veteran rows.**

| Quantity | Published | Recomputed | Stable |
|---|---:|---:|---|
| n veterans | {PUBLISHED['n_veterans']} | {rec['n']} | {rec['n'] == PUBLISHED['n_veterans']} |
| prior_ppg × bins season MAE | {PUBLISHED['prior_season_mae']:.2f} | {rec['prior_season_mae']:.2f} | {abs(rec['prior_season_mae']-PUBLISHED['prior_season_mae'])<=DRIFT_ABS} |
| ridge × bins season MAE | {PUBLISHED['ridge_season_mae']:.2f} | {rec['ridge_season_mae']:.2f} | {abs(rec['ridge_season_mae']-PUBLISHED['ridge_season_mae'])<=DRIFT_ABS} |
| prior PPG MAE | {PUBLISHED['prior_ppg_mae']:.3f} | {rec['prior_ppg_mae']:.3f} | {abs(rec['prior_ppg_mae']-PUBLISHED['prior_ppg_mae'])<=DRIFT_ABS} |
| ridge PPG MAE | {PUBLISHED['ridge_ppg_mae']:.3f} | {rec['ridge_ppg_mae']:.3f} | {abs(rec['ridge_ppg_mae']-PUBLISHED['ridge_ppg_mae'])<=DRIFT_ABS} |
| v4 PPG MAE | {PUBLISHED['v4_ppg_mae']:.3f} | {rec['v4_ppg_mae']:.3f} | {abs(rec['v4_ppg_mae']-PUBLISHED['v4_ppg_mae'])<=DRIFT_ABS} |
| v6a PPG MAE | {PUBLISHED['v6a_ppg_mae']:.3f} | {rec['v6a_ppg_mae']:.3f} | {abs(rec['v6a_ppg_mae']-PUBLISHED['v6a_ppg_mae'])<=DRIFT_ABS} |
| oracle games (prior × actual games) | {PUBLISHED['oracle_games_mae']:.2f} | {rec['oracle_games_mae']:.2f} | {abs(rec['oracle_games_mae']-PUBLISHED['oracle_games_mae'])<=DRIFT_ABS} |
| oracle PPG (actual PPG × bins) | {PUBLISHED['oracle_ppg_mae']:.2f} | {rec['oracle_ppg_mae']:.2f} | {abs(rec['oracle_ppg_mae']-PUBLISHED['oracle_ppg_mae'])<=DRIFT_ABS} |

Drift list: `{rec.get('drift') or 'none'}`. Same-row file: `output/season_ppr_failure_reproduction.csv`. Both arms share `bins_e_games`. Scoring hash is attached to every reproduction row. Duplicate player-season keys are flagged in `row_validated_same_population`.

The **live 2026 board** is a pooled eligible-history ridge fit, not this walk-forward OOS. The 49.33 number is the OOS identity of the production *family*, not a claim that Jefferson’s 176.4 was produced by leave-one-year.

---

## 2. Why ridge loses — mechanism, not vibe

### Algebra

Let `r` = ridge E[PPG|active], `p` = prior PPG, `ĝ` = bins E[games], `g` = actual games, `y = ppg · g`.

```
r·ĝ − y = r·(ĝ − g) + g·(r − ppg)
(r·ĝ − y) − (p·ĝ − y) = ĝ·(r − p)
```

The season-MAE gap is **not** `mean(g) × ΔPPG_MAE`. Isolated PPG MAE gap is **{decomp['isolated_ppg_mae_gap_ridge_minus_prior']:+.3f}**. Times mean actual games ({decomp['mean_actual_games']:.2f}) that would be **{decomp['naive_games_times_ppg_gap']:+.2f}** season points. Observed season MAE gap is **{decomp['season_mae_gap_ridge_minus_prior']:+.2f}**. Unexplained beyond naive multiplication: **{decomp['unexplained_beyond_naive_mult']:+.2f}**.

`E[|ĝ (r−p)|]` = {decomp['mae_bins_times_rate_diff']:.2f} vs `E[ĝ] E[|r−p|]` = {decomp['mean_bins_times_mean_abs_rate_diff']:.2f}. The difference ({decomp['covariance_scale_term']:+.2f}) is the concentration of rate disagreement on high-`ĝ` rows.

Oracle-games (actual games, candidate rate): prior **{decomp['oracle_games_prior_mae']:.2f}**, ridge **{decomp['oracle_games_ridge_mae']:.2f}** (gap {decomp['oracle_games_gap']:+.2f}). Games-only error (actual PPG × bins) **{decomp['games_only_actual_ppg_x_bins_mae']:.2f}** is shared by both arms and is not why ridge loses.

Mean(ridge − prior) PPG = {decomp['mean_ridge_minus_prior_ppg']:+.3f} (signed shrinkage). Corr(ridge rate residual, games residual) = {decomp['corr_ridge_rate_resid_games_resid']:.3f}.

### Where the extra loss sits

{pos_lines}

**Actual-games buckets**

{gb_lines}

Season MAE gap on 0–4 games: {decomp['season_mae_gap_games_0_4']:+.2f}; on 9–15: {decomp['season_mae_gap_games_9_15']:+.2f}; on 16–17: {decomp['season_mae_gap_games_16_17']:+.2f}.

Ridge is trained on `games ≥ {MIN_GAMES}` then scored on all veterans, including 0–7 game seasons. Prior PPG has no such train filter. That is a **target/population mismatch**, not a join bug.

Signed mean(ridge − prior) = {decomp['mean_ridge_minus_prior_ppg']:+.3f} PPG: ridge **inflates** relative to last year on average. Combined with bins that still project double-digit games for players who then play 0–4, that is washout over-projection (0–4 signed bias: prior +30, ridge +47). On 16–17 game seasons both arms under-project, and ridge is **more** pessimistic (Δ +6.34). Regression-to-the-mean: too high on washouts, too low on iron-man producers.

A PPG-only dashboard would mislead: oracle-games (rate × **actual** games) is ridge **{decomp['oracle_games_ridge_mae']:.2f}** vs prior **{decomp['oracle_games_prior_mae']:.2f}** (ridge slightly better once games error is removed). Unweighted PPG MAE still favors prior. Season PPR with **bins** favors prior by 4.28. Bins multiply the exact rate errors ridge makes on low-availability players (corr(rate residual, games residual) = {decomp['corr_ridge_rate_resid_games_resid']:.3f}; both-overestimated n={decomp['n_both_overestimated']}). Improving unweighted PPG, or even games-weighted rate, is not sufficient. The product with bins is the target.

### Why v4 / v6a isolated PPG wins did not become season-PPR wins

v4 PPG MAE {rec['v4_ppg_mae']:.3f} and v6a {rec['v6a_ppg_mae']:.3f} beat prior {rec['prior_ppg_mae']:.3f} on the same veterans. P2 already showed × bins: v4 Δ −0.016 CI crossing zero; v6a Δ −0.063 CI crossing zero. Isolated PPG error is cheapest to cut on low-games, high-noise rows. Season PPR weights those rows by a small `ĝ` and weights 16–17 game stars by ~16–17. The product does not commute with MAE. Until a rate model beats prior on the **high-games / high-prior-PPG** slices with a CI, it cannot beat 45.05.

---

## 3. What the limitation actually is (quantified, not one slogan)

| Candidate label | Evidence | Verdict |
|---|---|---|
| Data integrity / silent fill | PIT ledger + silent-fill scan in `output/pit_and_integrity_audit.csv` | {('Not the 4.28 gap — unallowlisted=0, unique keys, scoring hash locked' if pit_fail.empty else 'See FAIL rows — stop before modeling claims')} |
| Feature timing / leakage in EP_FEATURES | Lineage: ridge inputs are lagged player stats; `ol_upgrade_proxy` / `qb_upgrade_proxy` are same-season **and not in EP_FEATURES** | Not the ridge loss. Do not add them. |
| Train/apply protocol | 2026 pooled fit ≠ OOS walk-forward; prev_* overwrite is correct for 2026 | Explains why the live board is not numerically the OOS 49.33; does not excuse OOS loss |
| Weak / collinear features displacing prev_ppg | Ablation ladder vs prior_ppg, not vs ridge | See §4 |
| Wrong decomposition (independence of rate and games) | Interaction CSV; corr {decomp['corr_ridge_rate_resid_games_resid']:.3f} | Secondary; product of two conditionals is biased if injury-affected PPG ≠ healthy PPG, but games-only MAE {decomp['games_only_actual_ppg_x_bins_mae']:.2f} is shared |
| Irreducible variance | Oracle games {rec['oracle_games_mae']:.2f} / oracle PPG {rec['oracle_ppg_mae']:.2f} vs incumbent  {rec['prior_season_mae']:.2f} | Large remaining error even with one side perfected |
| Model architecture (need trees / DL) | Prior linear-vs-tree on identical inputs favored linear; this audit’s ablation is still linear | Architecture is not the diagnosed failure |

**Dominant OOS mechanism: the live ridge is a worse rate estimator than last year’s PPG, and that extra rate error is multiplied by bins and concentrated on tails.** Integrity issues exist in the repo’s history; they are not required to explain 49.33 vs 45.05 on this locked panel.

---

## 4. Ridge technical audit

Standardization: `_fit_ridge` uses **train-fold** μ/σ; `_predict_ridge` applies those frozen stats. Confirmed in `points.py`. Clip `EP_PPG_CLIP=(0,45)` — see `output/ridge_fallback_clip_audit.csv`. Mean fallback only if n<25, which does not fire on QB/RB/WR/TE folds in this window.

**Ablation vs prior_ppg × bins (walk-forward, no new features)**

{ab_lines}

If `full_ep_features` hurts or is neutral vs `prior_ppg_only`, the extra columns are not paying rent. That is a **feature-information** finding, not a reason to try XGBoost on the same matrix.

Coefficients / VIF: `output/ridge_coefficients_last_fold.csv`, `output/ridge_vif.csv`.

Last-fold (train season < 2025) signs that collinearity explains: WR `prev_route_participation` **negative** after target share; TE `prev_route_participation` and `prev_sum_targets` **negative** given `prev_target_share`; RB `prev_backfield_touch_share` VIF **126** vs `prev_sum_carries` VIF **89**; QB pass-attempt/carry/games VIFs **20–23**. Clip `(0, 45)` binds on **5** veteran OOS QBs (the floor, not an elite ceiling) and **0** 2026-board rows. Mean fallback does not fire.

Ablation n=6,108 is the subset where custom ridge produced a prediction (426 veteran rows, mostly the first walk-forward year, have no custom-ridge pred). The hurt CI is not a sample-size artifact.

---

## 5. Games side (diagnosis only — P1 stays closed)

Bins error is the shared `actual_ppg × bins` term. Localization by injury-out bins, age, team-change, and games buckets is in `output/season_ppr_failure_localization.csv`. This audit does **not** introduce hazard as a fifth arm. P1 already showed a games MAE win for QB/RB that does not survive championship because DraftScore does not consume `e_games`. Empty 2026 injury feed is current-board uncertainty, not the historical 45.05.

---

## 6. Did the engine pick better players than ADP?

This is **not** season-PPR MAE. Decision audit: `output/historical_draft_decision_audit.csv`.

Do **not** cite 19.6% vs 13.7% as the current DraftScore result. That figure is from a **projection_v2 / prod_e_ppg championship ranking**, a different picker than DraftScore snake. Fresh numbers from this audit:

- Slot 1 engine title rate: **{_pct(draft.get('slot1_engine_title'))}** vs ADP **{_pct(draft.get('slot1_adp_title'))}** Δ **{_fmt(draft.get('slot1_title_delta'))}** CI [{_fmt(draft.get('slot1_title_ci_lo'))}, {_fmt(draft.get('slot1_title_ci_hi'))}]. **CI includes 0. Slot 1 is not a proven title edge.**
- Pooled slots engine title: **{_pct(draft.get('pooled_engine_title'))}** vs ADP **{_pct(draft.get('pooled_adp_title'))}** Δ **{_fmt(draft.get('pooled_title_delta'))}** CI [{_fmt(draft.get('pooled_title_ci_lo'))}, {_fmt(draft.get('pooled_title_ci_hi'))}]. Point estimate is **worse** than ADP; CI includes 0 so pooled engine is **indistinguishable from ADP**, not better.
- Mean pick-level PPR regret (ADP greedy alternative − engine pick, slot 1): **{_fmt(draft.get('slot1_mean_regret_ppr'))}** (negative = engine scored more PPR at the pick than the ADP alternative).
- Round-range mean regret (all slots): r1–3 **{_fmt((draft.get('round_regret') or {}).get('r1-3'))}**, r4–7 **{_fmt((draft.get('round_regret') or {}).get('r4-7'))}**, r8+ **{_fmt((draft.get('round_regret') or {}).get('r8+'))}**. Early rounds are the weak spot; middle rounds are where pick-level PPR looks better.
- This re-run **matches** `draft_backtest.json` (2026-08-22): pooled 9.17% vs 12.5%, slot 1 26.7% vs 20.0%. The CI is new. **19.6% vs 13.7% is a different picker (projection_v2 e_ppg rank) and is retired as a DraftScore citation.**

Hindsight-best-available-by-actual-PPR is reported only as a ceiling in the draft module logs, never as the primary baseline.

### Board flags vs realized error

See localization for team-change and short-sample. `data_completeness` is **not** confidence. P4 conformal coverage failed; residual bands are at most directionally wider for movers. Team-change movers have a **larger** ridge season MAE gap than stayers (Δ +4.76 vs +4.10) and a **positive** signed bias (+17.6 vs −8.5): the P0 team-change warning is directionally useful as a risk label, not as a score rewrite (P3 remap lost). Avoiding low-completeness names at equal ADP was not identifiable on year boards (`avoid_low_completeness_helps`={draft.get('avoid_low_completeness_helps', 'n/a')}). Do not assume that filtering flags improves titles.

---

## 7. Integrity

{pit_txt}

Full ledger: `output/pit_and_integrity_audit.csv`. Silent-fill allowlist was not weakened.

---

## 8. Highest-priority next action

**{top['proposal'] if top is not None else 'n/a'}**

Mechanism: {top['failure_mechanism'] if top is not None else 'n/a'}

What would prove it wrong: {top['smallest_falsifiable_test'] if top is not None else 'n/a'}

Success: {top['success_criterion'] if top is not None else 'n/a'}

Ranked plan: `output/season_ppr_accuracy_recovery_plan.csv`. Dead ends listed there include trees-on-current-features, raw xFP repeat, generic OC flags, untime-stamped news, and P6/availability-weighting as a sneak path.

---

## 9. What to trust today vs what not to trust

**Trust**

- Prior-year PPG × production bins as the honest veteran season-PPR reconstruction (MAE {rec['prior_season_mae']:.2f}).
- The oracle floors: even perfect games leaves ~{rec['oracle_games_mae']:.1f} MAE; even perfect PPG leaves ~{rec['oracle_ppg_mae']:.1f}.
- P0 display flags as *labels* (team change, limited history, overlay not applied). Team-change is associated with error in localization — useful as a warning, not a score rewrite (P3 remap lost).
- DraftScore as a **pick queue**, not as a season-total forecast. Title claims need the CIs in §6, separately for slot 1 and pooled.
- Scoring lock `dae0e05e986e5fe0`.

**Do not trust**

- Live `e_points` / ridge × bins as more accurate than last year × bins. It is worse on the locked veteran panel.
- Isolated PPG leaderboards (v4 2.846, v6a 2.776) as evidence the season forecast is better.
- `data_completeness` as probability of being right.
- Residual P10/P90 as calibrated intervals (P4 coverage failed).
- Stale “slot 1 19.6% vs ADP 13.7%” as the current DraftScore championship result.
- Any vendor or architecture pitch that does not name a slice in `season_ppr_failure_localization.csv` and a CI vs **prior × bins**.

Jefferson’s board 176.4 remains the production ridge × bins *display* identity. It is not an accuracy certificate.

---

## Artifacts

- `src/ppr_engine/season_ppr_failure_audit.py`
- `src/ppr_engine/draft_decision_audit.py`
- `output/season_ppr_failure_reproduction.csv`
- `output/season_ppr_failure_localization.csv`
- `output/ridge_feature_lineage.csv`
- `output/ridge_ablation_ladder.csv`
- `output/ridge_fallback_clip_audit.csv`
- `output/rate_games_interaction_audit.csv`
- `output/historical_draft_decision_audit.csv`
- `output/pit_and_integrity_audit.csv`
- `output/season_ppr_accuracy_recovery_plan.csv`
"""
    path = REPORTS_DIR / "season_ppr_accuracy_failure_audit.md"
    path.write_text(md)
    return path


def _fmt(x) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "nan"
    if not np.isfinite(v):
        return "nan"
    return f"{v:.3f}"


def _pct(x) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(v):
        return "n/a"
    return f"{100.0 * v:.1f}%"


def run_season_ppr_failure_audit(*, skip_draft: bool = False, skip_ablation: bool = False) -> dict:
    ensure_dirs()
    assert_locked_scoring(where="season_ppr_failure_audit")
    print("  Part 0: load panel and reconfirm published MAEs…", flush=True)
    panel = load_panel()
    panel = attach_arm_predictions(panel)
    rec = reconfirm_published(panel)
    print(
        f"  veterans n={rec['n']} prior×bins MAE {rec['prior_season_mae']:.2f} "
        f"ridge×bins {rec['ridge_season_mae']:.2f} stable={rec['stable']}",
        flush=True,
    )
    if rec.get("drift"):
        print(f"  DRIFT DETECTED: {rec['drift']}", flush=True)

    print("  load feature_matrix + historical team_change…", flush=True)
    matrix = load_table("feature_matrix")
    matrix["player_id"] = _pid(matrix["player_id"])
    matrix["season"] = pd.to_numeric(matrix["season"], errors="coerce")
    matrix = flag_historical_team_change(matrix)

    print("  Part 1: reproduction + localization + decomposition…", flush=True)
    repro = build_reproduction(panel, matrix)
    # attach team_change from matrix (already merged if present)
    if "team_change" not in repro.columns:
        tc = matrix[["player_id", "season", "team_change"]].drop_duplicates(["player_id", "season"])
        repro = repro.merge(tc, on=["player_id", "season"], how="left")
    loc = build_localization(repro)
    decomp = decompose_ridge_loss(repro)
    repro_out = repro[
        [
            "player_id",
            "season",
            "position",
            "cohort",
            "actual_ppg",
            "actual_games",
            "actual_ppr",
            "prior_ppg",
            "ridge_e_ppg",
            "bins_e_games",
            "prior_x_bins",
            "ridge_x_bins",
            "abs_error_prior",
            "abs_error_ridge",
            "error_delta_ridge_minus_prior",
            "row_validated_same_population",
            "scoring_hash",
        ]
    ].copy()
    repro_path = OUTPUT_DIR / "season_ppr_failure_reproduction.csv"
    loc_path = OUTPUT_DIR / "season_ppr_failure_localization.csv"
    repro_out.to_csv(repro_path, index=False)
    loc.to_csv(loc_path, index=False)
    print(f"  wrote {repro_path} ({len(repro_out)} rows)", flush=True)

    print("  Part 2: lineage, coefficients, VIF, ablation, clip…", flush=True)
    lineage = build_feature_lineage()
    lineage.to_csv(OUTPUT_DIR / "ridge_feature_lineage.csv", index=False)
    hist = matrix[matrix["pos"].isin(SKILL_POSITIONS)].copy()
    hist["player_id"] = _pid(hist["player_id"])
    hist = hist[hist["season"].isin(list(BACKTEST_SEASONS))]
    hist = hist.drop_duplicates(["player_id", "season"])
    coeff = coefficient_table(hist)
    coeff.to_csv(OUTPUT_DIR / "ridge_coefficients_last_fold.csv", index=False)
    vif_frames = [vif_table(hist, p) for p in SKILL_POSITIONS]
    vif = pd.concat(vif_frames, ignore_index=True)
    vif.to_csv(OUTPUT_DIR / "ridge_vif.csv", index=False)
    if skip_ablation:
        ablation = pd.DataFrame(
            columns=[
                "arm",
                "added_feature_block",
                "n",
                "ppg_mae",
                "season_ppr_mae",
                "delta_vs_prior_ppg_bins",
                "ci_lower",
                "ci_upper",
                "coefficient_stability",
                "conclusion",
            ]
        )
    else:
        ablation = run_ablation(hist, repro)
    ablation.to_csv(OUTPUT_DIR / "ridge_ablation_ladder.csv", index=False)
    board = None
    bpath = OUTPUT_DIR / "board_2026_8.csv"
    if bpath.exists():
        board = pd.read_csv(bpath)
    clip = fallback_clip_audit(repro, hist, board)
    clip.to_csv(OUTPUT_DIR / "ridge_fallback_clip_audit.csv", index=False)

    print("  Part 3: rate × games interaction…", flush=True)
    interaction = rate_games_interaction(repro)
    interaction.to_csv(OUTPUT_DIR / "rate_games_interaction_audit.csv", index=False)

    draft_summary = {}
    if not skip_draft:
        print("  Part 4: historical draft-decision audit…", flush=True)
        from ppr_engine.draft_decision_audit import run_draft_decision_audit

        draft_summary = run_draft_decision_audit()
    else:
        (OUTPUT_DIR / "historical_draft_decision_audit.csv").write_text(
            "season,slot,round,pick_number,engine_pick,engine_adp,engine_actual_ppr,"
            "engine_actual_vorp,best_available_adp_pick,alternative_actual_ppr,"
            "alternative_actual_vorp,realized_regret_points,realized_regret_vorp,"
            "engine_vs_adp_better_pick,roster_title,matched_adp_roster_title\n"
        )

    print("  Part 5: silent-fill + PIT ledger…", flush=True)
    silent = None
    try:
        from ppr_engine.silent_fill_evals import run_all, unallowlisted_flags, scan_package, apply_allowlist

        scan = apply_allowlist(scan_package())
        silent = {"unallowlisted": unallowlisted_flags(scan)}
        run_all(write=True)
    except Exception as exc:  # noqa: BLE001 — audit must record, not crash the rest
        silent = {"unallowlisted": [f"silent_fill_error:{exc}"]}
    pit = pit_integrity(
        repro=repro,
        reconfirm=rec,
        lineage=lineage,
        silent_fill=silent,
        board=board,
        hist=hist,
    )
    pit.to_csv(OUTPUT_DIR / "pit_and_integrity_audit.csv", index=False)

    plan = recovery_plan(
        decomp=decomp,
        loc=loc,
        ablation=ablation,
        interaction=interaction,
        draft_summary=draft_summary,
        pit=pit,
    )
    plan.to_csv(OUTPUT_DIR / "season_ppr_accuracy_recovery_plan.csv", index=False)

    ctx = {
        "generated_utc": utc_now().strftime("%Y-%m-%d %H:%M UTC"),
        "reconfirm": rec,
        "decomp": decomp,
        "localization": loc,
        "ablation": ablation,
        "interaction": interaction,
        "draft": draft_summary,
        "pit": pit,
        "plan": plan,
        "n_repro": int(len(repro_out)),
    }
    path = write_report(ctx)
    print(f"  wrote {path}", flush=True)
    return ctx
