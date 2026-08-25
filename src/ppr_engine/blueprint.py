"""Shared blueprint fit and rule scoring used by analysis, apply-2026, and backtest."""

from __future__ import annotations

from math import sqrt

import numpy as np
import pandas as pd
from scipy import stats

from ppr_engine.config import CORR_R_FOR_TEN, ELITE_N, LEAGUE_WINNER_ADP, SKILL_POSITIONS
from ppr_engine.features import LAG_BOOLS

PREDICTORS: list[tuple[str, str, str]] = [
    ("prev_target_share", "Prior-year target share", "usage"),
    ("prev_air_yards_share", "Prior-year air yards share", "usage"),
    ("prev_tprr", "Prior-year TPRR (proxy)", "usage"),
    ("prev_route_participation", "Prior-year route/snap participation", "usage"),
    ("prev_yprr", "Prior-year YPRR (proxy)", "efficiency"),
    ("prev_rz20_targets", "Prior-year RZ20 targets", "hvo"),
    ("prev_rz10_targets", "Prior-year RZ10 targets", "hvo"),
    ("prev_rz5_targets", "Prior-year RZ5 targets", "hvo"),
    ("prev_rz5_carries", "Prior-year inside-5 carries", "hvo"),
    ("prev_inside5_carry_share", "Prior-year inside-5 carry share", "hvo"),
    ("prev_two_min_share", "Prior-year 2-minute share", "hvo"),
    ("prev_backfield_touch_share", "Prior-year backfield touch share", "usage"),
    ("prev_pass_down_snap_share", "Prior-year pass-down carry share", "usage"),
    ("prev_route_rate_per_dropback", "Prior-year routes/targets per dropback", "usage"),
    ("prev_fpoe", "Prior-year FPOE (homemade xFP)", "efficiency"),
    ("prev_xfp_per_game", "Prior-year xFP/G", "efficiency"),
    ("prev_yac_per_rec", "Prior-year YAC/rec", "efficiency"),
    ("prev_explosive_play_rate", "Prior-year explosive play rate", "efficiency"),
    ("prev_ngs_ryoe_per_att", "Prior-year NGS RYOE/att", "efficiency"),
    ("prev_ngs_yacoe", "Prior-year NGS YACOE", "efficiency"),
    ("prev_ngs_avg_sep", "Prior-year NGS separation", "efficiency"),
    ("prev_rush_yards", "Prior-year rushing yards", "usage"),
    ("prev_sum_targets", "Prior-year targets", "usage"),
    ("prev_sum_receptions", "Prior-year receptions", "usage"),
    ("prev_sum_carries", "Prior-year carries", "usage"),
    ("prev_offense_snap_pct", "Prior-year offense snap %", "usage"),
    ("prev_ppg", "Prior-year PPG", "baseline"),
    ("prev_proe_pp", "Prior-year team PROE", "scheme"),
    ("prev_pace_plays_per_game", "Prior-year team pace", "scheme"),
    ("prev_sack_rate", "Prior-year OL sack rate (higher=worse)", "ol"),
    ("prev_hit_rate", "Prior-year OL hit rate", "ol"),
    ("prev_rush_epa", "Prior-year team rush EPA", "ol"),
    ("prev_pass_epa", "Prior-year team pass EPA", "scheme"),
    ("prev_implied_total_mean", "Prior-year Vegas implied total", "environment"),
    ("prev_sos_dvp_ppg", "Prior-year realized DVP (higher=easier)", "environment"),
    ("prev_playoff_dvp_ppg", "Prior-year W15-17 DVP", "environment"),
    ("vacated_target_share", "Vacated target share (same pos, this offseason)", "personnel"),
    ("vacated_touch_share", "Vacated touch share (same pos, this offseason)", "personnel"),
    ("next_man_target", "Next-man targets (vacated × prior target share)", "personnel"),
    ("next_man_touch", "Next-man touches (vacated × prior backfield share)", "personnel"),
    ("short_sample", "Prior-year sample under 12 games", "personnel"),
    ("new_hc", "New head coach", "scheme"),
    ("new_oc", "New OC (if known)", "scheme"),
    ("new_dc", "New DC (if known)", "scheme"),
    ("new_qb", "New primary QB", "personnel"),
    ("upcoming_sos_dvp", "Upcoming schedule DVP (prior-year opponent PPG allowed)", "environment"),
    ("acquired_via_trade", "Acquired via trade this offseason", "personnel"),
    ("trade_acquired_share", "Incoming trade volume at position", "personnel"),
    ("qb_prior_pass_epa", "Starter QB prior-year pass EPA", "personnel"),
    ("ol_upgrade_draft", "OL sack-rate improved t-2 to t-1", "ol"),
    ("role_floor", "Already had a real prior-year role", "usage"),
    ("role_x_upcoming_sos_dvp", "Role floor × upcoming SoS", "environment"),
    ("role_x_new_oc", "Role floor × new OC", "scheme"),
    ("role_x_new_qb", "Role floor × new QB", "personnel"),
    ("ol_upgrade_proxy", "OL upgrade (sack rate down YoY)", "ol"),
    ("qb_upgrade_proxy", "QB upgrade (pass EPA up YoY)", "personnel"),
    ("thin_wr_room", "Thin WR room (≤1 WR at 15%+ targets)", "personnel"),
    ("year_2_or_3", "Career year 2 or 3", "personnel"),
    ("prev_rushing_qb_400", "Prior-year 400+ rush yards (QB)", "usage"),
    ("prev_draft_round", "Draft round (lower=better capital)", "personnel"),
    ("draft_overall", "Draft overall pick", "personnel"),
    ("career_year", "Career year", "personnel"),
]

HONESTY_FEATURES = {
    "QB": [("prev_rushing_qb_400", "Prior-year 400+ rush yards (QB)")],
    "RB": [
        ("prev_offense_snap_pct", "Prior-year offense snap %"),
        ("prev_backfield_touch_share", "Prior-year backfield touch share"),
        ("next_man_touch", "Next-man touches (vacated × prior backfield share)"),
    ],
    "WR": [
        ("prev_target_share", "Prior-year target share"),
        ("next_man_target", "Next-man targets (vacated × prior target share)"),
    ],
    "TE": [
        ("prev_target_share", "Prior-year target share"),
        ("next_man_target", "Next-man targets (vacated × prior target share)"),
    ],
}


def r_to_score(r: float) -> float:
    if r is None or (isinstance(r, float) and np.isnan(r)):
        return 0.0
    return float(min(10.0, abs(r) / CORR_R_FOR_TEN * 10.0))


def safe_pointbiserial(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    d = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": y.astype(float)})
    d = d.dropna()
    if d["x"].nunique() < 2 or len(d) < 12:
        return (np.nan, np.nan, len(d))
    r, p = stats.pointbiserialr(d["y"], d["x"])
    return float(r), float(p), int(len(d))


def safe_spearman(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    d = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")})
    d = d.dropna()
    if d["x"].nunique() < 2 or len(d) < 12:
        return (np.nan, np.nan, len(d))
    r, p = stats.spearmanr(d["x"], d["y"])
    return float(r), float(p), int(len(d))


def ci_r(r: float, n: int) -> tuple[float, float]:
    if n < 8 or r is None or np.isnan(r) or abs(r) >= 0.999:
        return (np.nan, np.nan)
    z = 0.5 * np.log((1 + r) / (1 - r))
    se = 1 / sqrt(n - 3)
    return float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))


def correlate(eligible: pd.DataFrame) -> pd.DataFrame:
    """Point-biserial vs elite and Spearman vs PPG, one row per pos × feature."""
    rows = []
    for pos in SKILL_POSITIONS:
        sub = eligible[eligible["pos"] == pos].copy()
        y_elite = sub["elite"].astype(int)
        y_ppg = sub["ppg"]
        for col, label, family in PREDICTORS:
            if col not in sub.columns:
                continue
            r_b, p_b, n_b = safe_pointbiserial(sub[col], y_elite)
            r_s, p_s, n_s = safe_spearman(sub[col], y_ppg)
            lo, hi = ci_r(r_b, n_b)
            rows.append(
                {
                    "pos": pos,
                    "feature": col,
                    "label": label,
                    "family": family,
                    "r_elite": None if np.isnan(r_b) else round(r_b, 4),
                    "p_elite": None if np.isnan(p_b) else round(p_b, 4),
                    "n_elite": n_b,
                    "r_elite_lo": None if np.isnan(lo) else round(lo, 4),
                    "r_elite_hi": None if np.isnan(hi) else round(hi, 4),
                    "score_0_10": round(r_to_score(r_b), 1) if not np.isnan(r_b) else 0.0,
                    "r_ppg": None if np.isnan(r_s) else round(r_s, 4),
                    "p_ppg": None if np.isnan(p_s) else round(p_s, 4),
                    "n_ppg": n_s,
                    "direction": (
                        "positive"
                        if (not np.isnan(r_b) and r_b > 0)
                        else "negative"
                        if (not np.isnan(r_b) and r_b < 0)
                        else "na"
                    ),
                }
            )
    return pd.DataFrame(rows)


def fit_blueprints(eligible: pd.DataFrame, corr: pd.DataFrame | None = None, *, min_n: int = 20) -> dict:
    """Fit 3–5 rules per position on `eligible` only (no holdout leakage)."""
    if corr is None:
        corr = correlate(eligible)
    return {pos: _blueprint_one(eligible, corr, pos, min_n=min_n) for pos in SKILL_POSITIONS}


def _blueprint_one(df: pd.DataFrame, corr: pd.DataFrame, pos: str, *, min_n: int) -> dict:
    c = corr[corr["pos"] == pos].copy()
    c = c[c["n_elite"] >= min_n]
    c = c.sort_values("score_0_10", ascending=False)
    preferred = c[c["family"].isin(["usage", "hvo", "personnel", "efficiency", "scheme"])]
    top = pd.concat([preferred.head(8), c.head(8)]).drop_duplicates("feature")
    rules = []
    sub = df[df["pos"] == pos]
    elite = sub[sub["elite"]]
    lw = sub[sub["league_winner"]] if "league_winner" in sub.columns else elite.iloc[0:0]
    for _, row in top.iterrows():
        feat = row["feature"]
        if feat not in sub.columns:
            continue
        series = pd.to_numeric(elite[feat], errors="coerce") if feat in elite.columns else pd.Series(dtype=float)
        flag_names = set(LAG_BOOLS) | {f"prev_{b}" for b in LAG_BOOLS}
        uniq = set(pd.to_numeric(sub[feat], errors="coerce").dropna().unique()) if feat in sub.columns else set()
        is_flag = feat in flag_names or feat.replace("prev_", "") in flag_names or (
            len(uniq) > 0 and uniq <= {0.0, 1.0}
        )
        if is_flag:
            elite_rate = (
                float(pd.to_numeric(elite[feat], errors="coerce").fillna(0).mean()) if feat in elite.columns else 0
            )
            if elite_rate < 0.15:
                continue
            rules.append(
                {
                    "feature": feat,
                    "label": row["label"],
                    "kind": "flag",
                    "need": True,
                    "score": row["score_0_10"],
                    "r": row["r_elite"],
                }
            )
            if len(rules) >= 5:
                break
            continue
        if series.dropna().empty:
            continue
        if row["direction"] == "negative":
            rules.append(
                {
                    "feature": feat,
                    "label": row["label"],
                    "kind": "max",
                    "threshold": round(float(series.median()), 4),
                    "score": row["score_0_10"],
                    "r": row["r_elite"],
                }
            )
        else:
            rules.append(
                {
                    "feature": feat,
                    "label": row["label"],
                    "kind": "min",
                    "threshold": round(float(series.quantile(0.40)), 4),
                    "score": row["score_0_10"],
                    "r": row["r_elite"],
                }
            )
        if len(rules) >= 5:
            break
    volume_feats = {
        "QB": ("prev_rush_yards", "Prior-year rushing yards"),
        "RB": ("prev_target_share", "Prior-year target share"),
        "WR": ("prev_target_share", "Prior-year target share"),
        "TE": ("prev_route_participation", "Prior-year route/snap participation"),
    }
    already = {r["feature"] for r in rules}
    vf, vl = volume_feats[pos]
    if vf not in already and vf in sub.columns:
        series = pd.to_numeric(elite[vf], errors="coerce")
        if series.dropna().any():
            rules.insert(
                0,
                {
                    "feature": vf,
                    "label": vl,
                    "kind": "min",
                    "threshold": round(float(series.quantile(0.40)), 4),
                    "score": None,
                    "r": None,
                },
            )
            rules = rules[:5]
    return {
        "pos": pos,
        "elite_n": ELITE_N[pos],
        "n_elite_seasons": int(elite.shape[0]),
        "n_league_winners": int(lw.shape[0]),
        "rules": rules[:5],
        "league_winner_adp_cutoff": LEAGUE_WINNER_ADP,
    }


def eval_rules(
    row: pd.Series,
    rules: list[dict],
    *,
    fallback_contemporaneous: bool = True,
) -> tuple[int, list[str]]:
    """Score one player against fitted rules.

    `fallback_contemporaneous=False` for backtest (no same-season leakage).
    """
    hits = 0
    detail = []
    for rule in rules:
        feat = rule["feature"]
        val = row.get(feat)
        if (
            fallback_contemporaneous
            and (val is None or (isinstance(val, float) and np.isnan(val)))
            and isinstance(feat, str)
            and feat.startswith("prev_")
        ):
            val = row.get(feat.replace("prev_", "", 1))
        kind = rule["kind"]
        ok = False
        if kind == "flag":
            try:
                ok = bool(float(val) >= 0.5)
            except (TypeError, ValueError):
                ok = bool(val) and not (isinstance(val, float) and np.isnan(val))
        elif kind == "min":
            try:
                ok = float(val) >= float(rule["threshold"])
            except (TypeError, ValueError):
                ok = False
        elif kind == "max":
            try:
                ok = float(val) <= float(rule["threshold"])
            except (TypeError, ValueError):
                ok = False
        if ok:
            hits += 1
            detail.append(f"{rule['label']}: HIT")
        else:
            detail.append(f"{rule['label']}: miss")
    return hits, detail
