"""Walk-forward P(elite) from lagged role + next-man + short-sample (no sklearn)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ppr_engine.config import SHORT_SAMPLE_PENALTY, SKILL_POSITIONS

# Draft-weekend only. Do not include same-season target share or PPG.
PE_FEATURES_A: dict[str, list[str]] = {
    "QB": [
        "prev_rush_yards",
        "prev_rushing_qb_400",
        "prev_sum_carries",
        "prev_xfp_per_game",
        "prev_games",
        "short_sample",
    ],
    "RB": [
        "prev_offense_snap_pct",
        "prev_backfield_touch_share",
        "prev_sum_carries",
        "prev_sum_receptions",
        "prev_inside5_carry_share",
        "next_man_touch",
        "prev_games",
        "short_sample",
    ],
    "WR": [
        "prev_target_share",
        "prev_air_yards_share",
        "prev_route_participation",
        "next_man_target",
        "prev_games",
        "short_sample",
    ],
    "TE": [
        "prev_target_share",
        "prev_route_participation",
        "prev_sum_targets",
        "next_man_target",
        "prev_games",
        "short_sample",
    ],
}

CONTEXT_INTERACTIONS = [
    "role_floor",
    "role_x_new_oc",
    "role_x_new_dc",
    "role_x_new_hc",
    "role_x_new_qb",
    "role_x_upcoming_sos_dvp",
    "role_x_acquired_via_trade",
    "role_x_trade_acquired_share",
    "role_x_qb_prior_pass_epa",
    "role_x_ol_upgrade_draft",
]

# Spec D: weighted opportunity / WOPR / shrinkage / historical deltas. No short-sample haircut.
PE_FEATURES_D: dict[str, list[str]] = {
    "QB": [
        "prev_rush_yards_per_game_shrunk",
        "prev_pass_attempts_per_game_shrunk",
        "prev_xfp_per_game_shrunk",
        "prev_games",
        "delta_xfp_per_game",
    ],
    "RB": [
        "prev_offense_snap_pct",
        "prev_backfield_touch_share",
        "prev_weighted_opp_per_game_shrunk",
        "prev_inside5_carry_share",
        "next_man_touch",
        "prev_games",
        "delta_backfield_touch_share",
        "delta_weighted_opp_per_game",
    ],
    "WR": [
        "prev_wopr_shrunk",
        "prev_route_participation",
        "next_man_target",
        "prev_games",
        "delta_wopr",
    ],
    "TE": [
        "prev_wopr_shrunk",
        "prev_route_participation",
        "next_man_target",
        "prev_games",
        "delta_wopr",
    ],
}

# Spec E: QB efficiency (FP/DB + rush/game + EPA/DB); WR keeps usage and adds YPRR.
PE_FEATURES_E: dict[str, list[str]] = {
    "QB": [
        "prev_fp_per_dropback",
        "prev_rush_yards_per_game",
        "prev_pass_epa",
        "prev_games",
        "short_sample",
    ],
    "RB": list(PE_FEATURES_A["RB"]),
    "WR": [
        "prev_target_share",
        "prev_air_yards_share",
        "prev_route_participation",
        "prev_yprr",
        "next_man_target",
        "prev_games",
        "short_sample",
    ],
    "TE": list(PE_FEATURES_A["TE"]),
}

# Spec ERA: role from A, but volume is within-season z (16 vs 17 games / passing boom),
# plus lagged league single-high rate and scheme × role interactions.
PE_FEATURES_ERA: dict[str, list[str]] = {
    "QB": [
        "prev_rush_yards_z",
        "prev_sum_carries_z",
        "prev_xfp_per_game",
        "prev_games",
        "short_sample",
        "prev_league_single_high_rate",
        "era_two_high",
        "rush_z_x_two_high",
    ],
    "RB": [
        "prev_offense_snap_pct",
        "prev_backfield_touch_share",
        "prev_sum_carries_z",
        "prev_sum_receptions_z",
        "prev_inside5_carry_share",
        "next_man_touch",
        "prev_games",
        "short_sample",
        "prev_league_single_high_rate",
        "rec_z_x_two_high",
    ],
    "WR": [
        "prev_target_share",
        "prev_air_yards_share",
        "prev_route_participation",
        "next_man_target",
        "prev_games",
        "short_sample",
        "prev_league_single_high_rate",
        "air_x_single_high",
        "era_two_high",
    ],
    "TE": [
        "prev_target_share",
        "prev_route_participation",
        "prev_sum_targets_z",
        "next_man_target",
        "prev_games",
        "short_sample",
        "prev_league_single_high_rate",
        "era_two_high",
    ],
}

PE_FEATURES: dict[str, list[str]] = PE_FEATURES_A
PE_FEATURES_C: dict[str, list[str]] = {
    pos: list(cols) + list(CONTEXT_INTERACTIONS) for pos, cols in PE_FEATURES_A.items()
}


def feature_set(spec: str) -> dict[str, list[str]]:
    s = spec.upper()
    if s == "ERA":
        return PE_FEATURES_ERA
    if s == "E":
        return PE_FEATURES_E
    if s == "D":
        return PE_FEATURES_D
    if s == "C":
        return PE_FEATURES_C
    return PE_FEATURES_A


def fit_p_elite(train: pd.DataFrame, spec: str = "A") -> dict[str, dict]:
    """Fit one L2 logistic per position on `train` (eligible rows only)."""
    feats = feature_set(spec)
    models = {}
    for pos in SKILL_POSITIONS:
        sub = train[train["pos"] == pos].copy()
        models[pos] = _fit_one(sub, feats[pos])
    return models


def predict_p_elite(df: pd.DataFrame, models: dict[str, dict], *, apply_short_penalty: bool = True) -> pd.Series:
    """Return P(elite) aligned to `df` index. Short samples are discounted after the model."""
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for pos in SKILL_POSITIONS:
        mask = df["pos"] == pos
        if not mask.any() or pos not in models:
            continue
        p = _predict_one(df.loc[mask], models[pos])
        if apply_short_penalty and "short_sample" in df.columns:
            short = df.loc[mask, "short_sample"].fillna(False).astype(bool)
            p = np.where(short.to_numpy(), p * SHORT_SAMPLE_PENALTY, p)
        out.loc[mask] = p
    return out


def _design(df: pd.DataFrame, cols: list[str], medians: dict[str, float] | None = None) -> tuple[np.ndarray, list[str], dict[str, float]]:
    used = [c for c in cols if c in df.columns]
    med = dict(medians or {})
    mats = []
    keep = []
    for c in used:
        x = pd.to_numeric(df[c], errors="coerce")
        if c not in med:
            med[c] = float(x.median()) if x.notna().any() else 0.0
        x = x.fillna(med[c])
        if x.nunique() < 2:
            continue
        mats.append(x.to_numpy(dtype=float))
        keep.append(c)
    if not mats:
        return np.zeros((len(df), 0)), [], med
    return np.column_stack(mats), keep, med


def _fit_one(sub: pd.DataFrame, cols: list[str]) -> dict:
    y = sub["elite"].fillna(False).astype(int).to_numpy()
    X, keep, med = _design(sub, cols)
    n_elite = int(y.sum())
    if X.shape[1] == 0 or n_elite < 6 or (len(y) - n_elite) < 6:
        return {"kind": "base_rate", "p": float(y.mean()) if len(y) else 0.15, "features": [], "medians": med}
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = (X - mu) / sd
    k = Z.shape[1]
    n = Z.shape[0]
    l2 = 1.0

    def nll(theta: np.ndarray) -> float:
        b, w = theta[0], theta[1:]
        z = np.clip(b + Z @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        ll = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
        return float(ll + l2 * (w @ w) / (2 * n))

    res = minimize(nll, np.zeros(k + 1), method="L-BFGS-B")
    return {
        "kind": "logit",
        "theta": res.x.tolist(),
        "mu": mu.tolist(),
        "sd": sd.tolist(),
        "features": keep,
        "medians": med,
        "n": int(n),
        "n_elite": n_elite,
    }


def _predict_one(sub: pd.DataFrame, model: dict) -> np.ndarray:
    if model.get("kind") != "logit":
        return np.full(len(sub), float(model.get("p", 0.15)))
    X, _, _ = _design(sub, model["features"], model.get("medians"))
    if X.shape[1] != len(model["features"]):
        return np.full(len(sub), float(model.get("p", 0.15)))
    mu = np.asarray(model["mu"], dtype=float)
    sd = np.asarray(model["sd"], dtype=float)
    Z = (X - mu) / sd
    theta = np.asarray(model["theta"], dtype=float)
    z = np.clip(theta[0] + Z @ theta[1:], -30, 30)
    return 1.0 / (1.0 + np.exp(-z))
