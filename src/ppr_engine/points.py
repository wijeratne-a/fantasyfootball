"""Walk-forward E[PPG | plays]. Separate from frozen spec A P(elite)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ppr_engine.config import EP_L2, EP_PPG_CLIP, MIN_GAMES, SKILL_POSITIONS
from ppr_engine.model import PE_FEATURES_A, _design

# Spec A role set plus prior PPG / experience. Never used inside the elite logit.
EP_FEATURES: dict[str, list[str]] = {
    "QB": [
        "prev_rush_yards",
        "prev_rushing_qb_400",
        "prev_sum_carries",
        "prev_xfp_per_game",
        "prev_games",
        "prev_ppg",
        "career_year",
        "prev_sum_passing_attempts",
    ],
    "RB": [
        "prev_offense_snap_pct",
        "prev_backfield_touch_share",
        "prev_sum_carries",
        "prev_sum_receptions",
        "prev_inside5_carry_share",
        "next_man_touch",
        "prev_games",
        "prev_ppg",
        "career_year",
    ],
    "WR": [
        "prev_target_share",
        "prev_air_yards_share",
        "prev_route_participation",
        "next_man_target",
        "prev_games",
        "prev_ppg",
        "career_year",
        "prev_yprr",
    ],
    "TE": [
        "prev_target_share",
        "prev_route_participation",
        "prev_sum_targets",
        "next_man_target",
        "prev_games",
        "prev_ppg",
        "career_year",
    ],
}

# Keep a reference so a future A' collinearity pass can see what the logit uses.
_ = PE_FEATURES_A


def fit_e_ppg(train: pd.DataFrame) -> dict[str, dict]:
    """Ridge E[PPG] per position on eligible (games ≥ 8) train rows."""
    models = {}
    for pos in SKILL_POSITIONS:
        sub = train[train["pos"] == pos].copy()
        models[pos] = _fit_ridge(sub, EP_FEATURES[pos])
    return models


def predict_e_ppg(df: pd.DataFrame, models: dict[str, dict]) -> pd.Series:
    out = pd.Series(np.nan, index=df.index, dtype=float)
    lo, hi = EP_PPG_CLIP
    for pos in SKILL_POSITIONS:
        mask = df["pos"] == pos
        if not mask.any() or pos not in models:
            continue
        pred = _predict_ridge(df.loc[mask], models[pos])
        out.loc[mask] = np.clip(pred, lo, hi)
    return out


def e_ppg_leave_one_year(df: pd.DataFrame, hist: pd.DataFrame) -> pd.Series:
    """Walk-forward: fit on earlier eligible seasons, predict the holdout board."""
    out = pd.Series(np.nan, index=df.index, dtype=float)
    if df.empty or "season" not in df.columns:
        return out
    hist_s = pd.to_numeric(hist.get("season"), errors="coerce")
    games = pd.to_numeric(hist.get("games"), errors="coerce") if "games" in hist.columns else pd.Series(dtype=float)
    for year in sorted(pd.to_numeric(df["season"], errors="coerce").dropna().unique()):
        hold = df[pd.to_numeric(df["season"], errors="coerce") == year]
        if hold.empty:
            continue
        train = hist[hist_s < year]
        if "games" in hist.columns:
            train = train[games.reindex(train.index).ge(MIN_GAMES).fillna(False)]
        if train.empty:
            train = hist[games.ge(MIN_GAMES).fillna(False)] if "games" in hist.columns else hist
        if train.empty:
            continue
        models = fit_e_ppg(train)
        out.loc[hold.index] = predict_e_ppg(hold, models)
    return out


def attach_e_ppg_z(df: pd.DataFrame, col: str = "e_ppg") -> pd.Series:
    """Within-position z-score, clipped to ±2.5 so δ stays on a probability-like scale."""
    if col not in df.columns or "pos" not in df.columns:
        return pd.Series(0.0, index=df.index, dtype=float)
    x = pd.to_numeric(df[col], errors="coerce")
    z = pd.Series(0.0, index=df.index, dtype=float)
    for pos, g in df.groupby("pos"):
        xi = pd.to_numeric(g[col], errors="coerce")
        mu = float(xi.mean()) if xi.notna().any() else 0.0
        sd = float(xi.std()) if xi.notna().any() else 0.0
        if not np.isfinite(sd) or sd < 1e-6:
            z.loc[g.index] = 0.0
        else:
            z.loc[g.index] = ((xi - mu) / sd).fillna(0.0)
    return z.clip(-2.5, 2.5)


def e_ppg_metrics(df: pd.DataFrame, pred_col: str = "e_ppg", actual_col: str = "ppg") -> dict:
    """RMSE/MAE vs realized PPG on eligible rows. Not a top-N vs ADP metric."""
    if df is None or df.empty or pred_col not in df.columns or actual_col not in df.columns:
        return {"n": 0, "rmse": None, "mae": None}
    g = pd.to_numeric(df.get("games"), errors="coerce") if "games" in df.columns else pd.Series(MIN_GAMES, index=df.index)
    pred = pd.to_numeric(df[pred_col], errors="coerce")
    y = pd.to_numeric(df[actual_col], errors="coerce")
    m = g.ge(MIN_GAMES) & pred.notna() & y.notna()
    if not m.any():
        return {"n": 0, "rmse": None, "mae": None}
    err = pred[m] - y[m]
    return {
        "n": int(m.sum()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "mae": float(err.abs().mean()),
    }


def _fit_ridge(sub: pd.DataFrame, cols: list[str], ycol: str = "ppg", l2: float = EP_L2) -> dict:
    y = pd.to_numeric(sub[ycol], errors="coerce") if ycol in sub.columns else pd.Series(dtype=float)
    keep_rows = y.notna()
    yv = y[keep_rows].to_numpy(dtype=float)
    mean_y = float(yv.mean()) if len(yv) else 12.0
    if len(yv) < 25:
        return {"kind": "mean", "mean": mean_y, "features": [], "medians": {}}
    X, keep, med = _design(sub.loc[keep_rows], cols)
    if X.shape[1] == 0:
        return {"kind": "mean", "mean": mean_y, "features": [], "medians": med}
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    z = (X - mu) / sd
    yc = yv - yv.mean()
    k = z.shape[1]
    a = z.T @ z + float(l2) * np.eye(k)
    try:
        w = np.linalg.solve(a, z.T @ yc)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(a, z.T @ yc, rcond=None)[0]
    return {
        "kind": "ridge",
        "w": w.tolist(),
        "intercept": float(yv.mean()),
        "mu": mu.tolist(),
        "sd": sd.tolist(),
        "features": keep,
        "medians": med,
        "n": int(len(yv)),
    }


def _predict_ridge(sub: pd.DataFrame, model: dict) -> np.ndarray:
    if model.get("kind") != "ridge":
        return np.full(len(sub), float(model.get("mean", 12.0)))
    x, _, _ = _design(sub, model["features"], model.get("medians"))
    if x.shape[1] != len(model["features"]):
        return np.full(len(sub), float(model.get("intercept", 12.0)))
    mu = np.asarray(model["mu"], dtype=float)
    sd = np.asarray(model["sd"], dtype=float)
    w = np.asarray(model["w"], dtype=float)
    z = (x - mu) / sd
    return model["intercept"] + z @ w
