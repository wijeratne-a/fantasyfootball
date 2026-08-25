"""Smoothed P_market: elite rate vs positional ADP rank (not coarse bins)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ppr_engine.config import MIN_GAMES, P_MARKET_SHRINK_K, P_MARKET_SMOOTH_WINDOW, SEASONS, SKILL_POSITIONS


def adp_pos_rank(df: pd.DataFrame, season_col: str = "season") -> pd.Series:
    """1-indexed rank by ADP within season×position (or position if no season)."""
    rank = pd.Series(np.nan, index=df.index, dtype=float)
    if df.empty or "adp" not in df.columns or "pos" not in df.columns:
        return rank
    if season_col in df.columns and df[season_col].notna().any():
        groups = df.groupby([season_col, "pos"], sort=False)
    else:
        groups = df.groupby("pos", sort=False)
    for _, g in groups:
        has = g["adp"].notna()
        if not has.any():
            continue
        rank.loc[g.index[has]] = g.loc[has, "adp"].rank(method="first")
    return rank


def adp_bin(pos: str, rank) -> str:
    """Coarse bins kept for diagnostics; scoring uses the smooth curve."""
    if pd.isna(rank):
        return "no_adp"
    r = int(rank)
    if pos in ("QB", "TE"):
        if r <= 6:
            return "1-6"
        if r <= 12:
            return "7-12"
        if r <= 18:
            return "13-18"
        if r <= 24:
            return "19-24"
        return "25+"
    if r <= 12:
        return "1-12"
    if r <= 24:
        return "13-24"
    if r <= 36:
        return "25-36"
    if r <= 48:
        return "37-48"
    return "49+"


def attach_adp_bin(df: pd.DataFrame, season_col: str = "season") -> pd.DataFrame:
    out = df.copy()
    ranks = adp_pos_rank(out, season_col=season_col)
    out["adp_pos_rank"] = ranks
    out["adp_bin"] = [adp_bin(str(p), r) for p, r in zip(out["pos"], ranks)]
    return out


def _pava_increasing(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Pool-adjacent-violators for a weighted increasing sequence."""
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    n = len(y)
    if n == 0:
        return y
    sy = [y[0] * w[0]]
    sw = [w[0]]
    ln = [1]
    for i in range(1, n):
        sy.append(y[i] * w[i])
        sw.append(w[i])
        ln.append(1)
        while len(sy) >= 2:
            a_prev = sy[-2] / max(sw[-2], 1e-12)
            a_cur = sy[-1] / max(sw[-1], 1e-12)
            if a_prev <= a_cur + 1e-15:
                break
            sy[-2] += sy[-1]
            sw[-2] += sw[-1]
            ln[-2] += ln[-1]
            sy.pop()
            sw.pop()
            ln.pop()
    out = []
    for tot, wt, k in zip(sy, sw, ln):
        out.extend([tot / max(wt, 1e-12)] * k)
    return np.asarray(out, dtype=float)


def _smooth_pos(ranks: np.ndarray, elite: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Local mean (±window) + shrinkage + isotonic decreasing in ADP rank."""
    if len(ranks) == 0:
        return np.array([1.0]), np.array([0.2])
    max_r = int(max(1, np.nanmax(ranks)))
    xs = np.arange(1, max_r + 1, dtype=float)
    win = P_MARKET_SMOOTH_WINDOW
    k = P_MARKET_SHRINK_K
    pos_mean = float(np.nanmean(elite)) if len(elite) else 0.2
    rates = np.empty_like(xs)
    weights = np.empty_like(xs)
    for i, r in enumerate(xs):
        mask = np.abs(ranks - r) <= win
        n = int(mask.sum())
        weights[i] = n
        loc = float(elite[mask].mean()) if n else pos_mean
        rates[i] = (n * loc + k * pos_mean) / (n + k)
    fitted = -_pava_increasing(-rates, np.maximum(weights, 1.0))
    return xs, np.clip(fitted, 0.02, 0.98)


def fit_smooth_curves(hist: pd.DataFrame) -> dict:
    """Leave-one-year or pooled: pos → (ranks, elite_rate) decreasing in rank."""
    h = hist[hist["pos"].isin(SKILL_POSITIONS)].copy() if not hist.empty else hist
    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    pos_rate = pd.Series(dtype=float)
    overall = 0.2
    if h is None or h.empty or "elite" not in h.columns:
        return {"curves": curves, "pos_rate": pos_rate, "overall": overall}
    h = attach_adp_bin(h)
    pos_rate = h.groupby("pos")["elite"].mean()
    overall = float(h["elite"].mean())
    for pos, g in h.groupby("pos"):
        r = pd.to_numeric(g["adp_pos_rank"], errors="coerce").to_numpy(dtype=float)
        y = g["elite"].astype(float).to_numpy()
        ok = np.isfinite(r)
        if ok.sum() < 5:
            continue
        curves[str(pos)] = _smooth_pos(r[ok], y[ok])
    return {"curves": curves, "pos_rate": pos_rate, "overall": overall}


def eval_p_market(rank, pos: str, fitted: dict) -> float:
    curves = fitted.get("curves") or {}
    pos_rate = fitted.get("pos_rate", pd.Series(dtype=float))
    overall = float(fitted.get("overall", 0.2))
    fb = float(pos_rate.get(pos, overall)) if len(pos_rate) else overall
    if pd.isna(rank):
        return fb * 0.5
    xs_ys = curves.get(str(pos))
    if not xs_ys:
        return fb
    xs, ys = xs_ys
    r = float(rank)
    if r <= xs[0]:
        return float(ys[0])
    if r >= xs[-1]:
        return float(ys[-1])
    return float(np.interp(r, xs, ys))


def assign_p_market_smooth(df: pd.DataFrame, fitted: dict) -> pd.Series:
    tagged = attach_adp_bin(df)
    vals = [
        eval_p_market(r, str(p), fitted)
        for r, p in zip(tagged["adp_pos_rank"], tagged["pos"])
    ]
    return pd.Series(vals, index=df.index, dtype=float)


def bin_elite_rates(hist: pd.DataFrame) -> tuple[pd.Series, pd.Series, float]:
    """Legacy coarse bins (diagnostics / fallback)."""
    h = hist[hist["pos"].isin(SKILL_POSITIONS)].copy()
    if h.empty or "elite" not in h.columns:
        empty = pd.Series(dtype=float)
        return empty, empty, 0.2
    h = attach_adp_bin(h)
    bin_rate = h.groupby(["pos", "adp_bin"])["elite"].mean()
    pos_rate = h.groupby("pos")["elite"].mean()
    overall = float(h["elite"].mean())
    return bin_rate, pos_rate, overall


def assign_p_market(
    df: pd.DataFrame,
    bin_rate: pd.Series,
    pos_rate: pd.Series,
    overall: float,
) -> pd.Series:
    tagged = attach_adp_bin(df)
    keys = pd.MultiIndex.from_arrays([tagged["pos"].astype(str), tagged["adp_bin"]])
    mapped = bin_rate.reindex(keys).to_numpy(dtype=float) if len(bin_rate) else np.full(len(df), np.nan)
    pos_fb = tagged["pos"].map(pos_rate).to_numpy(dtype=float) if len(pos_rate) else np.full(len(df), np.nan)
    out = np.where(np.isfinite(mapped), mapped, pos_fb)
    out = np.where(np.isfinite(out), out, overall)
    return pd.Series(out, index=df.index, dtype=float)


def p_market_leave_one_year(df: pd.DataFrame, hist: pd.DataFrame) -> pd.Series:
    """Walk-forward smooth P_market: curves from seasons strictly before holdout."""
    out = pd.Series(np.nan, index=df.index, dtype=float)
    if df.empty or "season" not in df.columns:
        return out
    hist_s = pd.to_numeric(hist.get("season"), errors="coerce")
    for year in sorted(pd.to_numeric(df["season"], errors="coerce").dropna().unique()):
        train = hist[hist_s < year]
        hold = df[pd.to_numeric(df["season"], errors="coerce") == year]
        if hold.empty:
            continue
        if train.empty:
            train = hist
        fitted = fit_smooth_curves(train)
        out.loc[hold.index] = assign_p_market_smooth(hold, fitted)
    return out


def p_market_pooled(df: pd.DataFrame, hist: pd.DataFrame) -> pd.Series:
    """Pooled smooth curve (apply-time boards with no holdout year)."""
    fitted = fit_smooth_curves(hist)
    return assign_p_market_smooth(df, fitted)


def eligible_history(matrix: pd.DataFrame) -> pd.DataFrame:
    """Labeled eligible rows used to estimate market conversion."""
    s = pd.to_numeric(matrix.get("season"), errors="coerce")
    g = pd.to_numeric(matrix.get("games"), errors="coerce")
    return matrix[s.isin(SEASONS) & g.ge(MIN_GAMES)].copy()
