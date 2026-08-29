"""P(plays) separate from spec A: P(elite | role) × P(available)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ppr_engine.config import HEALTH_SHRINK_K, MIN_GAMES, SKILL_POSITIONS
from ppr_engine.league import nfl_games_in_season
from ppr_engine.market import adp_pos_rank


def _bin_prev_games(g) -> str:
    # NaN is genuinely unknown (no prior NFL season), not a measured 0 games.
    if pd.isna(g):
        return "unk"
    x = float(g)
    if x <= 4:
        return "0-4"
    if x <= 7:
        return "5-7"
    if x <= 11:
        return "8-11"
    if x <= 15:
        return "12-15"
    return "16+"


def _bin_exp(y) -> str:
    # NaN is genuinely unknown (undrafted / missing roster year), not 0 years.
    if pd.isna(y):
        return "unk"
    x = float(y)
    if x <= 1:
        return "0-1"
    if x <= 3:
        return "2-3"
    if x <= 7:
        return "4-7"
    return "8+"


def _exp_col(df: pd.DataFrame) -> pd.Series:
    for c in ("prev_years_exp", "years_exp", "career_year"):
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def _prev_games_col(df: pd.DataFrame) -> pd.Series:
    for c in ("prev_games", "games_prior", "games"):
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def _bin_injury(w) -> str:
    # NaN means the injury feed did not cover this season (or player_id is
    # missing), not "never listed." Covered-season never-listed is filled to 0
    # in features._fillna_injury_weeks_covered_seasons before this bin runs.
    # Treating that remaining NaN as unk is deliberate: unknown feed ≠ healthy.
    if pd.isna(w):
        return "unk"
    x = float(w)
    if x <= 0:
        return "0"
    if x <= 3:
        return "1-3"
    return "4+"


def _injury_col(df: pd.DataFrame) -> pd.Series:
    for c in ("prev_injury_out_weeks", "injury_out_weeks"):
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def fit_p_plays(hist: pd.DataFrame) -> dict:
    """Empirical P(games ≥ 8) by pos × prior-games × experience, with shrinkage.

    Spec A stays P(elite | in the ≥8-game sample). This is P(available).
    Also stores E[games] in the same cells, plus an injury-week multiplier.
    """
    h = hist[hist["pos"].isin(SKILL_POSITIONS)].copy() if not hist.empty else hist
    empty = {
        "cell": pd.Series(dtype=float),
        "cell_games": pd.Series(dtype=float),
        "pos": pd.Series(dtype=float),
        "pos_games": pd.Series(dtype=float),
        "inj_factor": pd.Series(dtype=float),
        "overall": 0.75,
        "overall_games": 12.0,
        "rank_typical": pd.Series(dtype=float),
        "pos_typical": pd.Series(dtype=float),
    }
    if h is None or h.empty or "games" not in h.columns:
        return empty
    games = pd.to_numeric(h["games"], errors="coerce")
    played = games.ge(MIN_GAMES).astype(float)
    h = h.assign(
        _pg=_prev_games_col(h).map(_bin_prev_games),
        _exp=_exp_col(h).map(_bin_exp),
        _inj=_injury_col(h).map(_bin_injury),
        _played=played,
        _games=games,
    )
    h = h[h["_played"].notna() & h["_games"].notna()]
    if h.empty:
        return empty
    k = HEALTH_SHRINK_K
    pos_rate = h.groupby("pos")["_played"].mean()
    pos_games = h.groupby("pos")["_games"].mean()
    overall = float(h["_played"].mean())
    overall_games = float(h["_games"].mean())
    cell = h.groupby(["pos", "_pg", "_exp"])["_played"].agg(["mean", "size"])
    cell_g = h.groupby(["pos", "_pg", "_exp"])["_games"].agg(["mean", "size"])
    shrunk = []
    shrunk_g = []
    for (pos, pg, exp), row in cell.iterrows():
        pr = float(pos_rate.get(pos, overall))
        n = float(row["size"])
        rate = (n * float(row["mean"]) + k * pr) / (n + k)
        shrunk.append(((pos, pg, exp), rate))
    for (pos, pg, exp), row in cell_g.iterrows():
        pgm = float(pos_games.get(pos, overall_games))
        n = float(row["size"])
        mu = (n * float(row["mean"]) + k * pgm) / (n + k)
        shrunk_g.append(((pos, pg, exp), mu))
    cell_s = pd.Series({k: v for k, v in shrunk})
    cell_gs = pd.Series({k: v for k, v in shrunk_g})

    inj = h.groupby(["pos", "_inj"])["_games"].agg(["mean", "size"])
    inj_factor = []
    for (pos, ib), row in inj.iterrows():
        pgm = float(pos_games.get(pos, overall_games))
        if pgm <= 0:
            inj_factor.append(((pos, ib), 1.0))
            continue
        n = float(row["size"])
        raw = float(row["mean"]) / pgm
        fac = (n * raw + k * 1.0) / (n + k)
        inj_factor.append(((pos, ib), float(np.clip(fac, 0.55, 1.15))))
    inj_s = pd.Series({k: v for k, v in inj_factor})

    tagged = h.copy()
    tagged["adp_pos_rank"] = adp_pos_rank(tagged)
    rank_typ = tagged.groupby(["pos", tagged["adp_pos_rank"].round(0)])["_played"].mean()
    return {
        "cell": cell_s,
        "cell_games": cell_gs,
        "pos": pos_rate,
        "pos_games": pos_games,
        "inj_factor": inj_s,
        "overall": overall,
        "overall_games": overall_games,
        "rank_typical": rank_typ,
        "pos_typical": pos_rate,
    }


def assign_p_plays(df: pd.DataFrame, model: dict) -> pd.Series:
    pg = _prev_games_col(df).map(_bin_prev_games)
    exp = _exp_col(df).map(_bin_exp)
    pos = df["pos"].astype(str) if "pos" in df.columns else pd.Series("WR", index=df.index)
    cell = model.get("cell", pd.Series(dtype=float))
    pos_rate = model.get("pos", pd.Series(dtype=float))
    overall = float(model.get("overall", 0.75))
    if len(cell):
        keys = pd.MultiIndex.from_arrays([pos, pg, exp])
        mapped = cell.reindex(keys).to_numpy(dtype=float)
    else:
        mapped = np.full(len(df), np.nan)
    fb = pos.map(pos_rate).to_numpy(dtype=float) if len(pos_rate) else np.full(len(df), np.nan)
    out = np.where(np.isfinite(mapped), mapped, fb)
    out = np.where(np.isfinite(out), out, overall)
    return pd.Series(np.clip(out, 0.05, 0.98), index=df.index, dtype=float)


def assign_e_games(df: pd.DataFrame, model: dict) -> pd.Series:
    """E[games] from the same availability cells, × injury-week factor. Not in spec A."""
    pg = _prev_games_col(df).map(_bin_prev_games)
    exp = _exp_col(df).map(_bin_exp)
    inj = _injury_col(df).map(_bin_injury)
    pos = df["pos"].astype(str) if "pos" in df.columns else pd.Series("WR", index=df.index)
    cell_g = model.get("cell_games", pd.Series(dtype=float))
    pos_g = model.get("pos_games", pd.Series(dtype=float))
    overall_g = float(model.get("overall_games", 12.0))
    if len(cell_g):
        keys = pd.MultiIndex.from_arrays([pos, pg, exp])
        mapped = cell_g.reindex(keys).to_numpy(dtype=float)
    else:
        mapped = np.full(len(df), np.nan)
    fb = pos.map(pos_g).to_numpy(dtype=float) if len(pos_g) else np.full(len(df), np.nan)
    base = np.where(np.isfinite(mapped), mapped, fb)
    base = np.where(np.isfinite(base), base, overall_g)
    inj_f = model.get("inj_factor", pd.Series(dtype=float))
    if len(inj_f):
        ikeys = pd.MultiIndex.from_arrays([pos, inj])
        fac = inj_f.reindex(ikeys).to_numpy(dtype=float)
        fac = np.where(np.isfinite(fac), fac, 1.0)
    else:
        fac = 1.0
    n = 17.0
    return pd.Series(np.clip(base * fac, 2.0, n), index=df.index, dtype=float)


def e_games_leave_one_year(df: pd.DataFrame, hist: pd.DataFrame) -> pd.Series:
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
        model = fit_p_plays(train)
        out.loc[hold.index] = assign_e_games(hold, model)
    return out


def e_games_pooled(df: pd.DataFrame, hist: pd.DataFrame) -> pd.Series:
    model = fit_p_plays(hist)
    return assign_e_games(df, model)


def health_factor(df: pd.DataFrame, p_plays: pd.Series, model: dict) -> pd.Series:
    """≤1 discount vs ADP-rank typical availability. Never a breakout boost."""
    tagged = df.copy()
    tagged["adp_pos_rank"] = adp_pos_rank(tagged) if "adp_pos_rank" not in tagged.columns else tagged["adp_pos_rank"]
    rank_typ = model.get("rank_typical", pd.Series(dtype=float))
    pos_typ = model.get("pos_typical", pd.Series(dtype=float))
    overall = float(model.get("overall", 0.75))
    typical = np.full(len(df), np.nan)
    if len(rank_typ):
        keys = pd.MultiIndex.from_arrays(
            [tagged["pos"].astype(str), tagged["adp_pos_rank"].round(0)]
        )
        typical = rank_typ.reindex(keys).to_numpy(dtype=float)
    pos_fb = tagged["pos"].map(pos_typ).to_numpy(dtype=float) if len(pos_typ) else np.full(len(df), np.nan)
    typical = np.where(np.isfinite(typical), typical, pos_fb)
    typical = np.where(np.isfinite(typical), typical, overall)
    typical = np.clip(typical, 0.20, 0.98)
    raw = p_plays.to_numpy(dtype=float) / typical
    return pd.Series(np.clip(raw, 0.0, 1.0), index=df.index, dtype=float)


def p_plays_leave_one_year(df: pd.DataFrame, hist: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    out_p = pd.Series(np.nan, index=df.index, dtype=float)
    out_h = pd.Series(1.0, index=df.index, dtype=float)
    if df.empty or "season" not in df.columns:
        return out_p, out_h
    hist_s = pd.to_numeric(hist.get("season"), errors="coerce")
    for year in sorted(pd.to_numeric(df["season"], errors="coerce").dropna().unique()):
        train = hist[hist_s < year]
        hold = df[pd.to_numeric(df["season"], errors="coerce") == year]
        if hold.empty:
            continue
        if train.empty:
            train = hist
        model = fit_p_plays(train)
        p = assign_p_plays(hold, model)
        h = health_factor(hold, p, model)
        out_p.loc[hold.index] = p
        out_h.loc[hold.index] = h
    return out_p, out_h


def p_plays_pooled(df: pd.DataFrame, hist: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    model = fit_p_plays(hist)
    p = assign_p_plays(df, model)
    return p, health_factor(df, p, model)


from ppr_engine.live_status import apply_live_status

__all__ = [
    "fit_p_plays",
    "assign_p_plays",
    "assign_e_games",
    "health_factor",
    "p_plays_leave_one_year",
    "p_plays_pooled",
    "expected_games_factor",
    "apply_live_status",
]


def expected_games_factor(p_plays: float, season: int | None = None) -> float:
    """Map P(8+ games) to a playing-time fraction. Season length is 16/17."""
    n = nfl_games_in_season(season or 2024)
    # P(8+) ≈ 0.75 typical; scale so 0.75 → ~14/17 availability, not a hard clip.
    p = 0.75 if p_plays is None or not np.isfinite(p_plays) else float(p_plays)
    return float(np.clip((p * (n - 2) + 2) / n, 0.15, 1.0))
