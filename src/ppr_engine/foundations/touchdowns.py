"""Research-only TD opportunity / regression. Priors fit on seasons < Y.

Does not change production forecasts or e_points.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ppr_engine.foundations.pit import seasons_strictly_before
from ppr_engine.foundations.provenance import envelope, sha256_frame

SKILL = ("QB", "RB", "WR", "TE")


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def empirical_td_rates(player_week: pd.DataFrame, *, target_season: int) -> pd.DataFrame:
    """Position-level TD / opportunity rates using seasons strictly before target_season."""
    if player_week is None or player_week.empty:
        return pd.DataFrame()
    allowed = set(seasons_strictly_before(target_season, player_week["season"]))
    df = player_week[player_week["season"].isin(allowed)].copy()
    if df.empty:
        return df
    if "position" in df.columns:
        df["position"] = df["position"].astype(str).str.upper()
        df = df[df["position"].isin(SKILL)]
    rush_td = _num(df["rushing_tds"]) if "rushing_tds" in df.columns else pd.Series(0.0, index=df.index)
    rec_td = _num(df["receiving_tds"]) if "receiving_tds" in df.columns else pd.Series(0.0, index=df.index)
    pass_td = _num(df["passing_tds"]) if "passing_tds" in df.columns else pd.Series(0.0, index=df.index)
    carries = _num(df["carries"]) if "carries" in df.columns else pd.Series(np.nan, index=df.index)
    targets = _num(df["targets"]) if "targets" in df.columns else pd.Series(np.nan, index=df.index)
    attempts = _num(df["attempts"]) if "attempts" in df.columns else pd.Series(np.nan, index=df.index)
    i5 = _num(df["inside5_carries"]) if "inside5_carries" in df.columns else pd.Series(np.nan, index=df.index)
    df = df.assign(
        rushing_tds=rush_td,
        receiving_tds=rec_td,
        passing_tds=pass_td,
        carries=carries,
        targets=targets,
        attempts=attempts,
        inside5_carries=i5,
    )
    rows = []
    for pos, g in df.groupby("position"):
        carries_sum = float(g["carries"].sum())
        targets_sum = float(g["targets"].sum())
        attempts_sum = float(g["attempts"].sum())
        i5_sum = float(g["inside5_carries"].sum()) if g["inside5_carries"].notna().any() else np.nan
        rec = {
            "position": pos,
            "target_season": int(target_season),
            "train_seasons": ",".join(str(s) for s in sorted(allowed)),
            "n_player_weeks": int(len(g)),
            "rush_td_per_carry": (float(g["rushing_tds"].sum()) / carries_sum) if carries_sum > 0 else np.nan,
            "rec_td_per_target": (float(g["receiving_tds"].sum()) / targets_sum) if targets_sum > 0 else np.nan,
            "pass_td_per_attempt": (float(g["passing_tds"].sum()) / attempts_sum) if attempts_sum > 0 else np.nan,
            "rush_td_per_inside5": np.nan,
            "inside5_carries_sum": i5_sum if i5_sum == i5_sum else None,
            "rush_td_per_inside5_missingness_reason": "inside5_touchdowns_not_separated_in_player_weeks",
            "missingness_reason": "",
            "research_only": True,
        }
        if carries_sum <= 0:
            rec["rush_td_per_carry_missingness_reason"] = "zero_or_missing_denominator"
        rows.append(rec)
    return pd.DataFrame(rows)


def shrink_player_td(
    player_season: pd.DataFrame,
    priors: pd.DataFrame,
    *,
    prior_weight: float = 20.0,
) -> pd.DataFrame:
    """Empirical-Bayes shrink of player TD/opportunity toward the position prior.

    Does not write e_ppg/e_points. Output is labeled research_only.
    """
    if player_season is None or player_season.empty or priors is None or priors.empty:
        return pd.DataFrame()
    out = player_season.copy()
    out["position"] = out["position"].astype(str).str.upper()
    p = priors.set_index("position")
    w = float(prior_weight)
    tds = _num(out["receiving_tds"]) if "receiving_tds" in out.columns else pd.Series(0.0, index=out.index)
    tds = tds.fillna(0) + (_num(out["rushing_tds"]) if "rushing_tds" in out.columns else 0).fillna(0)
    opp = _num(out["targets"]).fillna(0) + _num(out["carries"]).fillna(0) if "targets" in out.columns else _num(out.get("carries"))
    prior_rate = out["position"].map(
        lambda pos: float(p.loc[pos, "rec_td_per_target"]) if pos in p.index else np.nan
    )
    # Use rec_td_per_target for WR/TE, rush for RB — mix by opportunity type when both exist.
    rb_prior = out["position"].map(
        lambda pos: float(p.loc[pos, "rush_td_per_carry"]) if pos in p.index else np.nan
    )
    rate_prior = np.where(out["position"].eq("RB"), rb_prior, prior_rate)
    shrunk = (tds + w * pd.Series(rate_prior, index=out.index)) / (opp + w)
    shrunk = shrunk.mask(opp.isna() | (opp + w) <= 0, np.nan)
    out["td_rate_shrunk"] = shrunk
    out["td_prior_weight"] = w
    out["research_only"] = True
    out["production_consumers"] = [[] for _ in range(len(out))]
    return out


def build_td_component(
    player_week: pd.DataFrame,
    *,
    target_season: int = 2026,
    player_season: pd.DataFrame | None = None,
) -> dict[str, Any]:
    priors = empirical_td_rates(player_week, target_season=target_season)
    shrunk = shrink_player_td(player_season if player_season is not None else pd.DataFrame(), priors)
    man = envelope(
        "touchdown_opportunity_research",
        sha256=sha256_frame(priors),
        pit_status="pit_valid" if not priors.empty else "source_missing",
        row_count=len(priors),
        extra={
            "target_season": int(target_season),
            "fit_rule": "seasons < target_season",
            "changes_forecasts": False,
        },
    )
    return {"priors": priors, "player_shrunk": shrunk, "manifest": man}
