"""Role archetypes and DraftScore additive bonuses."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ppr_engine.config import (
    ARCHETYPE_BONUS_BREAKOUT,
    ARCHETYPE_BONUS_CHECKLIST,
    ARCHETYPE_BONUS_DUAL_THREAT,
    ARCHETYPE_BONUS_YEAR2_WR,
    ARCHETYPE_PENALTY_COMMITTEE_RB,
    BREAKOUT_WR_ROUNDS,
    QB_TIER2_ATTEMPTS,
    QB_TIER2_XFP_PG,
    YEAR2_WR_TARGET_SHARE,
)


def _num(row: pd.Series, col: str) -> float:
    return pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]


def _flag(row: pd.Series, col: str) -> bool:
    v = row.get(col)
    try:
        if v is None or pd.isna(v):
            return False
    except (TypeError, ValueError):
        pass
    if isinstance(v, (float, np.floating)) and np.isnan(v):
        return False
    return bool(v)


def tag_archetype(row: pd.Series) -> str:
    pos = str(row.get("pos") or "")
    if pos == "QB":
        rush = _num(row, "prev_rush_yards")
        flag = _flag(row, "prev_rushing_qb_400")
        if flag or (pd.notna(rush) and rush >= 400):
            return "dual_threat"
        return "pocket"
    if pos == "WR":
        if _flag(row, "year_2_or_3"):
            return "year_2_or_3"
        ts = _num(row, "prev_target_share")
        cy = _num(row, "career_year")
        if pd.notna(ts) and ts < 0.18:
            return "committee"
        if pd.notna(cy) and cy >= 4:
            return "veteran_earner"
        return "other"
    if pos == "RB":
        bf = _num(row, "prev_backfield_touch_share")
        sn = _num(row, "prev_offense_snap_pct")
        if (pd.notna(bf) and bf >= 0.55) or (pd.notna(sn) and sn >= 0.65):
            return "bell_cow"
        return "committee"
    if pos == "TE":
        rp = _num(row, "prev_route_participation")
        if pd.notna(rp) and rp >= 0.70:
            return "route_hog"
        return "other"
    return "other"


def tag_archetypes(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=str)
    return df.apply(tag_archetype, axis=1)


def qb_tier(row: pd.Series) -> int:
    """1 = dual-threat, 2 = high-volume pocket, 3 = rest. Not a P(elite) reshuffle."""
    if str(row.get("pos") or "") != "QB":
        return 0
    arch = row.get("archetype") or tag_archetype(row)
    if arch == "dual_threat":
        return 1
    att = _num(row, "prev_sum_passing_attempts")
    xfp = _num(row, "prev_xfp_per_game")
    high_vol = (pd.notna(att) and att >= QB_TIER2_ATTEMPTS) or (
        pd.notna(xfp) and xfp >= QB_TIER2_XFP_PG
    )
    return 2 if high_vol else 3


def tag_qb_tiers(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=int)
    return df.apply(qb_tier, axis=1)


def yprr_median_by_pos(df: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    col = "prev_yprr" if "prev_yprr" in df.columns else "yprr"
    if col not in df.columns:
        return out
    for pos, g in df.groupby("pos"):
        x = pd.to_numeric(g[col], errors="coerce")
        if x.notna().any():
            out[str(pos)] = float(x.median())
    return out


def tprr_median_by_pos(df: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    col = "prev_tprr" if "prev_tprr" in df.columns else "tprr"
    if col not in df.columns:
        return out
    for pos, g in df.groupby("pos"):
        x = pd.to_numeric(g[col], errors="coerce")
        if x.notna().any():
            out[str(pos)] = float(x.median())
    return out


def year2_wr_eligible(row: pd.Series, yprr_medians: dict[str, float] | None = None) -> bool:
    if str(row.get("pos") or "") != "WR":
        return False
    if not (row.get("archetype") == "year_2_or_3" or _flag(row, "year_2_or_3")):
        return False
    ts = _num(row, "prev_target_share")
    if pd.isna(ts):
        ts = _num(row, "target_share_prior")
    yprr = _num(row, "prev_yprr")
    med = (yprr_medians or {}).get("WR")
    return (pd.notna(ts) and ts >= YEAR2_WR_TARGET_SHARE) or (
        pd.notna(yprr) and med is not None and yprr >= med
    )


def breakout_score_wr(
    row: pd.Series,
    *,
    yprr_medians: dict[str, float] | None = None,
    tprr_medians: dict[str, float] | None = None,
) -> float:
    """0–1 WR breakout score. Gate is year-2/3 AND (share ≥18% OR YPRR ≥ median)."""
    if not year2_wr_eligible(row, yprr_medians):
        return 0.0
    yprr = _num(row, "prev_yprr")
    ymed = (yprr_medians or {}).get("WR")
    if pd.notna(yprr) and ymed and ymed > 0:
        yprr_s = float(np.clip((yprr / ymed - 0.80) / 0.80, 0.0, 1.0))
    else:
        yprr_s = 0.0
    tprr = _num(row, "prev_tprr")
    tmed = (tprr_medians or {}).get("WR")
    if pd.notna(tprr) and tmed and tmed > 0:
        tprr_s = float(np.clip((tprr / tmed - 0.80) / 0.80, 0.0, 1.0))
    else:
        tprr_s = 0.0
    vac = _num(row, "vacated_target_share")
    vac_s = float(np.clip(vac / 0.25, 0.0, 1.0)) if pd.notna(vac) else 0.0
    thin = 1.0 if _flag(row, "thin_wr_room") else 0.0
    nxt = _num(row, "next_man_target")
    nxt_s = float(np.clip(nxt / 0.15, 0.0, 1.0)) if pd.notna(nxt) else 0.0
    return float(np.clip(0.30 * yprr_s + 0.20 * tprr_s + 0.25 * vac_s + 0.15 * thin + 0.10 * nxt_s, 0.0, 1.0))


def tag_breakout_scores(
    df: pd.DataFrame,
    *,
    yprr_medians: dict[str, float] | None = None,
    tprr_medians: dict[str, float] | None = None,
) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float)
    ym = yprr_medians if yprr_medians is not None else yprr_median_by_pos(df)
    tm = tprr_medians if tprr_medians is not None else tprr_median_by_pos(df)
    return df.apply(lambda r: breakout_score_wr(r, yprr_medians=ym, tprr_medians=tm), axis=1)


def archetype_bonus(
    row: pd.Series,
    *,
    round_num: int | None = None,
    yprr_medians: dict[str, float] | None = None,
    tprr_medians: dict[str, float] | None = None,
    checklist: bool | None = None,
) -> float:
    """Additive term inside DraftScore (then scaled by γ)."""
    bonus = 0.0
    arch = row.get("archetype") or tag_archetype(row)
    pos = str(row.get("pos") or "")
    if arch == "dual_threat":
        bonus += ARCHETYPE_BONUS_DUAL_THREAT
    if year2_wr_eligible(row, yprr_medians):
        bonus += ARCHETYPE_BONUS_YEAR2_WR
        lo, hi = BREAKOUT_WR_ROUNDS
        if round_num is not None and lo <= round_num <= hi:
            bs = _num(row, "breakout_score_wr")
            if pd.isna(bs):
                bs = breakout_score_wr(row, yprr_medians=yprr_medians, tprr_medians=tprr_medians)
            bonus += ARCHETYPE_BONUS_BREAKOUT * float(bs or 0.0)
    is_five = checklist if checklist is not None else bool(row.get("checklist_badge") or row.get("flag_5_of_5"))
    if is_five:
        bonus += ARCHETYPE_BONUS_CHECKLIST
    if pos == "RB" and arch == "committee" and round_num is not None and 4 <= round_num <= 6:
        bonus += ARCHETYPE_PENALTY_COMMITTEE_RB
    return float(bonus)
