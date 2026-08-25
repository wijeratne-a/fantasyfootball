"""Per-round DraftScore: market chalk + model mispricing + structure."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ppr_engine.archetypes import (
    archetype_bonus,
    tag_archetypes,
    tag_breakout_scores,
    tag_qb_tiers,
    tprr_median_by_pos,
    yprr_median_by_pos,
)
from ppr_engine.availability import e_games_pooled, p_plays_pooled
from ppr_engine.config import (
    DRAFT_BANDS,
    DRAFT_SCORE_BASE_BAND,
    EARLY_QB_WAIT_MULT,
    EARLY_TE_WAIT_MULT,
    ELITE_QB_P_MODEL,
    ELITE_TE_P_MODEL,
    QB_BACKUP_FROM_ROUND,
    QB_FILLED_MULT,
    RB_STACK_FROM_COUNT,
    RB_STACK_PENALTY,
    ROSTER,
    SUPERFLEX,
    TE_FILLED_MULT,
    WR_FLEX_BOOST,
    WR_FLEX_TARGET,
    ZERO_STARTER_BOOST,
    ZERO_WR_BOOST,
)
from ppr_engine.league import hunger_from_round, normalize_league, pos_weight as league_pos_weight
from ppr_engine.market import attach_adp_bin, eligible_history, p_market_pooled


def band_for_round(round_num: int) -> str:
    if round_num <= 3:
        return "r1_3"
    if round_num <= 6:
        return "r4_6"
    return "r7_plus"


def band_params(band: str) -> dict:
    return DRAFT_BANDS[band]


def empty_roster() -> dict[str, int]:
    return {"QB": 0, "RB": 0, "WR": 0, "TE": 0, "FLEX": 0, "BENCH": 0}


def add_to_roster(roster: dict[str, int], pos: str) -> dict[str, int]:
    r = dict(roster)
    pos = str(pos)
    if pos == "QB" and r["QB"] < ROSTER["QB"]:
        r["QB"] += 1
    elif pos == "RB" and r["RB"] < ROSTER["RB"]:
        r["RB"] += 1
    elif pos == "WR" and r["WR"] < ROSTER["WR"]:
        r["WR"] += 1
    elif pos == "TE" and r["TE"] < ROSTER["TE"]:
        r["TE"] += 1
    elif pos in ("RB", "WR", "TE") and r["FLEX"] < ROSTER["FLEX"]:
        r["FLEX"] += 1
        r[pos] = r.get(pos, 0) + 1
    else:
        r["BENCH"] = r.get("BENCH", 0) + 1
        r[pos] = r.get(pos, 0) + 1
    return r


def starters_flex_filled(roster: dict[str, int] | None) -> bool:
    """2 RB, 2 WR, 1 TE, 2 FLEX — the set that must fill before a 2nd QB/TE."""
    if not roster:
        return False
    return (
        roster.get("RB", 0) >= ROSTER["RB"]
        and roster.get("WR", 0) >= ROSTER["WR"]
        and roster.get("TE", 0) >= ROSTER["TE"]
        and roster.get("FLEX", 0) >= ROSTER["FLEX"]
    )


def roster_mult(
    pos: str,
    round_num: int,
    roster: dict[str, int] | None,
    *,
    n_teams: int | None = None,
    p_model: float | None = None,
    archetype: str | None = None,
    mispricing: float | None = None,
    qb_tier: int | None = None,
    rules: dict | None = None,
) -> float:
    if not roster:
        return 1.0
    n = normalize_league(n_teams)
    m = 1.0
    filled = starters_flex_filled(roster)
    pm = 0.0 if p_model is None or not np.isfinite(p_model) else float(p_model)
    mis = 0.0 if mispricing is None or not np.isfinite(mispricing) else float(mispricing)
    arch = archetype or ""

    if pos == "QB" and roster.get("QB", 0) >= ROSTER["QB"]:
        if not SUPERFLEX:
            if not filled:
                return 0.0
            if round_num < QB_BACKUP_FROM_ROUND:
                m *= QB_FILLED_MULT
    if pos == "TE" and roster.get("TE", 0) >= ROSTER["TE"]:
        if not filled:
            return 0.0
        m *= TE_FILLED_MULT

    hunger_r = hunger_from_round(n)
    if pos == "RB" and roster.get("RB", 0) == 0 and round_num >= hunger_r:
        m *= ZERO_STARTER_BOOST
    if pos == "WR" and roster.get("WR", 0) == 0 and round_num >= hunger_r:
        m *= ZERO_WR_BOOST

    wr_n = roster.get("WR", 0)
    rb_n = roster.get("RB", 0)
    rules = rules or {}
    rb_pen = float(rules["rb_stack_penalty"]) if "rb_stack_penalty" in rules else RB_STACK_PENALTY
    wr_boost = float(rules["wr_flex_boost"]) if "wr_flex_boost" in rules else WR_FLEX_BOOST
    if pos == "RB" and rb_n >= RB_STACK_FROM_COUNT and wr_n < WR_FLEX_TARGET and round_num <= 8:
        m *= rb_pen
    if pos == "WR" and wr_n < WR_FLEX_TARGET and rb_n >= ROSTER["RB"] and round_num <= 8:
        m *= wr_boost

    # 1QB: wait unless generational dual-threat AND value. Dual-threat must not
    # unlock a second QB (handled by the 0.0 gate above). Tier-2 pocket QBs
    # may be taken from round 5 if they are not overpriced.
    if pos == "QB" and roster.get("QB", 0) < ROSTER["QB"] and round_num <= 6:
        elite_dt = arch == "dual_threat" and pm >= ELITE_QB_P_MODEL and mis >= 0.0
        tier2_ok = int(qb_tier or 0) == 2 and round_num >= 5 and mis >= 0.0
        if not elite_dt and not tier2_ok:
            m *= EARLY_QB_WAIT_MULT
    # Elite TE (McBride/Kelce tier) is a real edge; mid TE is not.
    if pos == "TE" and roster.get("TE", 0) < ROSTER["TE"] and round_num <= 3:
        if pm < ELITE_TE_P_MODEL:
            m *= EARLY_TE_WAIT_MULT
    return m


def draft_score(
    p_model: float,
    p_market: float,
    bonus: float,
    pos: str,
    round_num: int,
    roster: dict[str, int] | None = None,
    *,
    pos_weight: float | None = None,
    band: str | None = None,
    n_teams: int | None = None,
    health_factor: float = 1.0,
    archetype: str | None = None,
    p_model_raw: float | None = None,
    e_ppg_z: float = 0.0,
    qb_tier: int | None = None,
) -> float:
    params = band_params(band or band_for_round(round_num))
    alpha, beta, gamma = params["alpha"], params["beta"], params["gamma"]
    eps = float(params.get("delta", 0.0))
    n = normalize_league(n_teams)
    bname = band or band_for_round(round_num)
    pw = pos_weight if pos_weight is not None else league_pos_weight(pos, bname, n)
    pm_raw = 0.0 if p_model is None or not np.isfinite(p_model) else float(p_model)
    pk = 0.0 if p_market is None or not np.isfinite(p_market) else float(p_market)
    hf = 1.0 if health_factor is None or not np.isfinite(health_factor) else float(np.clip(health_factor, 0.0, 1.0))
    # Availability penalizes injury-prone profiles vs ADP; never a breakout boost.
    pm = pm_raw * hf
    mis = pm - pk
    ez = 0.0 if e_ppg_z is None or not np.isfinite(e_ppg_z) else float(e_ppg_z)
    raw = alpha * pk + beta * mis + gamma * float(bonus) + eps * ez
    mis_raw = pm_raw - pk
    return float(
        pw
        * raw
        * roster_mult(
            pos,
            round_num,
            roster,
            n_teams=n,
            p_model=p_model_raw if p_model_raw is not None else pm_raw,
            archetype=archetype,
            mispricing=mis_raw,
            qb_tier=qb_tier,
        )
    )


def attach_draft_profile(
    df: pd.DataFrame,
    hist: pd.DataFrame,
    *,
    n_teams: int | None = None,
    hist_all: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add p_market, p_plays, mispricing, archetype, checklist badge, band scores."""
    out = df.copy()
    n = normalize_league(n_teams)
    if "p_model" not in out.columns and "p_elite" in out.columns:
        out["p_model"] = pd.to_numeric(out["p_elite"], errors="coerce")
    out["p_model"] = pd.to_numeric(out["p_model"], errors="coerce")
    hist_el = eligible_history(hist) if "elite" in hist.columns else hist
    out = attach_adp_bin(out)
    out["p_market"] = p_market_pooled(out, hist_el)
    out["p_market"] = pd.to_numeric(out["p_market"], errors="coerce")
    play_hist = hist_all if hist_all is not None else hist
    p_plays, hf = p_plays_pooled(out, play_hist if not play_hist.empty else out)
    out["p_plays"] = p_plays
    out["health_factor"] = hf
    if "e_games" not in out.columns or out["e_games"].isna().all():
        out["e_games"] = e_games_pooled(out, play_hist if not play_hist.empty else out)
    missing_model = out["p_model"].isna()
    out.loc[missing_model, "p_model"] = out.loc[missing_model, "p_market"]
    out["mispricing"] = out["p_model"] - out["p_market"]
    if "e_ppg" in out.columns:
        from ppr_engine.points import attach_e_ppg_z

        out["e_ppg_z"] = attach_e_ppg_z(out)
        e_ppg = pd.to_numeric(out["e_ppg"], errors="coerce")
        eg = pd.to_numeric(out["e_games"], errors="coerce")
        out["e_points"] = e_ppg.fillna(0) * eg.fillna(0)
    else:
        out["e_ppg_z"] = 0.0
    ppg_src = None
    for c in ("ppg_prior", "prev_ppg", "ppg"):
        if c in out.columns:
            ppg_src = pd.to_numeric(out[c], errors="coerce")
            break
    if ppg_src is None:
        ppg_src = pd.Series(0.0, index=out.index)
    # VORP / lineup use last-year PPG × health. e_ppg is the DraftScore δ layer only
    # until the ridge is accurate enough to replace the prior.
    out["exp_ppg"] = ppg_src.fillna(0) * out["health_factor"].fillna(1.0)
    if "archetype" not in out.columns:
        out["archetype"] = tag_archetypes(out)
    if "qb_tier" not in out.columns:
        out["qb_tier"] = tag_qb_tiers(out)
    if "checklist_badge" not in out.columns:
        if "flag_5_of_5" in out.columns:
            out["checklist_badge"] = out["flag_5_of_5"].fillna(False).astype(bool)
        elif "blueprint_hits" in out.columns and "blueprint_n" in out.columns:
            nn = pd.to_numeric(out["blueprint_n"], errors="coerce")
            hits = pd.to_numeric(out["blueprint_hits"], errors="coerce")
            out["checklist_badge"] = (nn > 0) & (hits >= nn)
        else:
            out["checklist_badge"] = False
    medians = yprr_median_by_pos(hist_el if not hist_el.empty else out)
    tprr_med = tprr_median_by_pos(hist_el if not hist_el.empty else out)
    if "breakout_score_wr" not in out.columns:
        out["breakout_score_wr"] = tag_breakout_scores(out, yprr_medians=medians, tprr_medians=tprr_med)

    bonuses_base = []
    bonuses_mid = []
    for _, row in out.iterrows():
        bonuses_base.append(
            archetype_bonus(row, round_num=None, yprr_medians=medians, tprr_medians=tprr_med, checklist=bool(row["checklist_badge"]))
        )
        bonuses_mid.append(
            archetype_bonus(row, round_num=5, yprr_medians=medians, tprr_medians=tprr_med, checklist=bool(row["checklist_badge"]))
        )
    out["archetype_bonus"] = bonuses_base
    out["archetype_bonus_r4_6"] = bonuses_mid

    def _scores(bonus_col, round_num, band, pos_w):
        return [
            draft_score(
                pm,
                pk,
                b,
                pos,
                round_num,
                pos_weight=pos_w,
                band=band,
                n_teams=n,
                health_factor=hf,
                archetype=arch,
                e_ppg_z=ez,
                qb_tier=int(qt) if pd.notna(qt) else None,
            )
            for pm, pk, b, pos, hf, arch, ez, qt in zip(
                out["p_model"],
                out["p_market"],
                out[bonus_col],
                out["pos"],
                out["health_factor"],
                out["archetype"],
                out["e_ppg_z"],
                out["qb_tier"],
            )
        ]

    out["draft_score_base"] = _scores("archetype_bonus", 5, DRAFT_SCORE_BASE_BAND, 1.0)
    out["draft_score_r1_3"] = _scores("archetype_bonus", 2, "r1_3", None)
    out["draft_score_r4_6"] = _scores("archetype_bonus_r4_6", 5, "r4_6", None)
    late_bonus = [
        archetype_bonus(row, round_num=10, yprr_medians=medians, tprr_medians=tprr_med, checklist=bool(row["checklist_badge"]))
        for _, row in out.iterrows()
    ]
    out["archetype_bonus_late"] = late_bonus
    out["draft_score_r7_plus"] = [
        draft_score(
            pm,
            pk,
            b,
            pos,
            10,
            pos_weight=None,
            band="r7_plus",
            n_teams=n,
            health_factor=hf,
            archetype=arch,
            e_ppg_z=ez,
            qb_tier=int(qt) if pd.notna(qt) else None,
        )
        for pm, pk, b, pos, hf, arch, ez, qt in zip(
            out["p_model"],
            out["p_market"],
            late_bonus,
            out["pos"],
            out["health_factor"],
            out["archetype"],
            out["e_ppg_z"],
            out["qb_tier"],
        )
    ]
    _ = band_params(DRAFT_SCORE_BASE_BAND)
    return out


def rescore_with_health(df: pd.DataFrame, *, n_teams: int | None = None, health_col: str = "score_health_factor") -> pd.DataFrame:
    """Recompute band DraftScores with an alternate health column. p_model unchanged."""
    out = df.copy()
    n = normalize_league(n_teams)
    hf = pd.to_numeric(out.get(health_col), errors="coerce")
    if hf is None or hf.isna().all():
        hf = pd.to_numeric(out.get("health_factor"), errors="coerce").fillna(1.0)
    else:
        hf = hf.fillna(pd.to_numeric(out.get("health_factor"), errors="coerce")).fillna(1.0)
    if "archetype_bonus" not in out.columns:
        return out

    def _scores(bonus_col, round_num, band, pos_w):
        return [
            draft_score(
                pm,
                pk,
                b,
                pos,
                round_num,
                pos_weight=pos_w,
                band=band,
                n_teams=n,
                health_factor=h,
                archetype=arch,
                e_ppg_z=ez,
                qb_tier=int(qt) if pd.notna(qt) else None,
            )
            for pm, pk, b, pos, h, arch, ez, qt in zip(
                out["p_model"],
                out["p_market"],
                out[bonus_col],
                out["pos"],
                hf,
                out["archetype"],
                out.get("e_ppg_z", 0.0),
                out.get("qb_tier", 0),
            )
        ]

    if "archetype_bonus" in out.columns:
        out["draft_score_base"] = _scores("archetype_bonus", 5, DRAFT_SCORE_BASE_BAND, 1.0)
        out["draft_score_r1_3"] = _scores("archetype_bonus", 2, "r1_3", None)
    if "archetype_bonus_r4_6" in out.columns:
        out["draft_score_r4_6"] = _scores("archetype_bonus_r4_6", 5, "r4_6", None)
    if "archetype_bonus_late" in out.columns:
        out["draft_score_r7_plus"] = _scores("archetype_bonus_late", 10, "r7_plus", None)
    return out
