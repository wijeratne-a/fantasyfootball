"""Snake draft: ADP-greedy opponents, DraftScore + VORP picker for one slot."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ppr_engine.archetypes import archetype_bonus, yprr_median_by_pos
from ppr_engine.championship import evaluate_slot
from ppr_engine.config import (
    DRAFT_ROUNDS,
    DRAFT_WINDOW_BEFORE,
    ELITE_QB_P_MODEL,
    ELITE_TE_BLEND_MARKET,
    ELITE_TE_BLEND_MODEL,
    ELITE_TE_BLEND_PPG,
    ELITE_TE_P_MODEL,
    ELITE_TE_TIER_K,
    TE_FORCE_LAST_ROUND,
    TE_PREFER_MULT,
    LEAGUE_TEAMS,
    MIN_GAMES,
    REACH_EARLY_ADP_SLACK,
    REACH_EARLY_LAST_ROUND,
    REACH_LATE_ADP_SLACK,
    REACH_MID_ADP_SLACK,
    REACH_MID_LAST_ROUND,
    REACH_MIN_P_MODEL,
    REACH_MISPRICING,
    SKILL_POSITIONS,
    SUPERFLEX,
    USE_DYNAMIC_VORP,
    WR2_BEFORE_RB3_ROUNDS,
    profile_for_slot,
)
from ppr_engine.draft_score import (
    add_to_roster,
    band_for_round,
    band_params,
    draft_score,
    empty_roster,
    roster_mult,
    starters_flex_filled,
)
from ppr_engine.league import normalize_league, pos_weight as league_pos_weight
from ppr_engine.lineup_ev import pick_objective, realized_starter_ev, replacement_ppg
from ppr_engine.names import norm_name
from ppr_engine.opponents import pick_opponent, style_for_slot


def snake_slots(n_teams: int = LEAGUE_TEAMS, n_rounds: int = DRAFT_ROUNDS) -> list[tuple[int, int, int]]:
    """(round, overall_pick 1-indexed, slot 1-indexed) for every pick."""
    out = []
    pick = 1
    for rnd in range(1, n_rounds + 1):
        order = range(1, n_teams + 1) if rnd % 2 == 1 else range(n_teams, 0, -1)
        for slot in order:
            out.append((rnd, pick, slot))
            pick += 1
    return out


def reach_slack(round_num: int, profile: dict | None = None, rules: dict | None = None) -> int:
    late = (profile or {}).get("REACH_LATE_ADP_SLACK", REACH_LATE_ADP_SLACK)
    if rules and rules.get("late_slack_override") is not None:
        late = int(rules["late_slack_override"])
    if round_num <= REACH_EARLY_LAST_ROUND:
        if rules and rules.get("early_slack_override") is not None:
            return int(rules["early_slack_override"])
        return REACH_EARLY_ADP_SLACK
    if round_num <= REACH_MID_LAST_ROUND:
        if rules and rules.get("mid_slack_override") is not None:
            return int(rules["mid_slack_override"])
        return REACH_MID_ADP_SLACK
    return int(late)


def _open_target(roster: dict[str, int], round_num: int | None, rules: dict | None) -> str | None:
    """First two RB/WR picks in rounds 1–6 follow r1_6_open like 'rb_wr'."""
    if not rules or round_num is None or int(round_num) > 6 or rules.get("skip_open"):
        return None
    seq = rules.get("r1_6_open")
    if not seq:
        return None
    parts = str(seq).lower().replace("-", "_").split("_")
    if len(parts) != 2 or parts[0] not in ("rb", "wr") or parts[1] not in ("rb", "wr"):
        return None
    n = int(roster.get("RB", 0)) + int(roster.get("WR", 0))
    if n <= 0:
        return parts[0].upper()
    if n == 1:
        return parts[1].upper()
    return None


def tag_elite_te_tier(
    players: list[dict],
    *,
    k: int = ELITE_TE_TIER_K,
    p_min: float = ELITE_TE_P_MODEL,
    route_hog_only: bool = False,
) -> list[dict]:
    """Mark pre-draft elite TEs: top-K by blended P_market / P_model / weekly value.

    Does not use realized this-year PPG. Sets elite_te_tier on every player.
    """
    tes = [p for p in players if str(p.get("pos") or "") == "TE"]
    if route_hog_only:
        tes = [p for p in tes if p.get("archetype") == "route_hog"]
    for p in players:
        p["elite_te_tier"] = False
    if not tes:
        return players
    ppg: list[float] = []
    for p in tes:
        v = p.get("exp_ppg")
        if v is None:
            v = p.get("e_ppg")
        try:
            ppg.append(float(v) if v is not None else 0.0)
        except (TypeError, ValueError):
            ppg.append(0.0)
    mx = max(ppg) if ppg else 1.0
    mx = mx if mx > 1e-6 else 1.0
    scored: list[tuple[float, dict]] = []
    for p, ev in zip(tes, ppg):
        pm = float(p.get("p_market") or 0.0)
        mo = float(p.get("p_model") or 0.0)
        blend = (
            ELITE_TE_BLEND_MARKET * pm
            + ELITE_TE_BLEND_MODEL * mo
            + ELITE_TE_BLEND_PPG * (ev / mx)
        )
        p["_te_blend"] = blend
        if mo >= p_min:
            scored.append((blend, p))
    scored.sort(key=lambda t: t[0], reverse=True)
    for _, p in scored[: max(0, int(k))]:
        p["elite_te_tier"] = True
    return players


def _elite_te_eligible(
    p: dict,
    *,
    overall_pick: int,
    round_num: int | None,
    roster: dict[str, int],
    rules: dict | None,
) -> bool:
    """True if an elite TE may get the slot overlay (force lock or prefer boost).

    `te_early=force` may still lock the candidate set (legacy grid).
    Shipped SLOT_R16 uses `prefer`: eligible at/after ADP, never a reach.
    """
    rules = rules or {}
    mode = str(rules.get("te_early") or "allow")
    if mode not in ("force", "prefer"):
        return False
    if str(p.get("pos") or "") != "TE":
        return False
    last = int(rules.get("te_force_last_round", TE_FORCE_LAST_ROUND))
    if round_num is None or not (1 <= int(round_num) <= last):
        return False
    if roster.get("TE", 0) >= 1:
        return False
    if rules.get("te_require_rb_wr") and (roster.get("RB", 0) < 1 or roster.get("WR", 0) < 1):
        return False
    if roster.get("RB", 0) + roster.get("WR", 0) < 1:
        return False
    use_tier = bool(rules.get("te_use_precomputed_tier", False))
    if use_tier:
        if not p.get("elite_te_tier"):
            return False
    else:
        if float(p.get("p_model") or 0.0) < ELITE_TE_P_MODEL:
            return False
    adp = p.get("adp")
    if adp is None:
        return False
    try:
        adp_f = float(adp)
    except (TypeError, ValueError):
        return False
    allow_reach = bool(rules.get("te_allow_reach", True))
    fall_min = int(rules.get("te_fall_min", 0) or 0)
    if not allow_reach:
        if adp_f > float(overall_pick):
            return False
        if float(overall_pick) < adp_f + fall_min:
            return False
    elif fall_min > 0 and float(overall_pick) < adp_f + fall_min:
        return False
    return True


def _force_elite_te(
    p: dict,
    *,
    overall_pick: int,
    round_num: int | None,
    roster: dict[str, int],
    rules: dict | None,
) -> bool:
    """Legacy name: eligibility under te_early force *or* prefer."""
    return _elite_te_eligible(
        p, overall_pick=overall_pick, round_num=round_num, roster=roster, rules=rules
    )


def _row_to_player(row: pd.Series) -> dict[str, Any]:
    def _f(*keys, default=None):
        for k in keys:
            if k in row.index:
                v = pd.to_numeric(pd.Series([row.get(k)]), errors="coerce").iloc[0]
                if pd.notna(v):
                    return float(v)
        return default

    adp = _f("adp")
    p_model = _f("p_model") or 0.0
    p_market = _f("p_market") or 0.0
    mis = _f("mispricing")
    if mis is None:
        mis = p_model - p_market
    ppg = _f("ppg", "ppg_prior") or 0.0
    games = _f("games", "games_prior") or 0.0
    p_plays = _f("p_plays")
    if p_plays is None:
        p_plays = 0.75
    hf = _f("health_factor")
    if hf is None:
        hf = 1.0
    bye = _f("bye")
    exp_ppg = _f("exp_ppg")
    e_ppg = _f("e_ppg")
    if exp_ppg is None:
        exp_ppg = e_ppg if e_ppg is not None else (ppg * hf if ppg else 0.0)
    qb_t = _f("qb_tier")
    return {
        "player_id": row.get("player_id"),
        "name": row.get("name") or row.get("player_name"),
        "pos": str(row.get("pos") or ""),
        "adp": adp,
        "p_model": p_model,
        "p_market": p_market,
        "mispricing": mis,
        "archetype": row.get("archetype") or "other",
        "checklist_badge": bool(row.get("checklist_badge") or row.get("flag_5_of_5")),
        "year_2_or_3": bool(row.get("year_2_or_3")),
        "short_sample": bool(row.get("short_sample")) if "short_sample" in row.index else False,
        "matched_history": (
            bool(row.get("matched_history"))
            if "matched_history" in row.index
            else bool(pd.notna(row.get("player_id")))
        ),
        "prev_target_share": row.get("prev_target_share", row.get("target_share_prior")),
        "prev_yprr": row.get("prev_yprr"),
        "prev_tprr": row.get("prev_tprr"),
        "vacated_target_share": row.get("vacated_target_share"),
        "thin_wr_room": bool(row.get("thin_wr_room")) if "thin_wr_room" in row.index else False,
        "next_man_target": row.get("next_man_target"),
        "breakout_score_wr": _f("breakout_score_wr") or 0.0,
        "qb_tier": int(qb_t) if qb_t is not None else 0,
        "elite": bool(row.get("elite")) if "elite" in row.index and pd.notna(row.get("elite")) else False,
        "league_winner": bool(row.get("league_winner")) if "league_winner" in row.index else False,
        "ppg": ppg,
        "games": games,
        "p_plays": p_plays,
        "health_factor": hf,
        "live_availability_mult": _f("live_availability_mult"),
        "live_role_mult": _f("live_role_mult"),
        "live_status": row.get("live_status") if "live_status" in row.index else "",
        "live_source": row.get("live_source") if "live_source" in row.index else "",
        "live_published_at": row.get("live_published_at") if "live_published_at" in row.index else "",
        "live_confidence": _f("live_confidence"),
        "live_review_required": bool(row.get("live_review_required")) if "live_review_required" in row.index else False,
        "manual_review_required": bool(row.get("manual_review_required")) if "manual_review_required" in row.index else False,
        "live_effect": row.get("live_effect") if "live_effect" in row.index else "",
        "live_class": row.get("live_class") if "live_class" in row.index else row.get("live_availability_class", ""),
        "live_review_status": row.get("live_review_status") if "live_review_status" in row.index else "",
        "information_confidence": row.get("information_confidence") if "information_confidence" in row.index else "",
        "live_risk_delta": _f("live_risk_delta"),
        "off_field_risk": row.get("off_field_risk") if "off_field_risk" in row.index else "",
        "score_health_factor": _f("score_health_factor") if _f("score_health_factor") is not None else hf,
        "bye": bye,
        "exp_ppg": exp_ppg,
        "e_ppg": e_ppg if e_ppg is not None else exp_ppg,
        "e_ppg_z": _f("e_ppg_z") or 0.0,
        "e_games": _f("e_games"),
        "team": row.get("team") or row.get("adp_team"),
    }


def _allowed(
    p: dict,
    roster: dict[str, int],
    round_num: int | None = None,
    rules: dict | None = None,
    overall_pick: int | None = None,
) -> bool:
    pos = p.get("pos") or ""
    if pos not in SKILL_POSITIONS:
        return False
    filled = starters_flex_filled(roster)
    rules = rules or {}
    if pos == "QB" and roster.get("QB", 0) >= 1 and not filled and not SUPERFLEX:
        return False
    if pos == "TE" and roster.get("TE", 0) >= 1 and not filled:
        return False
    te_mode = str(rules.get("te_early") or "allow")
    if pos == "TE" and round_num is not None and te_mode == "block" and int(round_num) <= 3:
        return False
    if (
        rules.get("wr3_before_qb")
        and pos == "QB"
        and round_num is not None
        and int(round_num) <= 6
        and roster.get("WR", 0) < 3
    ):
        elite_dt = (p.get("archetype") == "dual_threat") and float(p.get("p_model") or 0) >= ELITE_QB_P_MODEL
        if not elite_dt:
            return False
    target = _open_target(roster, round_num, rules)
    if target and pos != target:
        if overall_pick is not None and _force_elite_te(
            p, overall_pick=overall_pick, round_num=round_num, roster=roster, rules=rules
        ):
            return True
        if pos == "TE" and te_mode in ("force", "prefer"):
            use_tier = bool(rules.get("te_use_precomputed_tier", False))
            if use_tier and p.get("elite_te_tier"):
                return True
            if not use_tier and float(p.get("p_model") or 0) >= ELITE_TE_P_MODEL:
                return True
        return False
    wr2 = rules.get("wr2_before_rb3", WR2_BEFORE_RB3_ROUNDS)
    if wr2 and round_num is not None:
        lo, hi = int(wr2[0]), int(wr2[1])
        if lo <= round_num <= hi and pos == "RB" and roster.get("WR", 0) < 2 and roster.get("RB", 0) >= 2:
            return False
    return True


def _candidates(
    remaining: list[dict],
    overall_pick: int,
    round_num: int,
    profile: dict | None = None,
    repl: dict[str, float] | None = None,
    rules: dict | None = None,
) -> tuple[list[dict], str]:
    slack = reach_slack(round_num, profile, rules)
    mis_bar = float((profile or {}).get("REACH_MISPRICING", REACH_MISPRICING))
    lo = overall_pick - DRAFT_WINDOW_BEFORE
    hi = overall_pick + slack
    window = [p for p in remaining if p["adp"] is not None and lo <= p["adp"] <= hi]
    # Early: no deep mispricing reaches. Mid/late: cap ADP slack and require
    # mispricing + P_model so Wan'Dale-at-48 style snipes are impossible.
    # Late extra names (beyond the free window, up to the global late cap)
    # also need e_ppg at or above replacement when e_ppg is present.
    reaches: list[dict] = []
    allow_reaches = True if not rules else rules.get("allow_reaches", True)
    if allow_reaches and round_num > REACH_EARLY_LAST_ROUND:
        if round_num <= REACH_MID_LAST_ROUND:
            reach_hi = overall_pick + REACH_MID_ADP_SLACK
        else:
            # Free window is profile slack; extra names up to the global late cap
            # need mispricing + P_model + replacement-level e_ppg.
            reach_hi = overall_pick + max(slack, REACH_LATE_ADP_SLACK)
        for p in remaining:
            if p["adp"] is None or p["adp"] <= hi:
                continue
            if p["adp"] > reach_hi:
                continue
            if p.get("mispricing", 0) < mis_bar:
                continue
            if p.get("p_model", 0) < REACH_MIN_P_MODEL:
                continue
            if round_num >= 8 and repl:
                e = p.get("e_ppg")
                if e is not None:
                    try:
                        ev = float(e)
                    except (TypeError, ValueError):
                        ev = None
                    if ev is not None and np.isfinite(ev):
                        floor = float(repl.get(p.get("pos") or "", 0.0))
                        if ev < floor:
                            continue
            reaches.append(p)
    seen = {id(p) for p in window}
    cands = window + [p for p in reaches if id(p) not in seen]
    if not cands:
        cands = [p for p in remaining if p["adp"] is not None]
        return cands, "fallback_all_remaining"
    note = f"window ADP {lo:.0f}-{hi:.0f}"
    if reaches:
        note += f"; {len(reaches)} reach(es) mispricing≥{mis_bar} P≥{REACH_MIN_P_MODEL}"
    return cands, note


def _pick_adp(remaining: list[dict]) -> dict | None:
    pool = [p for p in remaining if p["adp"] is not None]
    if not pool:
        return None
    return min(pool, key=lambda p: p["adp"])


def _pick_media(
    remaining: list[dict],
    overall_pick: int,
    round_num: int,
    roster: dict[str, int],
    rules: dict | None,
) -> tuple[dict | None, str]:
    """Research-only: prefer explicit media targets still in-window; else ADP.

    Never wired to SLOT_FOLLOW / production pick.
    """
    keys = set()
    for k in (rules or {}).get("media_targets") or []:
        keys.add(norm_name(k))
    pool = [p for p in remaining if _allowed(p, roster, round_num, rules, overall_pick)]
    if not pool:
        pool = list(remaining)
    in_round = []
    for p in pool:
        if p.get("adp") is None:
            continue
        if norm_name(p.get("name")) in keys:
            in_round.append(p)
    if in_round:
        slack = reach_slack(round_num, None, rules)
        windowed = [p for p in in_round if float(p["adp"]) <= float(overall_pick) + float(slack)]
        chosen = min(windowed or in_round, key=lambda p: float(p["adp"]))
        return chosen, "media_target"
    return _pick_adp(pool), "media_fallback_adp"


def _score_with_params(
    p: dict,
    bonus: float,
    round_num: int,
    roster: dict,
    params: dict,
    n_teams: int,
    rules: dict | None = None,
) -> float:
    alpha = float(params["alpha"])
    beta = float(params["beta"])
    gamma = float(params["gamma"])
    eps = float(params.get("delta", 0.0))
    pw = league_pos_weight(p["pos"], band_for_round(round_num), n_teams)
    hf = float(p.get("score_health_factor") or p.get("health_factor") or 1.0)
    pm = p["p_model"] * min(1.0, hf)
    mis = pm - p["p_market"]
    ez = float(p.get("e_ppg_z") or 0.0)
    raw = alpha * p["p_market"] + beta * mis + gamma * bonus + eps * ez
    return float(
        pw
        * raw
        * roster_mult(
            p["pos"],
            round_num,
            roster,
            n_teams=n_teams,
            p_model=p["p_model"],
            archetype=p.get("archetype"),
            mispricing=p.get("mispricing"),
            qb_tier=p.get("qb_tier"),
            rules=rules,
        )
    )


def _pick_engine(
    remaining: list[dict],
    overall_pick: int,
    round_num: int,
    roster: dict[str, int],
    yprr_medians: dict[str, float],
    weights: dict | None = None,
    *,
    n_teams: int = LEAGUE_TEAMS,
    drafted: list[dict] | None = None,
    repl: dict[str, float] | None = None,
    profile: dict | None = None,
    rules: dict | None = None,
    slot: int | None = None,
    use_dynamic_vorp: bool | None = None,
) -> tuple[dict | None, float, str]:
    pool = [p for p in remaining if _allowed(p, roster, round_num, rules, overall_pick)]
    use_rules = rules
    if not pool and rules and rules.get("r1_6_open"):
        relaxed = dict(rules)
        relaxed["skip_open"] = True
        pool = [p for p in remaining if _allowed(p, roster, round_num, relaxed, overall_pick)]
        use_rules = relaxed
    if not pool:
        pool = list(remaining)
        use_rules = rules
    cands, note = _candidates(pool, overall_pick, round_num, profile=profile, repl=repl, rules=use_rules)
    cands = [p for p in cands if _allowed(p, roster, round_num, use_rules, overall_pick)] or cands
    te_mode = str((use_rules or {}).get("te_early") or "allow")
    prefer_ids: set[int] = set()
    if te_mode == "force" and roster.get("TE", 0) == 0:
        elites = [
            p
            for p in cands
            if _elite_te_eligible(
                p,
                overall_pick=overall_pick,
                round_num=round_num,
                roster=roster,
                rules=use_rules,
            )
        ]
        if elites:
            cands = elites
            note += "; force elite TE"
    elif te_mode == "prefer" and roster.get("TE", 0) == 0:
        prefer_ids = {
            id(p)
            for p in cands
            if _elite_te_eligible(
                p,
                overall_pick=overall_pick,
                round_num=round_num,
                roster=roster,
                rules=use_rules,
            )
        }
    if not cands:
        return None, float("nan"), "empty"
    best = None
    best_s = -1e18
    drafted = drafted or []
    repl = repl or {}
    use_weights: dict | None = None
    if profile and profile.get("weights"):
        use_weights = {k: dict(v) for k, v in profile["weights"].items()}
        if weights:
            for band, params in weights.items():
                use_weights.setdefault(band, {}).update(params)
    elif weights:
        use_weights = weights
    for p in cands:
        bonus = archetype_bonus(
            pd.Series(p),
            round_num=round_num,
            yprr_medians=yprr_medians,
            checklist=p.get("checklist_badge"),
        )
        if use_weights:
            params = dict(band_params(band_for_round(round_num)))
            overlay = use_weights.get(band_for_round(round_num), {}) or {}
            for k, v in overlay.items():
                if k != "pos_weight":
                    params[k] = v
            if "pos_weight" not in params:
                params["pos_weight"] = band_params(band_for_round(round_num))["pos_weight"]
            ds = _score_with_params(p, bonus, round_num, roster, params, n_teams, rules=use_rules)
        else:
            ds = draft_score(
                p["p_model"],
                p["p_market"],
                bonus,
                p["pos"],
                round_num,
                roster,
                n_teams=n_teams,
                health_factor=p.get("health_factor", 1.0),
                archetype=p.get("archetype"),
                e_ppg_z=p.get("e_ppg_z", 0.0),
                qb_tier=p.get("qb_tier"),
            )
        s = pick_objective(
            ds,
            p,
            roster,
            drafted,
            repl,
            round_num=round_num,
            remaining=remaining,
            overall_pick=overall_pick,
            slot=slot,
            n_teams=n_teams,
            use_dynamic_vorp=use_dynamic_vorp,
        )
        if id(p) in prefer_ids:
            s *= TE_PREFER_MULT
        if s > best_s:
            best, best_s = p, s
            best["_draft_score_raw"] = ds
    if prefer_ids:
        if best is not None and id(best) in prefer_ids:
            note += "; prefer elite TE"
        else:
            note += "; elite TE eligible, RB/WR preferred"
    if best and best["adp"] is not None and best["adp"] > overall_pick + reach_slack(round_num, profile, rules):
        note += f"; reached {best['name']}"
    need = []
    if roster.get("QB", 0) >= 1:
        need.append("QB filled")
    if roster.get("TE", 0) >= 1:
        need.append("TE filled")
    if not starters_flex_filled(roster):
        need.append("need starters+flex")
    if roster.get("RB", 0) == 0 and round_num >= 4:
        need.append("need RB")
    if roster.get("WR", 0) == 0 and round_num >= 4:
        need.append("need WR")
    if need:
        note += "; " + ", ".join(need)
    return best, float(best_s), note


def board_to_players(board: pd.DataFrame) -> list[dict[str, Any]]:
    pool = board[board["pos"].isin(SKILL_POSITIONS) & board["adp"].notna()]
    return [_row_to_player(r) for _, r in pool.iterrows()]


def simulate_snake(
    board: pd.DataFrame | None = None,
    slot: int = 1,
    *,
    picker: str = "engine",
    n_teams: int = LEAGUE_TEAMS,
    n_rounds: int = DRAFT_ROUNDS,
    yprr_medians: dict[str, float] | None = None,
    weights: dict | None = None,
    record_our_picks: bool = False,
    players: list[dict] | None = None,
    repl: dict[str, float] | None = None,
    profile: dict | None = None,
    opponent: str = "adp",
    rules: dict | None = None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    use_dynamic_vorp: bool | None = None,
) -> dict:
    """One snake draft. `picker` is 'engine', 'adp', or research-only 'media' for `slot`.

    Other teams use `opponent`: adp | adp_value | human | market | adversarial.
    `media` is never production; CLI media-backtest only.
    """
    n_teams = normalize_league(n_teams)
    slot = min(max(1, int(slot)), n_teams)
    rules = dict(rules or {})
    if use_dynamic_vorp is None:
        use_dynamic_vorp = bool(rules.get("use_dynamic_vorp", USE_DYNAMIC_VORP))
    if profile is None:
        if rules.get("use_slot_profile", True) is False:
            profile = profile_for_slot(1, n_teams)
            profile = dict(profile)
            profile["name"] = "early_forced"
        else:
            profile = profile_for_slot(slot, n_teams)
    for k, v in (profile.get("r16") or {}).items():
        rules.setdefault(k, v)
    if players is not None:
        remaining = [dict(p) for p in players]
        medians = yprr_medians or {}
    else:
        if board is None:
            raise ValueError("simulate_snake requires board or players")
        remaining = board_to_players(board)
        medians = yprr_medians if yprr_medians is not None else yprr_median_by_pos(board)
    tag_elite_te_tier(
        remaining,
        k=int(rules.get("te_tier_k", ELITE_TE_TIER_K)),
        p_min=float(rules.get("te_p_min", ELITE_TE_P_MODEL)),
        route_hog_only=bool(rules.get("te_route_hog_only", False)),
    )
    team_rosters = {s: empty_roster() for s in range(1, n_teams + 1)}
    team_picks: dict[int, list[dict]] = {s: [] for s in range(1, n_teams + 1)}
    drafted: list[dict] = []
    repl_ppg = repl if repl is not None else replacement_ppg(
        board if board is not None else pd.DataFrame(remaining), n_teams
    )
    gen = rng if rng is not None else np.random.default_rng(seed)
    opp_kind = str(opponent or "adp")
    opp_styles = {s: style_for_slot(s, gen) for s in range(1, n_teams + 1) if s != slot}

    for rnd, overall, who in snake_slots(n_teams, n_rounds):
        if not remaining:
            break
        greedy_alt = _pick_adp(remaining)
        use_engine = (who == slot and picker == "engine") or (
            who != slot and opp_kind == "adversarial"
        )
        if use_engine:
            who_profile = profile if who == slot else profile_for_slot(who, n_teams)
            who_drafted = drafted if who == slot else team_picks[who]
            chosen, score, note = _pick_engine(
                remaining,
                overall,
                rnd,
                team_rosters[who],
                medians,
                weights if who == slot else None,
                n_teams=n_teams,
                drafted=who_drafted,
                repl=repl_ppg,
                profile=who_profile,
                rules=rules,
                slot=who,
                use_dynamic_vorp=use_dynamic_vorp if who == slot else False,
            )
            if who != slot:
                note = "adversarial_engine"
        elif who == slot and picker == "adp":
            chosen = _pick_adp(remaining)
            score, note = (np.nan, "adp_greedy")
        elif who == slot and picker == "media":
            chosen, note = _pick_media(remaining, overall, rnd, team_rosters[who], rules)
            score = np.nan
        else:
            chosen = pick_opponent(
                remaining,
                kind=opp_kind,
                overall_pick=overall,
                roster=team_rosters[who],
                rng=gen,
                style=opp_styles.get(who),
            )
            score, note = (np.nan, f"opp_{opp_kind}")
        if chosen is None:
            break
        is_reach = bool(
            chosen.get("adp") is not None
            and float(chosen["adp"]) > overall + reach_slack(rnd, profile if who == slot else None, rules)
        )
        pid = chosen.get("player_id")
        if pid is not None and str(pid) not in ("", "nan", "None"):
            remaining = [p for p in remaining if str(p.get("player_id")) != str(pid)]
        else:
            remaining = [
                p
                for p in remaining
                if not (p.get("name") == chosen.get("name") and p.get("pos") == chosen.get("pos"))
            ]

        team_rosters[who] = add_to_roster(team_rosters[who], chosen["pos"])
        rec = {
            "round": rnd,
            "overall_pick": overall,
            "slot": who,
            "name": chosen["name"],
            "pos": chosen["pos"],
            "adp": chosen["adp"],
            "p_model": chosen["p_model"],
            "p_market": chosen["p_market"],
            "mispricing": chosen["mispricing"],
            "p_plays": chosen.get("p_plays"),
            "health_factor": chosen.get("health_factor"),
            "archetype": chosen["archetype"],
            "qb_tier": chosen.get("qb_tier"),
            "e_ppg": chosen.get("e_ppg"),
            "exp_ppg": chosen.get("exp_ppg"),
            "vorp_static": chosen.get("_vorp_static"),
            "vorp_dyn": chosen.get("_vorp_dyn"),
            "vorp": chosen.get("_vorp"),
            "draft_score": None if not np.isfinite(score) else round(float(score), 4),
            "draft_score_raw": chosen.get("_draft_score_raw"),
            "need_note": note,
            "elite_te_tier": bool(chosen.get("elite_te_tier")),
            "is_reach": is_reach,
            "greedy_alt_name": None if greedy_alt is None else greedy_alt.get("name"),
            "greedy_alt_pos": None if greedy_alt is None else greedy_alt.get("pos"),
            "greedy_alt_adp": None if greedy_alt is None else greedy_alt.get("adp"),
            "elite": chosen["elite"],
            "league_winner": chosen["league_winner"],
            "ppg": chosen["ppg"],
            "games": chosen["games"],
            "bye": chosen.get("bye"),
            "team": chosen.get("team"),
            "roster_qb": team_rosters[who].get("QB", 0),
            "roster_rb": team_rosters[who].get("RB", 0),
            "roster_wr": team_rosters[who].get("WR", 0),
            "roster_te": team_rosters[who].get("TE", 0),
            "roster_flex": team_rosters[who].get("FLEX", 0),
        }
        team_picks[who].append(rec)
        if who == slot:
            drafted.append(chosen)

    our = team_picks[slot]
    n_elite = sum(1 for p in our if p["elite"])
    n_lw = sum(1 for p in our if p["league_winner"])
    ppg_sum = sum(p["ppg"] for p in our if p["games"] >= MIN_GAMES)
    starter_ev = realized_starter_ev(our)
    champ = evaluate_slot(team_picks, slot)
    _ = record_our_picks
    return {
        "slot": slot,
        "picker": picker,
        "opponent": opp_kind,
        "n_teams": n_teams,
        "profile": (profile or {}).get("name"),
        "n_picks": len(our),
        "n_elite": n_elite,
        "n_league_winner": n_lw,
        "ppg_sum_eligible": ppg_sum,
        "starter_ev": starter_ev,
        "rs_win_pct": champ["rs_win_pct"],
        "made_playoffs": champ["made_playoffs"],
        "made_semifinal": champ.get("made_semifinal"),
        "won_title": champ["won_title"],
        "playoff_pf": champ["playoff_pf"],
        "picks": our,
        "rosters": team_picks,
    }


def recommended_queue(
    board: pd.DataFrame,
    slot: int,
    yprr_medians: dict[str, float] | None = None,
    *,
    n_teams: int = LEAGUE_TEAMS,
    weights: dict | None = None,
    profile: dict | None = None,
    picker: str = "engine",
) -> pd.DataFrame:
    result = simulate_snake(
        board,
        slot,
        picker=picker,
        yprr_medians=yprr_medians,
        record_our_picks=True,
        n_teams=n_teams,
        weights=weights,
        profile=profile,
    )
    cols = [
        "round",
        "overall_pick",
        "name",
        "pos",
        "adp",
        "p_model",
        "p_market",
        "mispricing",
        "p_plays",
        "archetype",
        "qb_tier",
        "draft_score",
        "need_note",
        "elite_te_tier",
    ]
    df = pd.DataFrame(result["picks"])
    keep = [c for c in cols if c in df.columns]
    return df[keep] if len(df) else pd.DataFrame(columns=cols)
