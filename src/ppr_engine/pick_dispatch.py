"""Live Engine vs ADP pick dispatcher: slot family + per-pick override rule."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ppr_engine.archetypes import yprr_median_by_pos
from ppr_engine.config import (
    DRAFT_ROUNDS,
    DRAFT_SLOT,
    ELITE_TE_P_MODEL,
    ELITE_TE_TIER_K,
    LEAGUE_TEAMS,
    REACH_MIN_P_MODEL,
    REACH_MISPRICING,
    SKILL_POSITIONS,
    follow_for_slot,
    profile_for_slot,
)
from ppr_engine.draft_score import add_to_roster, empty_roster
from ppr_engine.draft_sim import (
    _allowed,
    _pick_adp,
    _pick_engine,
    board_to_players,
    reach_slack,
    snake_slots,
    tag_elite_te_tier,
)
from ppr_engine.league import normalize_league
from ppr_engine.lineup_ev import next_pick_gap, replacement_ppg, slot_need_mult
from ppr_engine.names import norm_name
from ppr_engine.live_status import live_pick_action
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.slot_policy import policy_version
from ppr_engine.board_contract import (
    BoardContractError,
    apply_production_columns,
    format_validation_report,
    validate_pick_board_contract,
)


def _round_for_overall(overall: int, n_teams: int) -> int:
    n = normalize_league(n_teams)
    for rnd, pick, _slot in snake_slots(n, DRAFT_ROUNDS):
        if pick == int(overall):
            return int(rnd)
    return max(1, (int(overall) - 1) // n + 1)


def _next_overall(overall: int, slot: int, n_teams: int) -> int:
    return int(overall) + int(next_pick_gap(overall, slot, n_teams, DRAFT_ROUNDS))


def _same(a: dict | None, b: dict | None) -> bool:
    if a is None or b is None:
        return False
    aid, bid = a.get("player_id"), b.get("player_id")
    if aid is not None and bid is not None and str(aid) not in ("", "nan", "None"):
        return str(aid) == str(bid)
    return norm_name(a.get("name")) == norm_name(b.get("name")) and str(a.get("pos")) == str(b.get("pos"))


def _name(p: dict | None) -> str:
    if p is None:
        return ""
    return str(p.get("name") or "")


def gone_by_next_pick(
    player: dict | None,
    remaining: list[dict],
    overall: int,
    slot: int,
    n_teams: int = LEAGUE_TEAMS,
) -> bool:
    """True if ADP-greedy opponents would take this player before our next pick."""
    if player is None or player.get("adp") is None:
        return False
    gap = next_pick_gap(overall, slot, n_teams, DRAFT_ROUNDS)
    n_taken = max(0, int(gap) - 1)
    if n_taken <= 0:
        return False
    pool = sorted(
        [p for p in remaining if p.get("adp") is not None and str(p.get("pos") or "") in SKILL_POSITIONS],
        key=lambda x: float(x["adp"]),
    )
    for i, p in enumerate(pool, start=1):
        if _same(p, player):
            return i <= n_taken
    return False


def _is_reach(player: dict, overall: int, round_num: int, profile: dict, rules: dict | None) -> bool:
    adp = player.get("adp")
    if adp is None:
        return False
    slack = reach_slack(round_num, profile, rules)
    return float(adp) > float(overall) + float(slack)


def _in_window(player: dict, overall: int, round_num: int, profile: dict, rules: dict | None) -> bool:
    adp = player.get("adp")
    if adp is None:
        return False
    slack = reach_slack(round_num, profile, rules)
    return float(adp) <= float(overall) + float(slack)


def _reach_ok(
    player: dict,
    overall: int,
    round_num: int,
    profile: dict,
    rules: dict | None,
    repl: dict[str, float],
) -> tuple[bool, str]:
    """If the engine pick is a reach, require mispricing / P_model / late e_ppg floor."""
    if not _is_reach(player, overall, round_num, profile, rules):
        return True, "in-window"
    mis_bar = float((profile or {}).get("REACH_MISPRICING", REACH_MISPRICING))
    mis = float(player.get("mispricing") or 0.0)
    pm = float(player.get("p_model") or 0.0)
    if mis < mis_bar:
        return False, f"reach mispricing {mis:.2f} < {mis_bar:.2f}"
    if pm < REACH_MIN_P_MODEL:
        return False, f"reach P_model {pm:.2f} < {REACH_MIN_P_MODEL:.2f}"
    if round_num >= 8:
        e = player.get("e_ppg")
        pos = str(player.get("pos") or "")
        if e is not None and pos in repl:
            try:
                ev = float(e)
            except (TypeError, ValueError):
                ev = None
            if ev is not None and ev < float(repl[pos]):
                return False, f"reach e_ppg {ev:.1f} < replacement {repl[pos]:.1f}"
    return True, "legal reach"


def _floor_ok(player: dict, roster: dict[str, int], round_num: int) -> tuple[bool, str]:
    if round_num < 4:
        return True, "pre-floor"
    pos = str(player.get("pos") or "")
    if roster.get("RB", 0) == 0 and pos != "RB":
        return False, "zero-RB floor"
    if roster.get("WR", 0) == 0 and pos != "WR":
        return False, "zero-WR floor"
    return True, "floor ok"


def _info_missing(v) -> bool:
    if v is None:
        return True
    try:
        if pd.isna(v):
            return True
    except (TypeError, ValueError):
        pass
    s = str(v).strip().lower()
    return s in ("", "nan", "none", "nat", "<na>")


def _info_truthy(v) -> bool:
    if _info_missing(v):
        return False
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes")
    try:
        return bool(v)
    except (TypeError, ValueError):
        return False


def info_confidence(p: dict | None) -> str:
    """High / medium / low from identity, ADP, role, and sample holes. Not a DraftScore input."""
    if p is None:
        return "low"
    holes: list[str] = []
    if _info_missing(p.get("player_id")):
        holes.append("id")
    team = str(p.get("team") or "").strip().lower()
    if _info_missing(p.get("team")) or team in ("unk", "fa", "n/a"):
        holes.append("team")
    if _info_missing(p.get("adp")):
        holes.append("adp")
    if _info_missing(p.get("health_factor")):
        holes.append("health")
    pos = str(p.get("pos") or "")
    ts = p.get("prev_target_share", p.get("target_share_prior"))
    vac = p.get("vacated_target_share")
    if pos in ("WR", "RB", "TE") and _info_missing(ts) and _info_missing(vac):
        holes.append("role")
    proxies: list[str] = []
    mh = p.get("matched_history")
    if mh is False or str(mh).strip().lower() in ("false", "0"):
        proxies.append("history")
    if _info_truthy(p.get("short_sample")):
        proxies.append("sample")
    critical = {"id", "team", "adp", "role", "health"}
    if any(h in critical for h in holes):
        return "low"
    if proxies:
        return "medium"
    return "high"


def engine_override_ok(
    engine: dict | None,
    adp: dict | None,
    *,
    remaining: list[dict],
    overall: int,
    slot: int,
    round_num: int,
    roster: dict[str, int],
    profile: dict,
    rules: dict | None,
    repl: dict[str, float],
    n_teams: int,
    require_in_window: bool = False,
) -> tuple[bool, list[str]]:
    """Override gate for hybrid/ADP seats. Hybrid also fails live-review and low-info."""
    reasons: list[str] = []
    if engine is None:
        return False, ["no engine pick"]
    if not _allowed(engine, roster, round_num, rules, overall):
        return False, ["engine not allowed (roster/round gate)"]
    in_win = _in_window(engine, overall, round_num, profile, rules)
    if require_in_window and not in_win:
        return False, ["engine outside candidate window"]
    if not in_win and not _is_reach(engine, overall, round_num, profile, rules):
        return False, ["engine outside candidate window"]
    rok, rwhy = _reach_ok(engine, overall, round_num, profile, rules, repl)
    if not rok:
        return False, [rwhy]
    reasons.append(rwhy)
    gone_e = gone_by_next_pick(engine, remaining, overall, slot, n_teams)
    gone_a = gone_by_next_pick(adp, remaining, overall, slot, n_teams)
    need_e = slot_need_mult(str(engine.get("pos") or ""), roster)
    need_a = slot_need_mult(str((adp or {}).get("pos") or ""), roster) if adp else 0.0
    survival_or_need = (gone_e and not gone_a) or (need_e > need_a + 1e-9)
    if not survival_or_need:
        reasons.append("engine not more scarce than ADP and does not fill a bigger hole")
        return False, reasons
    if gone_e and not gone_a:
        reasons.append("engine more likely gone by next pick than ADP")
    if need_e > need_a + 1e-9:
        reasons.append(f"engine fills a bigger roster hole ({engine.get('pos')} need {need_e:.2f} vs {need_a:.2f})")
    fok, fwhy = _floor_ok(engine, roster, round_num)
    if not fok:
        return False, [fwhy]
    reasons.append(fwhy)
    if require_in_window:
        if bool(engine.get("live_review_required")):
            return False, ["live-status requires human review; default ADP"]
        conf = info_confidence(engine)
        if conf == "low":
            return False, ["low information confidence; default ADP"]
        reasons.append(f"info_confidence={conf}")
    return True, reasons


def _engine_legal(
    engine: dict | None,
    *,
    overall: int,
    round_num: int,
    roster: dict[str, int],
    profile: dict,
    rules: dict | None,
    repl: dict[str, float],
) -> tuple[bool, list[str]]:
    """Conditions (1)(2/window-or-legal-reach)(3)(5) — engine-family default gate."""
    if engine is None:
        return False, ["no engine pick"]
    fails: list[str] = []
    if not _allowed(engine, roster, round_num, rules, overall):
        fails.append("engine not allowed (roster/round gate)")
    in_win = _in_window(engine, overall, round_num, profile, rules)
    rok, rwhy = _reach_ok(engine, overall, round_num, profile, rules, repl)
    if not in_win and not rok:
        fails.append(rwhy if not rok else "engine outside candidate window")
    elif not rok:
        fails.append(rwhy)
    fok, fwhy = _floor_ok(engine, roster, round_num)
    if not fok:
        fails.append(fwhy)
    return (not fails), fails or [rwhy, fwhy]


def _shipped_weights(n_teams: int) -> dict | None:
    n = normalize_league(n_teams)
    path = OUTPUT_DIR / ("draft_backtest.json" if n == 8 else f"draft_backtest_{n}.json")
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("shipped_weights") != "grid_best":
        return None
    best = (payload.get("grid") or {}).get("best") or {}
    weights = best.get("weights")
    return weights if isinstance(weights, dict) else None


def _blocked_names(
    remaining: list[dict],
    roster: dict[str, int],
    round_num: int,
    rules: dict | None,
    overall: int,
    limit: int = 4,
) -> list[str]:
    out = []
    pool = sorted(
        [p for p in remaining if p.get("adp") is not None],
        key=lambda x: float(x["adp"]),
    )
    for p in pool:
        if _allowed(p, roster, round_num, rules, overall):
            continue
        why = "blocked"
        if (
            round_num >= 4
            and str(p.get("pos")) == "RB"
            and roster.get("WR", 0) < 2
            and roster.get("RB", 0) >= 2
        ):
            why = "WR-before-RB3"
        out.append(f"{p.get('name')} ({p.get('pos')}: {why})")
        if len(out) >= limit:
            break
    return out


def dispatch_pick(
    remaining: list[dict],
    *,
    slot: int,
    overall: int,
    roster: dict[str, int],
    n_teams: int = LEAGUE_TEAMS,
    yprr_medians: dict[str, float] | None = None,
    repl: dict[str, float] | None = None,
    drafted: list[dict] | None = None,
    weights: dict | None = None,
) -> dict[str, Any]:
    n_teams = normalize_league(n_teams)
    slot = min(max(1, int(slot)), n_teams)
    overall = int(overall)
    round_num = _round_for_overall(overall, n_teams)
    family = follow_for_slot(slot)
    profile = profile_for_slot(slot, n_teams)
    rules = dict(profile.get("r16") or {})
    tag_elite_te_tier(
        remaining,
        k=int(rules.get("te_tier_k", ELITE_TE_TIER_K)),
        p_min=float(rules.get("te_p_min", ELITE_TE_P_MODEL)),
        route_hog_only=bool(rules.get("te_route_hog_only", False)),
    )
    medians = yprr_medians or {}
    repl = repl or {}
    drafted = drafted or []
    wts = weights if weights is not None else _shipped_weights(n_teams)
    engine, eng_score, eng_note = _pick_engine(
        remaining,
        overall,
        round_num,
        roster,
        medians,
        wts,
        n_teams=n_teams,
        drafted=drafted,
        repl=repl,
        profile=profile,
        rules=rules,
        slot=slot,
    )
    adp = _pick_adp(remaining)
    slack = reach_slack(round_num, profile, rules)
    next_ov = _next_overall(overall, slot, n_teams)
    gone_e = gone_by_next_pick(engine, remaining, overall, slot, n_teams)
    gone_a = gone_by_next_pick(adp, remaining, overall, slot, n_teams)
    legal, legal_why = _engine_legal(
        engine,
        overall=overall,
        round_num=round_num,
        roster=roster,
        profile=profile,
        rules=rules,
        repl=repl,
    )
    ok, ok_why = engine_override_ok(
        engine,
        adp,
        remaining=remaining,
        overall=overall,
        slot=slot,
        round_num=round_num,
        roster=roster,
        profile=profile,
        rules=rules,
        repl=repl,
        n_teams=n_teams,
        require_in_window=family in ("hybrid", "adp"),
    )
    wait_adp = False
    if (
        engine is not None
        and adp is not None
        and not _same(engine, adp)
        and not gone_e
        and gone_a
        and slot_need_mult(str(adp.get("pos") or ""), roster) >= 1.0
    ):
        wait_adp = True

    rec = "FOLLOW_ADP"
    take = adp
    why: list[str] = []
    if engine is None and adp is None:
        rec = "FOLLOW_ADP"
        why = ["empty board"]
    elif _same(engine, adp):
        rec = "CONSENSUS"
        take = engine or adp
        why = ["engine and ADP name the same player"]
    elif family == "engine":
        if wait_adp:
            rec = "FOLLOW_ADP"
            take = adp
            why = ["engine likely available at next pick; ADP fills a need now"]
        elif not legal:
            rec = "FOLLOW_ADP"
            take = adp
            why = legal_why
        else:
            rec = "ENGINE_OVERRIDE"
            take = engine
            why = legal_why
            if gone_e:
                why.append("engine likely gone by next pick")
    else:
        # hybrid / adp: start ADP; switch only if override_ok
        if ok:
            rec = "ENGINE_OVERRIDE"
            take = engine
            why = ok_why
        else:
            rec = "FOLLOW_ADP"
            take = adp
            why = ok_why if ok_why else ["slot family starts ADP"]

    rest = [p for p in remaining if not _same(p, take)]
    fb_eng, _, _ = _pick_engine(
        rest,
        overall,
        round_num,
        roster,
        medians,
        wts,
        n_teams=n_teams,
        drafted=drafted,
        repl=repl,
        profile=profile,
        rules=rules,
        slot=slot,
    )
    fb_adp = _pick_adp(rest)
    blocked = _blocked_names(remaining, roster, round_num, rules, overall)
    card = {
        "slot": slot,
        "family": family,
        "overall_pick": overall,
        "round": round_num,
        "next_overall": next_ov,
        "recommendation": rec,
        "take": _name(take),
        "take_pos": None if take is None else take.get("pos"),
        "take_adp": None if take is None else take.get("adp"),
        "take_p_model": None if take is None else take.get("p_model"),
        "take_p_market": None if take is None else take.get("p_market"),
        "take_mispricing": None if take is None else take.get("mispricing"),
        "take_e_ppg": None if take is None else take.get("e_ppg"),
        "take_live_status": None if take is None else take.get("live_status"),
        "take_live_avail": None if take is None else take.get("live_availability_mult"),
        "take_live_role": None if take is None else take.get("live_role_mult"),
        "take_live_risk_delta": None if take is None else take.get("live_risk_delta"),
        "take_live_source": None if take is None else take.get("live_source"),
        "take_live_published_at": None if take is None else take.get("live_published_at"),
        "take_live_confidence": None if take is None else take.get("live_confidence"),
        "take_live_review_required": bool(take.get("live_review_required")) if take else False,
        "engine_name": _name(engine),
        "engine_pos": None if engine is None else engine.get("pos"),
        "engine_adp": None if engine is None else engine.get("adp"),
        "engine_score": None if engine is None else eng_score,
        "engine_note": eng_note,
        "adp_name": _name(adp),
        "adp_pos": None if adp is None else adp.get("pos"),
        "adp_adp": None if adp is None else adp.get("adp"),
        "fallback_engine": _name(fb_eng),
        "fallback_adp": _name(fb_adp),
        "max_adp_reach": overall + slack,
        "gone_engine": gone_e,
        "gone_adp": gone_a,
        "why": why,
        "blocked": blocked,
        "roster_rb": roster.get("RB", 0),
        "roster_wr": roster.get("WR", 0),
        "roster_te": roster.get("TE", 0),
        "roster_qb": roster.get("QB", 0),
    }
    card = _finalize_card(
        card,
        take=take,
        remaining=remaining,
        roster=roster,
        round_num=round_num,
        rules=rules,
        overall=overall,
        family=family,
        slack=slack,
        engine=engine,
        adp=adp,
        fb_eng=fb_eng,
        fb_adp=fb_adp,
        rec=rec,
        why=why,
    )
    card["text"] = format_card(card)
    return card


def _player_action(p: dict | None) -> str:
    if p is None:
        return "NONE"
    return live_pick_action(
        str(p.get("live_status") or ""),
        str(p.get("live_review_status") or ""),
        str(p.get("live_effect") or ""),
    )


def _is_reach_take(p: dict | None, overall: int) -> bool:
    if p is None or p.get("adp") is None:
        return False
    return float(p["adp"]) > float(overall)


def _collect_fallbacks(remaining: list[dict], take: dict | None, roster, round_num, rules, overall, extra: list) -> list[str]:
    names = []
    for p in extra:
        n = _name(p)
        if n and n not in names and n != _name(take):
            names.append(n)
    rest = sorted(
        [p for p in remaining if p.get("adp") is not None and not _same(p, take)],
        key=lambda x: float(x["adp"]),
    )
    for p in rest:
        if _player_action(p) == "BLOCKED":
            continue
        if not _allowed(p, roster, round_num, rules, overall):
            continue
        n = _name(p)
        if n and n not in names:
            names.append(n)
        if len(names) >= 5:
            break
    return names[:5]


def _recommendation_type(rec: str, family: str, action: str, take: dict | None, overall: int, adp_blocked: bool) -> str:
    if action == "BLOCKED":
        return "BLOCKED"
    if action == "ADP_ONLY" and take is not None and _is_reach_take(take, overall):
        return "MANUAL_REVIEW"
    if action == "ADP_ONLY":
        return "MANUAL_REVIEW"
    if adp_blocked:
        return "MANUAL_REVIEW"
    if rec == "FOLLOW_ADP":
        return "ADP"
    if rec == "ENGINE_OVERRIDE" and family in ("hybrid", "adp"):
        return "HYBRID_OVERRIDE"
    return "ENGINE"


def _finalize_card(
    card: dict,
    *,
    take,
    remaining,
    roster,
    round_num,
    rules,
    overall,
    family,
    slack,
    engine,
    adp,
    fb_eng,
    fb_adp,
    rec,
    why,
) -> dict:
    from ppr_engine.adp_snapshots import freshness_state

    action = _player_action(take)
    adp_state = freshness_state()
    rec_type = _recommendation_type(rec, family, action, take, overall, bool(adp_state.get("block")))
    fallbacks = _collect_fallbacks(remaining, take, roster, round_num, rules, overall, [fb_eng, fb_adp])
    primary = take
    if rec_type == "BLOCKED" and fallbacks:
        nxt = next((p for p in remaining if _name(p) == fallbacks[0]), None)
        if nxt is not None:
            primary = nxt
            rec_type = _recommendation_type("FOLLOW_ADP", family, _player_action(nxt), nxt, overall, bool(adp_state.get("block")))
            why = list(why) + [f"primary blocked by live status {take.get('live_status')}; promoted {fallbacks[0]}"]
            card["take"] = _name(nxt)
            card["take_pos"] = nxt.get("pos")
            card["take_adp"] = nxt.get("adp")
            card["take_p_model"] = nxt.get("p_model")
            card["take_live_status"] = nxt.get("live_status")
            card["take_live_review_required"] = bool(nxt.get("live_review_required"))
            fallbacks = [n for n in fallbacks if n != _name(nxt)]
            take = nxt
            action = _player_action(nxt)
    if rec_type == "MANUAL_REVIEW" and action == "ADP_ONLY" and take is not None and _is_reach_take(take, overall):
        why = list(why) + ["verified limitation: take at ADP or later; do not reach"]
        if adp is not None and not _same(take, adp):
            card["take"] = _name(adp)
            card["take_pos"] = adp.get("pos")
            card["take_adp"] = adp.get("adp")
            rec_type = "ADP"
            why.append(f"fell back to ADP {adp.get('name')}")
            take = adp
    card["recommendation_type"] = rec_type
    card["primary_player"] = card.get("take")
    card["fallback_players"] = fallbacks
    card["max_allowed_reach"] = card.get("max_adp_reach")
    card["current_adp_window"] = f"{int(overall) - 10}-{int(overall) + int(slack)}"
    card["roster_state"] = (
        f"RB={card.get('roster_rb')} WR={card.get('roster_wr')} "
        f"TE={card.get('roster_te')} QB={card.get('roster_qb')}"
    )
    card["slot_policy_version"] = policy_version()
    gone_e = bool(card.get("gone_engine"))
    card["wait_risk"] = "High" if gone_e else "Medium"
    card["live_action"] = action
    card["live_effect"] = None if take is None else take.get("live_effect")
    card["why"] = why
    card["why_now_vs_wait_vs_adp"] = "; ".join(str(x) for x in why) if isinstance(why, list) else str(why)
    card["score_components"] = {
        "p_model": None if take is None else take.get("p_model"),
        "p_market": None if take is None else take.get("p_market"),
        "mispricing": None if take is None else take.get("mispricing"),
        "e_ppg": None if take is None else take.get("e_ppg"),
        "engine_score": card.get("engine_score"),
    }
    card["adp_age_hours"] = adp_state.get("age_hours")
    card["adp_stale"] = bool(adp_state.get("warn"))
    warns = []
    if adp_state.get("block"):
        warns.append("ADP stale beyond 72h — do not treat as locked; run refresh-adp")
    elif adp_state.get("warn"):
        warns.append("ADP older than 24h")
    if take and take.get("information_confidence") == "low":
        warns.append("low information_confidence")
    if action != "NONE":
        warns.append(f"live_action={action}")
    card["warnings"] = warns
    rec_map = {"ENGINE": "ENGINE", "HYBRID_OVERRIDE": "ENGINE_OVERRIDE", "ADP": "FOLLOW_ADP", "MANUAL_REVIEW": "MANUAL_REVIEW", "BLOCKED": "BLOCKED"}
    card["recommendation"] = rec_map.get(rec_type, rec)
    return card


def load_board_meta() -> dict:
    path = OUTPUT_DIR / "board_2026.meta.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


class PickContextError(SystemExit):
    """League, slot, or board-hash context is not valid for a locked pick."""


def assert_pick_context(slot: int, n_teams: int) -> dict:
    """Fail closed when the requested seat does not match the scored board."""
    n_teams = normalize_league(n_teams)
    slot = int(slot)
    if slot < 1 or slot > n_teams:
        raise PickContextError(
            f"NOT_DRAFT_READY: slot {slot} is not valid in a {n_teams}-team league."
        )
    meta = load_board_meta()
    if meta.get("n_teams") is not None and int(meta["n_teams"]) != n_teams:
        raise PickContextError(
            f"NOT_DRAFT_READY: board is {meta['n_teams']}-team; pick requested {n_teams}. "
            f"Re-run: uv run ppr-engine apply-2026 --slot {slot} --league {n_teams}"
        )
    if meta.get("slot_policy_version") and str(meta["slot_policy_version"]) != policy_version():
        raise PickContextError(
            f"NOT_DRAFT_READY: board slot_policy_version {meta['slot_policy_version']} "
            f"!= current {policy_version()}. Re-run apply-2026."
        )
    return meta


def format_card(c: dict) -> str:
    why = c.get("why") or []
    if isinstance(why, str):
        why_s = why
    else:
        why_s = "; ".join(str(x) for x in why)
    blocked = c.get("blocked") or []
    block_s = "; ".join(blocked) if blocked else "(none)"
    fb_list = c.get("fallback_players") or [x for x in (c.get("fallback_engine"), c.get("fallback_adp")) if x]
    fb = ", ".join(str(x) for x in fb_list if x)
    rec_show = c.get("recommendation_type") or c.get("recommendation")
    lines = [
        f"Pick {c['overall_pick']} — Slot {c['slot']} — Round {c['round']}",
        f"Recommendation: {rec_show}",
        f"Take: {c.get('take') or '(none)'} ({c.get('take_pos') or '?'}, ADP {c.get('take_adp')})",
        f"Fallbacks: {fb or '(none)'}",
        f"Max ADP reach: {c.get('max_allowed_reach') or c.get('max_adp_reach')}",
        f"Slot policy: {c.get('slot_policy_version') or ''}",
        f"Gone by next pick ({c.get('next_overall')}): engine={c.get('gone_engine')} "
        f"({c.get('engine_name')}) ADP={c.get('gone_adp')} ({c.get('adp_name')})",
        f"Why: {why_s}",
        f"Do not take: {block_s}",
        f"Family: {c.get('family')} · roster RB={c.get('roster_rb')} WR={c.get('roster_wr')} "
        f"TE={c.get('roster_te')} QB={c.get('roster_qb')}",
    ]
    live_status = "" if _info_missing(c.get("take_live_status")) else str(c.get("take_live_status"))
    live = []
    if live_status:
        live.append(f"live status {live_status}")
    if not _info_missing(c.get("take_live_avail")):
        live.append(f"avail {c.get('take_live_avail')}")
    if not _info_missing(c.get("take_live_role")):
        live.append(f"role {c.get('take_live_role')}")
    if not _info_missing(c.get("take_live_risk_delta")):
        live.append(f"LiveRiskDelta {c.get('take_live_risk_delta')}")
    if live:
        lines.append("Availability: " + "; ".join(str(x) for x in live))
    if c.get("take_live_review_required") or live_status:
        src = c.get("take_live_source") or "overlay"
        conf = c.get("take_live_confidence")
        when = c.get("take_live_published_at") or ""
        action = c.get("live_action") or "ANNOTATION"
        if action == "BLOCKED":
            guide = "BLOCKED: do not take the flagged player; use the fallback sequence."
        elif action == "ADP_ONLY":
            guide = "MANUAL_REVIEW: take only at ADP or later; do not reach."
        else:
            guide = "ANNOTATION: score remains eligible; confirm status before overriding ADP."
        lines.append(
            f"{guide} Source {src}"
            + (f", confidence {conf}" if conf not in (None, "") else "")
            + (f", as-of {when}" if when else "")
            + ". Overlay does not change DraftScore."
        )
        if c.get("fallback_players"):
            lines.append("Fallback sequence: " + ", ".join(str(x) for x in c["fallback_players"]))
    return "\n".join(lines)


def parse_taken(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [p.strip() for p in str(raw).split(",") if p.strip()]


def parse_roster(raw: str | None) -> dict[str, int] | None:
    if not raw:
        return None
    out = empty_roster()
    for part in str(raw).split(","):
        part = part.strip()
        if not part or "=" not in part:
            continue
        k, v = part.split("=", 1)
        key = k.strip().upper()
        if key in out or key in ("QB", "RB", "WR", "TE", "FLEX"):
            try:
                out[key] = int(v.strip())
            except ValueError:
                continue
    return out


def remaining_after_taken(players: list[dict], taken: list[str]) -> list[dict]:
    taken_n = {norm_name(t) for t in taken if t}
    if not taken_n:
        return list(players)
    return [p for p in players if norm_name(p.get("name")) not in taken_n]


def roster_from_taken_order(
    taken: list[str],
    slot: int,
    overall: int,
    n_teams: int,
    players: list[dict] | None = None,
) -> dict[str, int]:
    """Assign taken names in overall-pick order onto snake seats; return this slot's roster."""
    roster = empty_roster()
    n_teams = normalize_league(n_teams)
    by_name = {norm_name(p.get("name")): p for p in (players or [])}
    for rnd, pick, who in snake_slots(n_teams, DRAFT_ROUNDS):
        if pick >= int(overall):
            break
        idx = pick - 1
        if idx >= len(taken):
            continue
        if who != int(slot):
            continue
        p = by_name.get(norm_name(taken[idx]))
        pos = str((p or {}).get("pos") or "")
        if pos:
            roster = add_to_roster(roster, pos)
    return roster


def load_board_players(board: pd.DataFrame | None = None) -> tuple[pd.DataFrame, list[dict], dict, dict]:
    if board is None:
        board = pd.read_csv(OUTPUT_DIR / "board_2026.csv")
    players = board_to_players(board)
    med = yprr_median_by_pos(board) if "pos" in board.columns else {}
    repl = replacement_ppg(board, LEAGUE_TEAMS)
    return board, players, med, repl


def authorize_pick_board(
    *,
    board_path: Path | None = None,
    allow_stale: bool = False,
    now_utc: datetime | None = None,
    requested_as_of: datetime | None = None,
    n_teams: int = LEAGUE_TEAMS,
) -> tuple[pd.DataFrame, dict]:
    """Fail closed before any recommendation. --allow-stale is not a contract bypass."""
    from pathlib import Path as _Path

    path = _Path(board_path) if board_path is not None else (OUTPUT_DIR / "board_2026.csv")
    if allow_stale:
        raise BoardContractError(
            "PICK BLOCKED: --allow-stale is not a contract or ADP-freshness bypass. "
            "ADP-aware pick requires a fresh ADP snapshot under the 72-hour policy."
        )
    result = validate_pick_board_contract(
        path,
        requested_as_of=requested_as_of,
        now_utc=now_utc,
        adp_aware=True,
        n_teams=n_teams,
    )
    disclosure = format_validation_report(result, for_pick=True)
    print(disclosure)
    result.raise_if_blocked()
    raw = pd.read_csv(path)
    board = apply_production_columns(raw, result.manifest or {})
    mapping = (result.manifest or {}).get("prediction_columns") or {}
    for dest, src in mapping.items():
        if dest in {"e_ppg", "e_games", "e_points"} and src in board.columns and dest in board.columns:
            if src != dest:
                continue
            # identity mapping: still the production columns
            pass
    return board, {
        "manifest": result.manifest,
        "warnings": result.warnings,
        "disclosure": disclosure,
        "board_path": str(path),
    }


def replay_slot_cards(
    *,
    slot: int = DRAFT_SLOT,
    n_teams: int = LEAGUE_TEAMS,
    board: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """ADP-greedy opponents; dispatcher picks at `slot`. One card per our turn."""
    ensure_dirs()
    n_teams = normalize_league(n_teams)
    _board, players, med, repl = load_board_players(board)
    remaining = [dict(p) for p in players]
    roster = empty_roster()
    drafted: list[dict] = []
    rows = []
    for rnd, overall, who in snake_slots(n_teams, DRAFT_ROUNDS):
        if not remaining:
            break
        if who == int(slot):
            card = dispatch_pick(
                remaining,
                slot=slot,
                overall=overall,
                roster=roster,
                n_teams=n_teams,
                yprr_medians=med,
                repl=repl,
                drafted=drafted,
            )
            rows.append(card)
            take_name = card.get("take")
            chosen = next((p for p in remaining if str(p.get("name")) == take_name), None)
            if chosen is None:
                chosen = _pick_adp(remaining)
        else:
            chosen = _pick_adp(remaining)
        if chosen is None:
            break
        pid = chosen.get("player_id")
        if pid is not None and str(pid) not in ("", "nan", "None"):
            remaining = [p for p in remaining if str(p.get("player_id")) != str(pid)]
        else:
            remaining = [
                p
                for p in remaining
                if not (p.get("name") == chosen.get("name") and p.get("pos") == chosen.get("pos"))
            ]
        if who == int(slot):
            roster = add_to_roster(roster, str(chosen.get("pos") or ""))
            drafted.append(chosen)
    df = pd.DataFrame(rows)
    if "why" in df.columns:
        df["why"] = df["why"].map(lambda x: "; ".join(x) if isinstance(x, list) else x)
    if "blocked" in df.columns:
        df["blocked"] = df["blocked"].map(lambda x: "; ".join(x) if isinstance(x, list) else x)
    if "fallback_players" in df.columns:
        df["fallback_players"] = df["fallback_players"].map(
            lambda x: "; ".join(x) if isinstance(x, list) else x
        )
    if "warnings" in df.columns:
        df["warnings"] = df["warnings"].map(lambda x: "; ".join(x) if isinstance(x, list) else x)
    if "score_components" in df.columns:
        df["score_components"] = df["score_components"].map(
            lambda x: json.dumps(x) if isinstance(x, dict) else x
        )
    return df


def run_pick(
    *,
    slot: int | None = None,
    overall: int | None = None,
    taken: str | None = None,
    roster_raw: str | None = None,
    n_teams: int = LEAGUE_TEAMS,
    write_replay: bool = True,
    allow_stale: bool = False,
    board_path: Path | None = None,
    now_utc: datetime | None = None,
) -> dict:
    ensure_dirs()
    n_teams = normalize_league(n_teams)
    slot = int(slot if slot is not None else DRAFT_SLOT)
    assert_pick_context(slot, n_teams)
    _board, auth = authorize_pick_board(
        board_path=board_path,
        allow_stale=allow_stale,
        now_utc=now_utc,
        n_teams=n_teams,
    )
    _board, players, med, repl = load_board_players(_board)
    taken_names = parse_taken(taken)
    if overall is None:
        df = replay_slot_cards(slot=slot, n_teams=n_teams, board=_board)
        path = OUTPUT_DIR / f"pick_cards_slot{slot}.csv"
        df.to_csv(path, index=False)
        print(f"  wrote {path} ({len(df)} picks)")
        for _, r in df.iterrows():
            print()
            print(r.get("text") or "")
        if write_replay:
            _write_report(df, slot)
        return {"cards": df.to_dict(orient="records"), "path": str(path), "authorization": auth}

    if not taken_names:
        df = replay_slot_cards(slot=slot, n_teams=n_teams, board=_board)
        path = OUTPUT_DIR / f"pick_cards_slot{slot}.csv"
        df.to_csv(path, index=False)
        hit = df[df["overall_pick"] == int(overall)]
        if hit.empty:
            raise SystemExit(f"no slot {slot} card at overall pick {overall}")
        rec = hit.iloc[0].to_dict()
        print(rec.get("text") or "")
        one = OUTPUT_DIR / f"pick_card_slot{slot}_p{overall}.json"
        one.write_text(json.dumps(rec, indent=2, default=str))
        print(f"  wrote {one}")
        rec["authorization"] = auth
        return rec

    remaining = remaining_after_taken(players, taken_names)
    roster_ov = parse_roster(roster_raw)
    if roster_ov is None:
        roster_ov = roster_from_taken_order(taken_names, slot, overall, n_teams, players)
    drafted = []
    if taken_names:
        by_name = {norm_name(p.get("name")): p for p in players}
        n = normalize_league(n_teams)
        for rnd, pick, who in snake_slots(n, DRAFT_ROUNDS):
            if pick >= int(overall):
                break
            idx = pick - 1
            if idx >= len(taken_names) or who != slot:
                continue
            p = by_name.get(norm_name(taken_names[idx]))
            if p:
                drafted.append(p)
    card = dispatch_pick(
        remaining,
        slot=slot,
        overall=int(overall),
        roster=roster_ov,
        n_teams=n_teams,
        yprr_medians=med,
        repl=repl,
        drafted=drafted,
    )
    print(card["text"])
    one = OUTPUT_DIR / f"pick_card_slot{slot}_p{overall}.json"
    one.write_text(json.dumps(card, indent=2, default=str))
    print(f"  wrote {one}")
    card["authorization"] = auth
    return card


def _write_report(df: pd.DataFrame, slot: int) -> None:
    lines = [
        "# Live pick dispatcher",
        "",
        f"*Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · "
        f"slot {slot} · 2026 board · ADP-greedy opponents*",
        "",
        "Layer 1 is `config/slot_policy_current.json` (which policy family). Layer 2 is this per-pick rule: "
        "compare `_pick_engine` vs `_pick_adp` among remaining players, then apply "
        "window / reach / roster-floor / ADP-greedy survival gates.",
        "",
        "## Slot family",
        "",
        "| Slot | Family | Queue picker | Notes |",
        "|---:|---|---|---|",
        "| 1 | engine | engine | Title Δ +4.9pp vs ADP (CI includes 0) |",
        "| 2–3 | hybrid | adp | Start ADP; ENGINE_OVERRIDE only if window/reach/need/floor plus live-review and info-confidence gates pass |",
        "| 4 | adp | adp | TE-tier grid: no-reach force lost; reach failed humans |",
        "| 5 | engine | engine | Championship point estimate positive |",
        "| 6 | hybrid | adp | policy_conflict: default ADP; no-reach top-2 TE *preference*, not a lock |",
        "| 7–8 | adp | adp | Engine loses to ADP on title P |",
        "",
        "## Per-pick rule",
        "",
        "Survival: a player is gone by next pick if their ADP rank among remaining "
        "skill players is ≤ `next_pick_gap - 1` (ADP-greedy opponents).",
        "",
        "- **engine family:** take engine unless the pick is illegal, a bad reach, or "
        "violates the zero-RB/WR floor. If engine survives and ADP does not and ADP "
        "fills a need, `FOLLOW_ADP` (wait). Same name → `CONSENSUS`.",
        "- **hybrid / adp family:** start ADP; `ENGINE_OVERRIDE` only if allowed, "
        "in-window or legal reach, more scarce than ADP *or* a bigger roster hole, "
        "floor-safe, and not `live_review_required` or `information_confidence=low`.",
        "",
        f"## 2026 slot {slot} cards",
        "",
        "| Rd | Pick | Rec | Take | Pos | Engine | ADP | Gone E | Gone A |",
        "|---:|---:|---|---|---|---|---|---|---|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {int(r['round'])} | {int(r['overall_pick'])} | {r['recommendation']} | "
            f"{r['take']} | {r.get('take_pos')} | {r.get('engine_name')} | {r.get('adp_name')} | "
            f"{r.get('gone_engine')} | {r.get('gone_adp')} |"
        )
    lines += [
        "",
        "CLI: `uv run ppr-engine pick --slot 1` (replay) or "
        "`uv run ppr-engine pick --slot 1 --overall 33 --taken \"Name1,Name2\"`.",
        "",
        f"Artifact: `output/pick_cards_slot{slot}.csv`. Spec A is frozen.",
        "",
    ]
    path = REPORTS_DIR / "pick_dispatch.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"  wrote {path}")
