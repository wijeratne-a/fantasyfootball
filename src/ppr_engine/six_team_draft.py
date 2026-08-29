"""6-team 26-round low-latency draft assistant.

Separate product from the frozen 8-team 15-round pick path.
Does not import pick_dispatch. Authorization via board_contract only.
Does not mutate config.ROSTER / LEAGUE_TEAMS / DRAFT_ROUNDS.
Does not use FSE/YouTube as numeric inputs. ADP/DraftScore are navigation.
Empty 2026 injuries ≠ healthy. Stale depth charts ≠ 2026 truth.
Uncalibrated intervals are not confidence. DraftScore title CIs include 0.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ppr_engine.board_contract import (
    BoardContractError,
    INCUMBENT_IDENTITY,
    apply_production_columns,
    format_validation_report,
    inspect_data_health,
    validate_pick_board_contract,
)
from ppr_engine.config import (
    ADP_FRESH_HOURS_BLOCK,
    SIX_TEAM_26_BENCH,
    SIX_TEAM_26_FLEX_POSITIONS,
    SIX_TEAM_26_PROFILE,
    SIX_TEAM_26_PROFILE_ID,
    SIX_TEAM_26_ROUNDS,
    SIX_TEAM_26_STARTERS,
    SIX_TEAM_26_TEAMS,
)
from ppr_engine.lineup_ev import next_pick_gap
from ppr_engine.names import norm_name
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.scoring_spec import LOCKED_HASH, assert_locked_scoring, scoring_hash

MODEL_VERSION = "six_team_draft_live_2026.08.28"
SKILL = ("QB", "RB", "WR", "TE")
K_DEF = ("K", "DEF", "DST", "PK")
FLEX_POS = SIX_TEAM_26_FLEX_POSITIONS
STARTERS = dict(SIX_TEAM_26_STARTERS)
DISPLAY_ONLY_BANNER = "DISPLAY-ONLY — NOT A VALIDATED PICK"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def profile() -> dict[str, Any]:
    return dict(SIX_TEAM_26_PROFILE)


def empty_six_roster() -> dict[str, int]:
    return {
        "QB": 0,
        "RB": 0,
        "WR": 0,
        "TE": 0,
        "FLEX": 0,
        "K": 0,
        "DEF": 0,
        "BENCH": 0,
        "DST": 0,
    }


def _canon_pos(pos: object) -> str:
    p = str(pos or "").upper().strip()
    if p in {"HB", "FB"}:
        return "RB"
    if p in {"DST", "D/ST", "DEFENSE"}:
        return "DEF"
    if p in {"PK", "KICKER"}:
        return "K"
    return p


def add_to_six_roster(roster: dict[str, int], pos: str) -> dict[str, int]:
    """Fill dedicated starters, then FLEX (RB/WR/TE), then bench. Does not use 8-team ROSTER."""
    r = dict(roster)
    pos = _canon_pos(pos)
    if pos == "DST":
        pos = "DEF"
    if pos == "QB" and r.get("QB", 0) < STARTERS["QB"]:
        r["QB"] = r.get("QB", 0) + 1
    elif pos == "K" and r.get("K", 0) < STARTERS["K"]:
        r["K"] = r.get("K", 0) + 1
    elif pos == "DEF" and r.get("DEF", 0) < STARTERS["DEF"]:
        r["DEF"] = r.get("DEF", 0) + 1
    elif pos in FLEX_POS and r.get(pos, 0) < STARTERS.get(pos, 0):
        r[pos] = r.get(pos, 0) + 1
    elif pos in FLEX_POS and r.get("FLEX", 0) < STARTERS["FLEX"]:
        r["FLEX"] = r.get("FLEX", 0) + 1
        r[pos] = r.get(pos, 0) + 1
    else:
        r["BENCH"] = r.get("BENCH", 0) + 1
        r[pos] = r.get(pos, 0) + 1
    return r


def roster_need(roster: dict[str, int], pos: str) -> str:
    pos = _canon_pos(pos)
    if pos == "DST":
        pos = "DEF"
    if pos in ("QB", "K", "DEF"):
        cap = STARTERS.get(pos, 0)
        have = roster.get(pos, 0)
        if have < cap:
            return "starter"
        return "bench"
    if pos not in FLEX_POS:
        return "bench"
    if roster.get(pos, 0) < STARTERS.get(pos, 0):
        return "starter"
    if roster.get("FLEX", 0) < STARTERS["FLEX"]:
        return "flex"
    return "bench"


def snake_slots(n_teams: int, n_rounds: int) -> list[tuple[int, int, int]]:
    out = []
    pick = 1
    for rnd in range(1, n_rounds + 1):
        order = range(1, n_teams + 1) if rnd % 2 == 1 else range(n_teams, 0, -1)
        for slot in order:
            out.append((rnd, pick, slot))
            pick += 1
    return out


def _truthy(v: Any) -> bool:
    if v is None:
        return False
    try:
        if pd.isna(v):
            return False
    except (TypeError, ValueError):
        pass
    if isinstance(v, str):
        return v.strip().lower() in {"1", "true", "yes"}
    return bool(v)


def _missing(v: Any) -> bool:
    if v is None:
        return True
    try:
        if pd.isna(v):
            return True
    except (TypeError, ValueError):
        pass
    return str(v).strip().lower() in {"", "nan", "none", "<na>"}


def label_flags(row: dict[str, Any], health: dict[str, Any] | None = None) -> list[str]:
    flags: list[str] = []
    if _truthy(row.get("team_change") or row.get("team_change_flag")):
        flags.append("team_change")
    if _truthy(row.get("adp_vs_roster_conflict") or row.get("roster_adp_conflict_flag")):
        flags.append("roster_adp_conflict")
    health = health or {}
    if health.get("fse_attached"):
        flags.append("fse_label_only")
    inj = str(health.get("injury_status") or row.get("injury_or_eligibility_status") or "")
    if "empty" in inj or inj == "fetched_empty":
        flags.append("empty_injuries_not_health")
    dc = str(health.get("depth_chart_status") or "")
    if "stale" in dc:
        flags.append("stale_depth_chart")
    flags.append("uncalibrated_intervals")
    flags.append("draftscore_title_ci_includes_0")
    return flags


def players_from_board(board: pd.DataFrame, health: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rec in board.to_dict(orient="records"):
        pos = _canon_pos(rec.get("pos") or rec.get("position"))
        name = str(rec.get("name") or rec.get("player_name") or "")
        pid = str(rec.get("player_id") or "")
        adp = rec.get("adp")
        try:
            adp_f = float(adp) if adp is not None and not _missing(adp) else None
        except (TypeError, ValueError):
            adp_f = None
        e_pts = rec.get("e_points")
        try:
            e_pts_f = float(e_pts) if e_pts is not None and not _missing(e_pts) else None
        except (TypeError, ValueError):
            e_pts_f = None
        ds = rec.get("draft_score_base")
        try:
            ds_f = float(ds) if ds is not None and not _missing(ds) else None
        except (TypeError, ValueError):
            ds_f = None
        out.append(
            {
                "player_id": pid,
                "name": name,
                "name_norm": norm_name(name),
                "pos": pos,
                "team": rec.get("team") or rec.get("NFL_team"),
                "adp": adp_f,
                "e_points": e_pts_f,
                "e_ppg": rec.get("e_ppg"),
                "e_games": rec.get("e_games"),
                "draft_score": ds_f,
                "p_model": rec.get("p_model"),
                "flags": label_flags(rec, health),
                "forecast_identity": rec.get("production_forecast_identity") or INCUMBENT_IDENTITY,
            }
        )
    return out


def find_player(remaining: list[dict[str, Any]], token: str) -> dict[str, Any] | None:
    raw = str(token or "").strip()
    if not raw:
        return None
    n = norm_name(raw)
    for p in remaining:
        if str(p.get("player_id") or "") == raw:
            return p
    for p in remaining:
        if p.get("name_norm") == n:
            return p
    hits = [p for p in remaining if n and n in str(p.get("name_norm") or "")]
    if len(hits) == 1:
        return hits[0]
    return None


def _adp_key(p: dict[str, Any]) -> float:
    a = p.get("adp")
    return float(a) if a is not None else 10_000.0


def _value_key(p: dict[str, Any]) -> float:
    """Authorized identity: higher e_points is better. ADP is not the forecast."""
    v = p.get("e_points")
    if v is None:
        return -1e9
    return float(v)


def gone_before_next(
    player: dict[str, Any],
    remaining: list[dict[str, Any]],
    overall: int,
    slot: int,
    n_teams: int,
    n_rounds: int,
) -> bool:
    if player.get("adp") is None:
        return False
    gap = next_pick_gap(overall, slot, n_teams, n_rounds)
    n_taken = max(0, int(gap) - 1)
    if n_taken <= 0:
        return False
    pool = sorted([p for p in remaining if p.get("adp") is not None], key=_adp_key)
    for i, p in enumerate(pool, start=1):
        if p.get("player_id") and p.get("player_id") == player.get("player_id"):
            return i <= n_taken
        if p.get("name_norm") == player.get("name_norm") and p.get("pos") == player.get("pos"):
            return i <= n_taken
    return False


def scarcity(remaining: list[dict[str, Any]], n_teams: int) -> dict[str, Any]:
    """Remaining pool vs league starter demand. O(remaining)."""
    demand = {
        "QB": n_teams * STARTERS["QB"],
        "RB": n_teams * STARTERS["RB"] + n_teams * STARTERS["FLEX"] // 3,
        "WR": n_teams * STARTERS["WR"] + n_teams * STARTERS["FLEX"] // 3,
        "TE": n_teams * STARTERS["TE"] + n_teams * STARTERS["FLEX"] // 3,
        "K": n_teams * STARTERS["K"],
        "DEF": n_teams * STARTERS["DEF"],
    }
    counts: dict[str, int] = {k: 0 for k in demand}
    for p in remaining:
        pos = _canon_pos(p.get("pos"))
        if pos in counts:
            counts[pos] += 1
    out = {}
    for pos, need in demand.items():
        have = counts.get(pos, 0)
        out[pos] = {"remaining": have, "starter_demand": need, "surplus": have - need}
    return out


@dataclass
class DraftSession:
    remaining: list[dict[str, Any]]
    taken: list[dict[str, Any]] = field(default_factory=list)
    rosters: dict[int, dict[str, int]] = field(default_factory=dict)
    overall: int = 1
    user_slot: int = 1
    n_teams: int = SIX_TEAM_26_TEAMS
    n_rounds: int = SIX_TEAM_26_ROUNDS
    display_only: bool = False
    pick_eligible: bool = False
    forecast_identity: str = INCUMBENT_IDENTITY
    board_path: str = ""
    warnings: list[str] = field(default_factory=list)
    health: dict[str, Any] = field(default_factory=dict)
    disclosure: str = ""
    _index: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.rosters:
            self.rosters = {s: empty_six_roster() for s in range(1, self.n_teams + 1)}
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        self._index = {}
        for p in self.remaining:
            pid = str(p.get("player_id") or "")
            if pid:
                self._index[pid] = p
            nn = str(p.get("name_norm") or "")
            if nn:
                self._index[nn] = p

    @property
    def round_num(self) -> int:
        return max(1, (int(self.overall) - 1) // int(self.n_teams) + 1)

    def on_the_clock_slot(self) -> int:
        rnd = self.round_num
        pick_in_round = (int(self.overall) - 1) % int(self.n_teams)
        if rnd % 2 == 1:
            return pick_in_round + 1
        return int(self.n_teams) - pick_in_round

    def apply_pick(self, token: str, *, team_slot: int | None = None) -> dict[str, Any]:
        """O(remaining) removal after each pick. Does not rescan a rebuilt board."""
        player = find_player(self.remaining, token)
        if player is None:
            raise ValueError(f"player not in remaining pool: {token!r}")
        slot = int(team_slot) if team_slot is not None else self.on_the_clock_slot()
        pid = str(player.get("player_id") or "")
        self.remaining = [
            p
            for p in self.remaining
            if not (
                (pid and str(p.get("player_id") or "") == pid)
                or (not pid and p.get("name_norm") == player.get("name_norm"))
            )
        ]
        self.rosters[slot] = add_to_six_roster(self.rosters.get(slot) or empty_six_roster(), str(player.get("pos")))
        rec = {
            "overall": int(self.overall),
            "round": int(self.round_num),
            "team_slot": slot,
            "player_id": pid,
            "name": player.get("name"),
            "pos": player.get("pos"),
            "adp": player.get("adp"),
            "e_points": player.get("e_points"),
        }
        self.taken.append(rec)
        self.overall += 1
        self._rebuild_index()
        return rec

    def recommend(self, *, user_slot: int | None = None, k_alt: int = 3) -> dict[str, Any]:
        slot = int(user_slot or self.user_slot)
        roster = self.rosters.get(slot) or empty_six_roster()
        clock = self.on_the_clock_slot()
        mode = DISPLAY_ONLY_BANNER if (self.display_only or not self.pick_eligible) else "authorized_recommendation"
        scar = scarcity(self.remaining, self.n_teams)
        ranked = sorted(self.remaining, key=_value_key, reverse=True)
        scored: list[dict[str, Any]] = []
        for p in ranked:
            pos = _canon_pos(p.get("pos"))
            need = roster_need(roster, pos)
            gone = gone_before_next(p, self.remaining, self.overall, slot, self.n_teams, self.n_rounds)
            adp = p.get("adp")
            reach = bool(adp is not None and float(adp) > float(self.overall) + 6)
            wait_ok = bool(adp is not None and not gone and float(adp) > float(self.overall) + 3)
            reasons = []
            if need == "starter":
                reasons.append(f"fills {pos} starter hole")
            elif need == "flex":
                reasons.append("fills FLEX")
            else:
                reasons.append("bench / depth")
            if gone:
                reasons.append("ADP-greedy field likely takes before next pick")
            elif wait_ok:
                reasons.append("may fall to next pick (wait candidate)")
            if reach:
                reasons.append("reach vs ADP (navigation only; ADP is not the forecast)")
            sur = (scar.get(pos) or {}).get("surplus")
            if sur is not None and sur <= 0:
                reasons.append(f"{pos} scarce vs starter demand")
            score = float(p.get("e_points") or -1e9)
            if need == "starter":
                score += 25.0
            elif need == "flex":
                score += 12.0
            if gone and need in {"starter", "flex"}:
                score += 8.0
            scored.append(
                {
                    "player_id": p.get("player_id"),
                    "name": p.get("name"),
                    "pos": pos,
                    "adp": adp,
                    "e_points": p.get("e_points"),
                    "draft_score_nav": p.get("draft_score"),
                    "need": need,
                    "gone_before_next": gone,
                    "reach_vs_adp": reach,
                    "wait_ok": wait_ok,
                    "reasons": reasons,
                    "flags": list(p.get("flags") or []),
                    "sort": score,
                    "forecast_identity": self.forecast_identity,
                }
            )
        scored.sort(key=lambda x: float(x.get("sort") or 0), reverse=True)
        primary = scored[0] if scored else None
        alts = scored[1 : 1 + int(k_alt)]
        banner = None
        if self.display_only or not self.pick_eligible:
            banner = DISPLAY_ONLY_BANNER
        return {
            "mode": mode,
            "banner": banner,
            "pick_eligible": bool(self.pick_eligible) and not self.display_only,
            "forecast_identity": self.forecast_identity,
            "scoring_hash": scoring_hash(),
            "profile_id": SIX_TEAM_26_PROFILE_ID,
            "overall": int(self.overall),
            "round": int(self.round_num),
            "on_the_clock_slot": clock,
            "user_slot": slot,
            "user_on_clock": clock == slot,
            "roster": dict(roster),
            "scarcity": scar,
            "primary": primary,
            "alternatives": alts,
            "n_remaining": len(self.remaining),
            "n_taken": len(self.taken),
            "adp_is_navigation_not_forecast": True,
            "draftscore_is_navigation_not_forecast": True,
            "fse_numeric": False,
            "interval_status": "uncalibrated",
            "empty_injuries_not_health": True,
            "stale_depth_charts_not_2026_truth": True,
            "draftscore_title_advantage": "unproven_ci_includes_zero",
            "warnings": list(self.warnings),
        }


def load_authorized_board(
    board_path: Path,
    *,
    display_only: bool = False,
    n_teams: int = SIX_TEAM_26_TEAMS,
    now_utc: datetime | None = None,
    adp_aware: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any], str]:
    """Fail closed unless incumbent/approved, or labeled display-only."""
    assert_locked_scoring(where="six_team_draft")
    result = validate_pick_board_contract(
        board_path,
        now_utc=now_utc,
        adp_aware=adp_aware,
        n_teams=n_teams,
    )
    disclosure = format_validation_report(result, for_pick=not display_only)
    if result.ok:
        raw = pd.read_csv(board_path)
        board = apply_production_columns(raw, result.manifest or {})
        return board, result.manifest or {}, disclosure
    if display_only:
        raw = pd.read_csv(board_path)
        note = DISPLAY_ONLY_BANNER + "\n" + disclosure
        return raw, result.manifest or {}, note
    result.raise_if_blocked()
    raise BoardContractError("PICK BLOCKED")


def open_session(
    board_path: Path | str,
    *,
    user_slot: int = 1,
    display_only: bool = False,
    n_teams: int = SIX_TEAM_26_TEAMS,
    n_rounds: int = SIX_TEAM_26_ROUNDS,
    now_utc: datetime | None = None,
    adp_aware: bool = True,
    taken: list[str] | None = None,
) -> DraftSession:
    if int(n_teams) != SIX_TEAM_26_TEAMS or int(n_rounds) != SIX_TEAM_26_ROUNDS:
        raise ValueError(
            f"draft-live is the 6-team 26-round product (got league={n_teams} rounds={n_rounds}). "
            "Frozen 8-team 15-round pick stays on `ppr-engine pick`."
        )
    path = Path(board_path)
    board, man, disclosure = load_authorized_board(
        path,
        display_only=display_only,
        n_teams=n_teams,
        now_utc=now_utc,
        adp_aware=adp_aware,
    )
    health = inspect_data_health(n_teams=n_teams, now=now_utc)
    identity = str((man or {}).get("forecast_identity") or INCUMBENT_IDENTITY)
    eligible = bool((man or {}).get("pick_eligible")) and not display_only
    if identity != INCUMBENT_IDENTITY and not display_only and not eligible:
        raise BoardContractError(
            f"PICK BLOCKED: forecast identity {identity!r} is not the authorized incumbent "
            f"{INCUMBENT_IDENTITY}."
        )
    players = players_from_board(board, health)
    sess = DraftSession(
        remaining=players,
        user_slot=int(user_slot),
        n_teams=int(n_teams),
        n_rounds=int(n_rounds),
        display_only=bool(display_only) or not eligible,
        pick_eligible=eligible,
        forecast_identity=identity if eligible else str(identity or "unauthorized"),
        board_path=str(path),
        warnings=list((man or {}).get("warnings") or []),
        health=health,
        disclosure=disclosure,
    )
    for tok in taken or []:
        sess.apply_pick(tok)
    return sess


def format_recommendation(rec: dict[str, Any]) -> str:
    lines = []
    if rec.get("banner"):
        lines.append(str(rec["banner"]))
    lines.append(
        f"Round {rec.get('round')} overall {rec.get('overall')} | on clock slot {rec.get('on_the_clock_slot')} "
        f"| user slot {rec.get('user_slot')} | remaining {rec.get('n_remaining')}"
    )
    lines.append(
        f"Identity: {rec.get('forecast_identity')} | pick_eligible={rec.get('pick_eligible')} | "
        f"scoring {rec.get('scoring_hash')}"
    )
    lines.append("ADP and DraftScore are navigation context, not the forecast.")
    prim = rec.get("primary") or {}
    if prim:
        lines.append(
            f"PRIMARY: {prim.get('name')} ({prim.get('pos')}) ADP={prim.get('adp')} "
            f"e_points={prim.get('e_points')} need={prim.get('need')}"
        )
        lines.append("  reasons: " + "; ".join(prim.get("reasons") or []))
        flags = prim.get("flags") or []
        if flags:
            lines.append("  flags: " + "; ".join(flags))
    else:
        lines.append("PRIMARY: (empty pool)")
    for alt in rec.get("alternatives") or []:
        lines.append(
            f"ALT: {alt.get('name')} ({alt.get('pos')}) ADP={alt.get('adp')} "
            f"e_points={alt.get('e_points')} — " + "; ".join(alt.get("reasons") or [])
        )
    lines.append(f"Roster: {json.dumps(rec.get('roster') or {})}")
    return "\n".join(lines)


def write_html_snapshot(sess: DraftSession, rec: dict[str, Any], path: Path | None = None) -> Path:
    ensure_dirs()
    path = path or (OUTPUT_DIR / "six_team_draft_live.html")
    prim = rec.get("primary") or {}
    banner = rec.get("banner") or ("Authorized session" if rec.get("pick_eligible") else DISPLAY_ONLY_BANNER)
    taken_rows = "".join(
        f"<tr><td>{t.get('overall')}</td><td>{t.get('round')}</td><td>{t.get('team_slot')}</td>"
        f"<td>{t.get('name')}</td><td>{t.get('pos')}</td></tr>"
        for t in sess.taken[-40:]
    )
    alt_rows = "".join(
        f"<tr><td>{a.get('name')}</td><td>{a.get('pos')}</td><td>{a.get('adp')}</td>"
        f"<td>{a.get('e_points')}</td><td>{'; '.join(a.get('reasons') or [])}</td></tr>"
        for a in rec.get("alternatives") or []
    )
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>6-team 26-round draft live</title>
<style>
body {{ font-family: ui-sans-serif, system-ui, sans-serif; margin: 24px; color: #111; }}
.banner {{ padding: 12px; border: 1px solid #333; margin-bottom: 16px; }}
table {{ border-collapse: collapse; width: 100%; margin-top: 12px; }}
td, th {{ border-bottom: 1px solid #ddd; text-align: left; padding: 6px 8px; font-size: 14px; }}
.meta {{ color: #444; font-size: 13px; }}
</style></head><body>
<div class="banner"><strong>{banner}</strong></div>
<p class="meta">{SIX_TEAM_26_PROFILE_ID} · identity {rec.get('forecast_identity')} ·
scoring {rec.get('scoring_hash')} · ADP/DraftScore = navigation only ·
empty injuries ≠ health · stale DC ≠ 2026 · intervals uncalibrated ·
title CI includes 0</p>
<p>Round {rec.get('round')} overall {rec.get('overall')} · remaining {rec.get('n_remaining')}</p>
<h2>Primary</h2>
<p>{prim.get('name')} ({prim.get('pos')}) ADP={prim.get('adp')} e_points={prim.get('e_points')}</p>
<p>{'; '.join(prim.get('reasons') or [])}</p>
<h2>Alternatives</h2>
<table><tr><th>Name</th><th>Pos</th><th>ADP</th><th>e_points</th><th>Why</th></tr>{alt_rows}</table>
<h2>Recent taken</h2>
<table><tr><th>Overall</th><th>Round</th><th>Team</th><th>Name</th><th>Pos</th></tr>{taken_rows}</table>
</body></html>
"""
    path.write_text(html)
    return path


def run_draft_live(
    *,
    board_path: Path | str,
    league: int = SIX_TEAM_26_TEAMS,
    rounds: int = SIX_TEAM_26_ROUNDS,
    slot: int = 1,
    taken: str | None = None,
    display_only: bool = False,
    html: bool = False,
    adp_aware: bool = True,
) -> dict[str, Any]:
    ensure_dirs()
    tokens = [t.strip() for t in str(taken or "").split(",") if t.strip()]
    sess = open_session(
        board_path,
        user_slot=slot,
        display_only=display_only,
        n_teams=league,
        n_rounds=rounds,
        adp_aware=adp_aware,
        taken=tokens,
    )
    rec = sess.recommend(user_slot=slot)
    text = format_recommendation(rec)
    print(sess.disclosure)
    print(text)
    if html:
        hp = write_html_snapshot(sess, rec)
        print(f"wrote {hp}")
    snap = {
        "profile": profile(),
        "bench": SIX_TEAM_26_BENCH,
        "recommendation": rec,
        "taken": sess.taken,
        "n_remaining": len(sess.remaining),
        "display_only": sess.display_only,
        "pick_eligible": sess.pick_eligible,
    }
    (OUTPUT_DIR / "six_team_draft_live_snapshot.json").write_text(json.dumps(snap, indent=2, default=str) + "\n")
    return snap


CLI_USAGE = """uv run ppr-engine draft-live --league 6 --rounds 26 --slot 1 --board PATH
  [--taken "Name1,Name2"] [--display-only] [--html]

Recommendations use the authorized forecast identity (prior_ppg_x_bins) only.
Unauthorized boards fail closed unless --display-only, which is labeled
DISPLAY-ONLY — NOT A VALIDATED PICK.

6-team 26-round roster: 2QB, 3RB, 3WR, 2TE, 3FLEX, 2K, 1DEF, 10 bench.
Does not change the frozen 8-team 15-round pick command (`ppr-engine pick`).
ADP 72h policy is not bypassed. --allow-stale is not accepted.
"""
