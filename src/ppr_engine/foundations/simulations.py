"""Independent draft simulation engine (research / decision-support).

Not the live 6-team UI. Does not import pick_dispatch, draft_score, or six_team_draft.
Scoring lock name ppr_8team_v1 is a documentation fact for this 6-team product —
the hash is unchanged. Uncalibrated P10/P90 are never used as outcome draws.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ppr_engine.foundations._paths import LEAGUE_6_26_YAML
from ppr_engine.foundations._yaml import load_simple_yaml
from ppr_engine.foundations.provenance import envelope, sha256_frame

AUTHORIZED_IDENTITIES = frozenset({"prior_ppg_x_bins"})
REJECTED_IDENTITIES = frozenset({"ridge_x_bins", "legacy", "legacy_unverified", "legacy_board"})
ADP_BLOCK_HOURS = 72.0
FSE_NUMERIC_COLUMNS = frozenset({"fse_e_ppg", "fse_e_games", "fse_e_points", "fse_delta"})
UNCERTAINTY_COLUMNS = frozenset({"p10", "p90", "e_ppg_p10", "e_ppg_p90", "season_ppr_p10", "season_ppr_p90"})
SCORING_LOCK_ID = "ppr_8team_v1"
SCORING_LOCK_HASH = "dae0e05e986e5fe0"

OPPONENT_POLICIES = (
    "adp_with_roster_need",
    "value_with_roster_need",
    "mixed_field",
    "historical_replay_fixture",
)


class SimulationRejected(ValueError):
    pass


def load_league_config(path: Path | None = None) -> dict[str, Any]:
    p = path or LEAGUE_6_26_YAML
    if not p.exists():
        raise FileNotFoundError(f"missing league config {p}")
    cfg = load_simple_yaml(p)
    if int(cfg["n_teams"]) != 6 or int(cfg["n_rounds"]) != 26:
        raise SimulationRejected("foundations sim expects 6 teams / 26 rounds in this config")
    cfg["scoring_lock_name_vs_league_note"] = (
        f"Scoring lock id is {cfg.get('scoring_lock_id', SCORING_LOCK_ID)} "
        "(historical name) even though this product is 6-team; hash is not changed."
    )
    return cfg


def starter_slots(cfg: dict[str, Any]) -> dict[str, int]:
    return dict(cfg["starters"])


def snake_picks(n_teams: int, n_rounds: int) -> list[tuple[int, int, int]]:
    out = []
    overall = 1
    for rnd in range(1, n_rounds + 1):
        order = range(1, n_teams + 1) if rnd % 2 == 1 else range(n_teams, 0, -1)
        for slot in order:
            out.append((rnd, overall, slot))
            overall += 1
    return out


def empty_roster(cfg: dict[str, Any]) -> dict[str, list[str]]:
    slots = starter_slots(cfg)
    keys = list(slots) + ["BENCH"]
    return {k: [] for k in keys}


def _pos(player: dict[str, Any]) -> str:
    return str(player.get("pos") or player.get("position") or "").upper()


def roster_need_positions(roster: dict[str, list[str]], cfg: dict[str, Any]) -> list[str]:
    slots = starter_slots(cfg)
    flex = set(cfg.get("flex_positions") or ["RB", "WR", "TE"])
    needs = []
    for pos, n in slots.items():
        if pos == "FLEX":
            continue
        if len(roster.get(pos, [])) < int(n):
            needs.append(pos)
    flex_filled = len(roster.get("FLEX", []))
    if flex_filled < int(slots.get("FLEX", 0)):
        needs.extend(sorted(flex))
    if not needs:
        needs = ["QB", "RB", "WR", "TE", "K", "DEF"]
    return needs


def add_player(roster: dict[str, list[str]], player: dict[str, Any], cfg: dict[str, Any]) -> dict[str, list[str]]:
    pos = _pos(player)
    pid = str(player.get("player_id") or player.get("name"))
    slots = starter_slots(cfg)
    flex = set(cfg.get("flex_positions") or ["RB", "WR", "TE"])
    if pos in slots and len(roster.get(pos, [])) < int(slots[pos]):
        roster[pos].append(pid)
        return roster
    if pos in flex and len(roster.get("FLEX", [])) < int(slots.get("FLEX", 0)):
        roster["FLEX"].append(pid)
        return roster
    roster.setdefault("BENCH", []).append(pid)
    return roster


def lineup_points(players: list[dict[str, Any]], cfg: dict[str, Any], *, value_key: str = "fixture_value") -> float:
    """Best starting lineup using point estimates only — never P10/P90."""
    slots = starter_slots(cfg)
    flex = set(cfg.get("flex_positions") or ["RB", "WR", "TE"])
    remaining = sorted(players, key=lambda p: -float(p.get(value_key) or 0.0))
    used: set[int] = set()
    total = 0.0
    for pos, n in slots.items():
        if pos == "FLEX":
            continue
        take = 0
        for i, p in enumerate(remaining):
            if i in used:
                continue
            if _pos(p) == pos:
                total += float(p.get(value_key) or 0.0)
                used.add(i)
                take += 1
                if take >= int(n):
                    break
    # FLEX from leftover RB/WR/TE
    take = 0
    need = int(slots.get("FLEX", 0))
    for i, p in enumerate(remaining):
        if i in used or _pos(p) not in flex:
            continue
        total += float(p.get(value_key) or 0.0)
        used.add(i)
        take += 1
        if take >= need:
            break
    return total


def _value(p: dict[str, Any]) -> float:
    for k in ("fixture_value", "e_points_authorized", "season_ppr_hat"):
        if k in p and p[k] is not None and k not in UNCERTAINTY_COLUMNS:
            try:
                return float(p[k])
            except (TypeError, ValueError):
                continue
    return 0.0


def _adp(p: dict[str, Any]) -> float:
    try:
        return float(p.get("adp") if p.get("adp") is not None else 9999)
    except (TypeError, ValueError):
        return 9999.0


def pick_from_policy(
    available: list[dict[str, Any]],
    roster: dict[str, list[str]],
    cfg: dict[str, Any],
    policy: str,
    *,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    if not available:
        raise SimulationRejected("no players remaining")
    needs = set(roster_need_positions(roster, cfg))
    pool = [p for p in available if _pos(p) in needs] or list(available)
    if policy == "adp_with_roster_need":
        return min(pool, key=_adp)
    if policy == "value_with_roster_need":
        return max(pool, key=_value)
    if policy == "mixed_field":
        rng = rng or np.random.default_rng(0)
        return pick_from_policy(
            available,
            roster,
            cfg,
            "adp_with_roster_need" if rng.random() < 0.5 else "value_with_roster_need",
            rng=rng,
        )
    raise SimulationRejected(f"unknown policy {policy}")


def strip_fse_numeric(players: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """FSE labels may display; numeric FSE fields must not perturb ranking."""
    labels = []
    out = []
    for p in players:
        q = dict(p)
        for col in FSE_NUMERIC_COLUMNS:
            if col in q:
                labels.append(str(q.get("fse_label") or col))
                q.pop(col)
        # Keep display label only.
        if "fse_label" in q:
            labels.append(str(q["fse_label"]))
        out.append(q)
    return out, labels


def assert_board_authorized(meta: dict[str, Any], *, fixture_only: bool) -> None:
    ident = str(meta.get("forecast_identity") or meta.get("identity") or "")
    if fixture_only:
        if ident and ident in REJECTED_IDENTITIES:
            # Fixture mode may still run but recommended strategy is labeled not-authorized.
            return
        return
    if ident in REJECTED_IDENTITIES or ident not in AUTHORIZED_IDENTITIES:
        raise SimulationRejected(
            f"unauthorized/ridge/legacy board identity {ident!r} rejected for recommended strategy"
        )


def adp_freshness(fetched_at: str | datetime | None, *, as_of: datetime, block_hours: float = ADP_BLOCK_HOURS) -> dict[str, Any]:
    if fetched_at is None or str(fetched_at).strip() == "":
        return {"status": "missing", "block": True, "age_hours": None, "label": "ADP missing"}
    ts = pd.Timestamp(fetched_at)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    now = as_of if as_of.tzinfo else as_of.replace(tzinfo=timezone.utc)
    age = (now - ts.to_pydatetime()).total_seconds() / 3600.0
    block = age > float(block_hours)
    return {
        "status": "stale_over_72h" if block else "fresh",
        "block": block,
        "age_hours": age,
        "label": "ADP stale" if block else "ADP fresh",
    }


@dataclass
class SimResult:
    standings: pd.DataFrame
    picks: pd.DataFrame
    latency_ms: float
    policy: str
    n_sims: int
    seed: int
    fse_labels: list[str] = field(default_factory=list)
    adp: dict[str, Any] = field(default_factory=dict)
    recommended_strategy_allowed: bool = True
    notes: list[str] = field(default_factory=list)


def simulate_draft(
    players: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    our_slot: int = 1,
    policy_field: str = "adp_with_roster_need",
    our_policy: str = "value_with_roster_need",
    n_sims: int = 20,
    seed: int = 2026,
    board_meta: dict[str, Any] | None = None,
    fixture_only: bool = False,
    adp_fetched_at: str | None = None,
    as_of: datetime | None = None,
    replay: list[dict[str, Any]] | None = None,
) -> SimResult:
    as_of = as_of or datetime.now(timezone.utc)
    meta = board_meta or {}
    if fixture_only:
        meta = {**meta, "forecast_identity": meta.get("forecast_identity") or "simulation_fixture_only"}
    assert_board_authorized(meta, fixture_only=fixture_only)
    if any(c in (players[0] if players else {}) for c in UNCERTAINTY_COLUMNS):
        # Present is fine; we must not sample them.
        pass
    cleaned, fse_labels = strip_fse_numeric(players)
    adp_state = adp_freshness(adp_fetched_at, as_of=as_of)
    notes = [
        cfg.get("scoring_lock_name_vs_league_note") or "",
        "Uncalibrated P10/P90 are not used as outcome distributions.",
        "FSE labels display-only; numeric FSE fields stripped.",
    ]
    recommended = True
    ident = str(meta.get("forecast_identity") or "")
    if fixture_only:
        notes.append("mode=simulation_fixture_only")
        if ident in REJECTED_IDENTITIES:
            recommended = False
            notes.append("fixture_only on unauthorized identity: strategy labeled not-authorized")
    if adp_state["block"] and not fixture_only:
        raise SimulationRejected(f"ADP stale/missing ({adp_state['label']}); recommended strategy blocked")
    if adp_state["block"] and fixture_only:
        notes.append("ADP stale labeled; fixture_only continues")
        recommended = False

    n_teams = int(cfg["n_teams"])
    n_rounds = int(cfg["n_rounds"])
    order = snake_picks(n_teams, n_rounds)
    rng = np.random.default_rng(int(seed))
    t0 = time.perf_counter()
    records = []
    pick_rows = []
    if policy_field == "historical_replay_fixture":
        if not replay:
            raise SimulationRejected("historical_replay_fixture requires replay picks")
        n_sims = 1
        rosters = [empty_roster(cfg) for _ in range(n_teams)]
        by_id = {str(p.get("player_id") or p.get("name")): p for p in cleaned}
        for i, rp in enumerate(replay):
            slot = int(rp.get("slot") or ((i % n_teams) + 1))
            pid = str(rp["player_id"])
            pl = by_id.get(pid)
            if pl is None:
                continue
            add_player(rosters[slot - 1], pl, cfg)
            pick_rows.append({"sim": 0, "overall": i + 1, "slot": slot, "player_id": pid, "pos": _pos(pl)})
        for slot_i, ros in enumerate(rosters, start=1):
            owned = sum(ros.values(), [])
            owned_players = [p for p in cleaned if str(p.get("player_id") or p.get("name")) in owned]
            records.append(
                {"sim": 0, "slot": slot_i, "lineup_points": lineup_points(owned_players, cfg), "n_players": len(owned)}
            )
    else:
        for sim in range(int(n_sims)):
            available = list(cleaned)
            rosters = [empty_roster(cfg) for _ in range(n_teams)]
            for rnd, overall, slot in order:
                if not available:
                    break
                ros = rosters[slot - 1]
                pol = our_policy if slot == int(our_slot) else policy_field
                chosen = pick_from_policy(available, ros, cfg, pol, rng=rng)
                available = [
                    p
                    for p in available
                    if str(p.get("player_id") or p.get("name"))
                    != str(chosen.get("player_id") or chosen.get("name"))
                ]
                add_player(ros, chosen, cfg)
                pick_rows.append(
                    {
                        "sim": sim,
                        "round": rnd,
                        "overall": overall,
                        "slot": slot,
                        "player_id": str(chosen.get("player_id") or chosen.get("name")),
                        "pos": _pos(chosen),
                        "policy": pol,
                    }
                )
            for slot_i, ros in enumerate(rosters, start=1):
                owned = sum(ros.values(), [])
                owned_players = [p for p in cleaned if str(p.get("player_id") or p.get("name")) in owned]
                records.append(
                    {
                        "sim": sim,
                        "slot": slot_i,
                        "lineup_points": lineup_points(owned_players, cfg),
                        "n_players": len(owned),
                    }
                )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    standings = pd.DataFrame(records)
    picks = pd.DataFrame(pick_rows)
    return SimResult(
        standings=standings,
        picks=picks,
        latency_ms=float(latency_ms),
        policy=policy_field,
        n_sims=int(n_sims),
        seed=int(seed),
        fse_labels=sorted(set(fse_labels)),
        adp=adp_state,
        recommended_strategy_allowed=recommended,
        notes=[n for n in notes if n],
    )


def simulate_summary(result: SimResult) -> dict[str, Any]:
    st = result.standings
    by_slot = (
        st.groupby("slot")["lineup_points"].mean().reset_index() if not st.empty else pd.DataFrame()
    )
    return {
        "n_sims": result.n_sims,
        "seed": result.seed,
        "policy": result.policy,
        "latency_ms": result.latency_ms,
        "mean_lineup_by_slot": by_slot.to_dict(orient="records"),
        "recommended_strategy_allowed": result.recommended_strategy_allowed,
        "adp": result.adp,
        "fse_numeric_perturbation": False,
        "used_p10_p90_as_outcomes": False,
        "research_only": True,
        "production_consumers": [],
        "notes": result.notes,
    }


def build_simulation(
    players: list[dict[str, Any]] | None = None,
    *,
    config_path: Path | None = None,
    fixture_only: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    cfg = load_league_config(config_path)
    if players is None:
        players = []
        fixture_only = True
    result = simulate_draft(players, cfg, fixture_only=fixture_only, **kwargs) if players else SimResult(
        standings=pd.DataFrame(),
        picks=pd.DataFrame(),
        latency_ms=0.0,
        policy=str(kwargs.get("policy_field") or "adp_with_roster_need"),
        n_sims=0,
        seed=int(kwargs.get("seed") or 0),
        notes=["no player pool"],
    )
    man = envelope(
        "draft_simulation_engine",
        sha256=sha256_frame(result.standings),
        pit_status="fixture_only" if fixture_only else "pit_valid",
        row_count=len(result.picks),
        extra=simulate_summary(result),
    )
    return {"config": cfg, "result": result, "summary": simulate_summary(result), "manifest": man}
