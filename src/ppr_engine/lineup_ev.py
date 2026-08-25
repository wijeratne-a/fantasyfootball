"""Bye-aware weekly starting-lineup EV and a fast VORP pick approximation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ppr_engine.config import (
    BYE_CLUSTER_PENALTY,
    DRAFT_ROUNDS,
    DYNAMIC_VORP_BLEND,
    LEAGUE_TEAMS,
    LINEUP_WEEKS,
    MIN_GAMES,
    ROSTER,
    SKILL_POSITIONS,
    USE_DYNAMIC_VORP,
    VORP_MIX,
    VORP_MIX_EARLY,
    VORP_MIX_LATE,
)
from ppr_engine.league import nfl_games_in_season, replacement_ranks


def team_bye_table(schedules: pd.DataFrame) -> pd.DataFrame:
    """One bye week per team-season from the nflverse schedule (weeks with no REG game)."""
    if schedules is None or schedules.empty:
        return pd.DataFrame(columns=["season", "team", "bye"])
    s = schedules.copy()
    gt = s["game_type"].astype(str).str.upper() if "game_type" in s.columns else pd.Series("REG", index=s.index)
    s = s[gt.isin(["REG", "REGULAR", "NAN", ""]) | gt.isna()]
    if s.empty or "week" not in s.columns:
        return pd.DataFrame(columns=["season", "team", "bye"])
    parts = []
    for side in ("home_team", "away_team"):
        if side not in s.columns:
            continue
        parts.append(s[["season", "week", side]].rename(columns={side: "team"}))
    if not parts:
        return pd.DataFrame(columns=["season", "team", "bye"])
    played = pd.concat(parts, ignore_index=True).dropna(subset=["team"])
    played["season"] = pd.to_numeric(played["season"], errors="coerce")
    played["week"] = pd.to_numeric(played["week"], errors="coerce")
    rows = []
    for (season, team), g in played.groupby(["season", "team"]):
        if pd.isna(season):
            continue
        n = nfl_games_in_season(int(season))
        have = set(int(w) for w in g["week"].dropna() if 1 <= w <= n + 1)
        missing = [w for w in range(1, n + 1) if w not in have]
        bye = int(missing[0]) if missing else np.nan
        rows.append({"season": int(season), "team": team, "bye": bye})
    return pd.DataFrame(rows)


def replacement_ppg(hist: pd.DataFrame, n_teams: int) -> dict[str, float]:
    """Mean PPG of the replacement-rank player (ADP positional rank) by position."""
    ranks = replacement_ranks(n_teams)
    out = {"QB": 16.0, "RB": 10.0, "WR": 11.0, "TE": 8.0}
    if hist is None or hist.empty or "ppg" not in hist.columns:
        return out
    h = hist[hist["pos"].isin(SKILL_POSITIONS)].copy()
    if "adp_pos_rank" not in h.columns and "adp" in h.columns:
        from ppr_engine.market import adp_pos_rank

        h["adp_pos_rank"] = adp_pos_rank(h)
    for pos, repl in ranks.items():
        g = h[h["pos"] == pos]
        if g.empty:
            continue
        ppg = pd.to_numeric(g["ppg"], errors="coerce")
        if "adp_pos_rank" in g.columns:
            r = pd.to_numeric(g["adp_pos_rank"], errors="coerce")
            band = g[(r >= repl - 2) & (r <= repl + 2)]
            x = pd.to_numeric(band["ppg"], errors="coerce") if not band.empty else ppg
        else:
            x = ppg
        x = x[x.notna()]
        if len(x):
            out[pos] = float(x.median())
    return out


def _bye(p: dict) -> int | None:
    b = p.get("bye")
    if b is None or (isinstance(b, float) and not np.isfinite(b)):
        return None
    try:
        v = int(float(b))
    except (TypeError, ValueError):
        return None
    return v if 1 <= v <= 18 else None


def _exp_pts(p: dict) -> float:
    for k in ("exp_ppg", "e_ppg", "ppg", "ppg_prior"):
        v = p.get(k)
        if v is not None and np.isfinite(v):
            return float(v)
    return 0.0


def vorp_mix_for_round(round_num: int | None) -> float:
    if round_num is None:
        return VORP_MIX
    if round_num <= 6:
        return VORP_MIX_EARLY
    return VORP_MIX_LATE


def best_lineup_points(players: list[dict], week: int) -> float:
    """Best 1QB / 2RB / 2WR / 1TE / 2FLEX (RB/WR/TE) among non-bye players."""
    avail = []
    for p in players:
        bye = _bye(p)
        if bye is not None and bye == week:
            continue
        avail.append((str(p.get("pos") or ""), _exp_pts(p)))
    qbs = sorted([x[1] for x in avail if x[0] == "QB"], reverse=True)
    rbs = sorted([x[1] for x in avail if x[0] == "RB"], reverse=True)
    wrs = sorted([x[1] for x in avail if x[0] == "WR"], reverse=True)
    tes = sorted([x[1] for x in avail if x[0] == "TE"], reverse=True)
    total = 0.0
    if qbs:
        total += qbs[0]
        qbs = qbs[1:]
    total += sum(rbs[: ROSTER["RB"]])
    rbs = rbs[ROSTER["RB"] :]
    total += sum(wrs[: ROSTER["WR"]])
    wrs = wrs[ROSTER["WR"] :]
    if tes:
        total += tes[0]
        tes = tes[1:]
    flex = sorted(rbs + wrs + tes, reverse=True)
    total += sum(flex[: ROSTER["FLEX"]])
    return float(total)


def weekly_starter_ev(players: list[dict], n_weeks: int = LINEUP_WEEKS) -> float:
    """Mean weekly starting-lineup expected points, bye-aware.

    Uses each player's season expected (or realized) PPG on non-bye weeks.
    Missing bye → treated as no-bye (available every week).
    """
    if not players:
        return 0.0
    weeks = max(1, int(n_weeks))
    return float(np.mean([best_lineup_points(players, w) for w in range(1, weeks + 1)]))


def vorp(player: dict, repl: dict[str, float]) -> float:
    pos = str(player.get("pos") or "")
    return _exp_pts(player) - float(repl.get(pos, 8.0))


def next_pick_gap(
    overall: int,
    slot: int,
    n_teams: int = LEAGUE_TEAMS,
    n_rounds: int = DRAFT_ROUNDS,
) -> int:
    """Picks until this snake slot selects again (including this pick as distance 0)."""
    pick = 1
    slot = int(slot)
    n = int(n_teams)
    for rnd in range(1, int(n_rounds) + 1):
        order = range(1, n + 1) if rnd % 2 == 1 else range(n, 0, -1)
        for s in order:
            if pick > int(overall) and s == slot:
                return pick - int(overall)
            pick += 1
    return max(1, n)


def dynamic_vorp(
    player: dict,
    remaining: list[dict],
    overall: int,
    slot: int,
    n_teams: int = LEAGUE_TEAMS,
    n_rounds: int = DRAFT_ROUNDS,
) -> float:
    """E[starter value_i] − E[best same-pos leftover after ADP-greedy opponents to next pick]."""
    gap = next_pick_gap(overall, slot, n_teams, n_rounds)
    pid = player.get("player_id")
    pname = player.get("name")
    ppos = str(player.get("pos") or "")
    others = []
    for p in remaining:
        if pid is not None and str(pid) not in ("", "nan", "None"):
            if str(p.get("player_id")) == str(pid):
                continue
        elif p.get("name") == pname and str(p.get("pos") or "") == ppos:
            continue
        others.append(p)
    n_taken = max(0, int(gap) - 1)
    by_adp = sorted([p for p in others if p.get("adp") is not None], key=lambda x: x["adp"])
    leftover = by_adp[n_taken:]
    same = [p for p in leftover if str(p.get("pos") or "") == ppos]
    pool = same if same else leftover
    if not pool:
        return _exp_pts(player)
    best_repl = max(_exp_pts(p) for p in pool)
    return _exp_pts(player) - float(best_repl)


def slot_need_mult(pos: str, roster: dict[str, int]) -> float:
    """1.0 if this pick fills a starter or FLEX hole, else a small bench residual."""
    pos = str(pos)
    if pos == "QB":
        return 1.0 if roster.get("QB", 0) < ROSTER["QB"] else 0.12
    if pos == "TE":
        if roster.get("TE", 0) < ROSTER["TE"]:
            return 1.0
        if roster.get("FLEX", 0) < ROSTER["FLEX"]:
            return 0.55
        return 0.12
    if pos == "RB":
        if roster.get("RB", 0) < ROSTER["RB"]:
            return 1.0
        if roster.get("FLEX", 0) < ROSTER["FLEX"]:
            return 0.70
        return 0.15
    if pos == "WR":
        if roster.get("WR", 0) < ROSTER["WR"]:
            return 1.0
        if roster.get("FLEX", 0) < ROSTER["FLEX"]:
            return 0.90  # PPR FLEX is WR-heavy
        return 0.18
    return 0.1


def bye_cluster_penalty(player: dict, drafted: list[dict], roster: dict[str, int]) -> float:
    """Penalty when this bye already sits on 2+ drafted starters at the same position."""
    bye = _bye(player)
    if bye is None:
        return 0.0
    pos = str(player.get("pos") or "")
    same = [p for p in drafted if str(p.get("pos") or "") == pos and _bye(p) == bye]
    if len(same) < 2:
        return 0.0
    return float(BYE_CLUSTER_PENALTY)


def pick_objective(
    draft_score: float,
    player: dict,
    roster: dict[str, int],
    drafted: list[dict],
    repl: dict[str, float],
    *,
    round_num: int | None = None,
    remaining: list[dict] | None = None,
    overall_pick: int | None = None,
    slot: int | None = None,
    n_teams: int = LEAGUE_TEAMS,
    use_dynamic_vorp: bool | None = None,
    dynamic_blend: float | None = None,
) -> float:
    """DraftScore plus remaining-slot × VORP, minus a bye-cluster haircut.

    VORP is a blend of static ADP-rank replacement and next-pick leftover
    (ADP-greedy opponents) when `remaining` and pick coordinates are passed.
    Full per-pick 17-week lineup search is skipped.
    """
    v_static = vorp(player, repl)
    use_dyn = USE_DYNAMIC_VORP if use_dynamic_vorp is None else bool(use_dynamic_vorp)
    blend = DYNAMIC_VORP_BLEND if dynamic_blend is None else float(dynamic_blend)
    if (
        use_dyn
        and remaining is not None
        and overall_pick is not None
        and slot is not None
        and blend > 0
    ):
        v_dyn = dynamic_vorp(player, remaining, int(overall_pick), int(slot), n_teams)
        v = (1.0 - blend) * v_static + blend * v_dyn
    else:
        v = v_static
        v_dyn = None
    player["_vorp_static"] = v_static
    player["_vorp_dyn"] = v_dyn
    player["_vorp"] = v
    need = slot_need_mult(player.get("pos") or "", roster)
    cluster = bye_cluster_penalty(player, drafted, roster)
    mix = vorp_mix_for_round(round_num)
    return float(draft_score + mix * v * need - cluster * max(v, 0.0))


def realized_starter_ev(picks: list[dict[str, Any]], n_weeks: int = LINEUP_WEEKS) -> float:
    """Backtest outcome: weekly EV using realized PPG on non-bye weeks."""
    players = []
    for p in picks:
        games = p.get("games") or 0.0
        ppg = p.get("ppg") or 0.0
        if games < MIN_GAMES:
            exp = float(ppg) * 0.5 if ppg else 0.0
        else:
            exp = float(ppg)
        players.append(
            {
                "pos": p.get("pos"),
                "bye": p.get("bye"),
                "exp_ppg": exp,
                "ppg": ppg,
            }
        )
    return weekly_starter_ev(players, n_weeks=n_weeks)
