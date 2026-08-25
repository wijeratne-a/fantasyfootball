"""Stochastic and style-based opponent pickers. ADP-greedy remains the baseline."""

from __future__ import annotations

from typing import Any

import numpy as np

from ppr_engine.config import OPPONENT_TAU, ROSTER, SKILL_POSITIONS

HUMAN_STYLES: list[dict[str, Any]] = [
    {"name": "hero_rb", "RB": 1.35, "WR": 0.82, "QB": 0.90, "TE": 0.90, "tau_mult": 1.0},
    {"name": "zero_rb", "RB": 0.72, "WR": 1.38, "QB": 1.00, "TE": 1.10, "tau_mult": 1.1},
    {"name": "early_qb", "QB": 1.55, "RB": 1.00, "WR": 0.95, "TE": 0.90, "tau_mult": 1.0},
    {"name": "te_premium", "TE": 1.50, "WR": 1.00, "RB": 0.92, "QB": 0.90, "tau_mult": 1.0},
    {"name": "balanced", "QB": 1.00, "RB": 1.00, "WR": 1.00, "TE": 1.00, "tau_mult": 1.0},
    {"name": "reachy", "QB": 1.05, "RB": 1.05, "WR": 1.05, "TE": 1.05, "tau_mult": 1.6},
    {"name": "chalk", "QB": 1.00, "RB": 1.00, "WR": 1.00, "TE": 1.00, "tau_mult": 0.35},
]


def style_for_slot(slot: int, rng: np.random.Generator | None = None) -> dict[str, Any]:
    if rng is None:
        return dict(HUMAN_STYLES[(int(slot) - 1) % len(HUMAN_STYLES)])
    return dict(HUMAN_STYLES[int(rng.integers(0, len(HUMAN_STYLES)))])


def _need_mult(pos: str, roster: dict[str, int]) -> float:
    pos = str(pos)
    qb = roster.get("QB", 0)
    rb = roster.get("RB", 0)
    wr = roster.get("WR", 0)
    te = roster.get("TE", 0)
    if pos == "QB":
        return 1.0 if qb < ROSTER["QB"] else 0.12
    if pos == "TE":
        if te < ROSTER["TE"]:
            return 1.0
        if roster.get("FLEX", 0) < ROSTER["FLEX"]:
            return 0.55
        return 0.12
    if pos == "RB":
        if rb < ROSTER["RB"]:
            return 1.15
        if roster.get("FLEX", 0) < ROSTER["FLEX"]:
            return 0.75
        return 0.20
    if pos == "WR":
        if wr < ROSTER["WR"]:
            return 1.15
        if roster.get("FLEX", 0) < ROSTER["FLEX"]:
            return 0.90
        return 0.22
    return 0.1


def softmax_pick(
    remaining: list[dict],
    *,
    overall_pick: int,
    roster: dict[str, int],
    rng: np.random.Generator,
    tau: float,
    style: dict[str, Any] | None = None,
    value_boost: bool = False,
    market_boost: bool = False,
) -> dict | None:
    """P(i) ∝ exp(-ADP-distance / τ) × preference × roster-need."""
    pool = [p for p in remaining if p.get("adp") is not None and p.get("pos") in SKILL_POSITIONS]
    if not pool:
        return None
    style = style or HUMAN_STYLES[4]
    tau = max(0.15, float(tau) * float(style.get("tau_mult") or 1.0))
    best_adp = min(float(p["adp"]) for p in pool)
    logits = []
    for p in pool:
        dist = max(0.0, float(p["adp"]) - best_adp)
        # Also pull names near the current pick, not only the board's best ADP.
        dist = 0.65 * dist + 0.35 * max(0.0, float(p["adp"]) - float(overall_pick))
        pref = float(style.get(str(p.get("pos") or ""), 1.0))
        pref *= _need_mult(str(p.get("pos") or ""), roster)
        if value_boost:
            mis = float(p.get("mispricing") or 0.0)
            pref *= 1.0 + max(0.0, mis) * 1.8
        if market_boost:
            pm = float(p.get("p_market") or 0.0)
            pref *= 0.55 + pm
        logits.append(-dist / tau + np.log(max(pref, 1e-8)))
    logits = np.asarray(logits, dtype=float)
    logits = logits - logits.max()
    w = np.exp(logits)
    w = w / w.sum()
    idx = int(rng.choice(len(pool), p=w))
    return pool[idx]


def pick_opponent(
    remaining: list[dict],
    *,
    kind: str,
    overall_pick: int,
    roster: dict[str, int],
    rng: np.random.Generator,
    style: dict[str, Any] | None = None,
) -> dict | None:
    """Opponent policy. `adp` is deterministic lowest ADP; others are stochastic."""
    kind = str(kind or "adp")
    if kind in ("adp", "adp_only"):
        pool = [p for p in remaining if p.get("adp") is not None]
        if not pool:
            return None
        return min(pool, key=lambda p: p["adp"])
    if kind in ("adp_value", "value"):
        return softmax_pick(
            remaining,
            overall_pick=overall_pick,
            roster=roster,
            rng=rng,
            tau=OPPONENT_TAU["adp_value"],
            style=style or {"QB": 1.0, "RB": 1.05, "WR": 1.05, "TE": 1.0, "tau_mult": 1.0},
            value_boost=True,
        )
    if kind in ("human", "diverse"):
        return softmax_pick(
            remaining,
            overall_pick=overall_pick,
            roster=roster,
            rng=rng,
            tau=OPPONENT_TAU["human"],
            style=style,
        )
    if kind in ("market", "strong_market"):
        return softmax_pick(
            remaining,
            overall_pick=overall_pick,
            roster=roster,
            rng=rng,
            tau=OPPONENT_TAU["market"],
            style=style or {"QB": 0.9, "RB": 1.1, "WR": 1.15, "TE": 1.05, "tau_mult": 0.8},
            market_boost=True,
        )
    # adversarial is handled in draft_sim (other slots run the engine picker).
    pool = [p for p in remaining if p.get("adp") is not None]
    if not pool:
        return None
    return min(pool, key=lambda p: p["adp"])
