"""Post-draft optimizer — decision support only.

No auto waivers or trades. Same lineup constraints as the 6-team 26-round config.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ppr_engine.foundations._paths import LEAGUE_6_26_YAML
from ppr_engine.foundations.provenance import envelope, sha256_frame
from ppr_engine.foundations.simulations import (
    UNCERTAINTY_COLUMNS,
    load_league_config,
    lineup_points,
    starter_slots,
)


def waiver_suggestions(
    roster_players: list[dict[str, Any]],
    available: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    k: int = 5,
    value_key: str = "fixture_value",
) -> list[dict[str, Any]]:
    """Rank add/drop pairs by starting-lineup point-estimate delta. Does not execute."""
    base = lineup_points(roster_players, cfg, value_key=value_key)
    suggestions = []
    for add in available:
        # Consider dropping the lowest-value player if roster is full.
        drops = roster_players or [{"player_id": "_void", value_key: 0.0, "pos": "RB"}]
        worst = min(drops, key=lambda p: float(p.get(value_key) or 0.0))
        trial = [p for p in roster_players if p is not worst] + [add]
        delta = lineup_points(trial, cfg, value_key=value_key) - base
        suggestions.append(
            {
                "add_player_id": add.get("player_id") or add.get("name"),
                "drop_player_id": worst.get("player_id") or worst.get("name"),
                "lineup_delta": float(delta),
                "auto_execute": False,
                "used_p10_p90": False,
            }
        )
    suggestions.sort(key=lambda r: -r["lineup_delta"])
    return suggestions[: int(k)]


def trade_suggestions(
    our_players: list[dict[str, Any]],
    their_players: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    k: int = 5,
    value_key: str = "fixture_value",
) -> list[dict[str, Any]]:
    """1-for-1 trade ideas by our lineup delta. Decision support only."""
    base = lineup_points(our_players, cfg, value_key=value_key)
    ideas = []
    for give in our_players:
        for get in their_players:
            trial = [p for p in our_players if p is not give] + [get]
            delta = lineup_points(trial, cfg, value_key=value_key) - base
            ideas.append(
                {
                    "give": give.get("player_id") or give.get("name"),
                    "get": get.get("player_id") or get.get("name"),
                    "our_lineup_delta": float(delta),
                    "auto_execute": False,
                }
            )
    ideas.sort(key=lambda r: -r["our_lineup_delta"])
    return ideas[: int(k)]


def build_post_draft(
    roster_players: list[dict[str, Any]] | None = None,
    available: list[dict[str, Any]] | None = None,
    *,
    config_path=None,
) -> dict[str, Any]:
    cfg = load_league_config(config_path or LEAGUE_6_26_YAML)
    roster_players = roster_players or []
    available = available or []
    # Refuse to consume uncalibrated intervals as values.
    for p in roster_players + available:
        for c in UNCERTAINTY_COLUMNS:
            p.pop(c, None)
    waivers = waiver_suggestions(roster_players, available, cfg) if available else []
    man = envelope(
        "post_draft_optimizer",
        sha256=sha256_frame(pd.DataFrame(waivers)),
        pit_status="fixture_only",
        row_count=len(waivers),
        extra={
            "auto_waivers": False,
            "auto_trades": False,
            "starter_slots": starter_slots(cfg),
            "decision_support_only": True,
        },
    )
    return {
        "config": cfg,
        "waivers": waivers,
        "trades": [],
        "manifest": man,
        "auto_execute": False,
    }
