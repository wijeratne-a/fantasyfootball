"""League-size scarcity: replacement ranks, PosWeight, hunger timing."""

from __future__ import annotations

from ppr_engine.config import (
    DRAFT_BANDS,
    FLEX_REPLACEMENT_MIX,
    LEAGUE_TEAMS,
    ROSTER,
    SUPPORTED_LEAGUE_SIZES,
    ZERO_STARTER_FROM_ROUND,
)


def normalize_league(n_teams: int | None) -> int:
    n = int(n_teams if n_teams is not None else LEAGUE_TEAMS)
    if n not in SUPPORTED_LEAGUE_SIZES:
        raise ValueError(f"league size must be one of {SUPPORTED_LEAGUE_SIZES}, got {n}")
    return n


def replacement_ranks(n_teams: int | None = None) -> dict[str, int]:
    """Weekly starters at each position, including a WR-heavy PPR FLEX share."""
    n = normalize_league(n_teams)
    flex = n * int(ROSTER["FLEX"])
    mix = FLEX_REPLACEMENT_MIX
    return {
        "QB": n * int(ROSTER["QB"]),
        "RB": n * int(ROSTER["RB"]) + int(round(flex * mix["RB"])),
        "WR": n * int(ROSTER["WR"]) + int(round(flex * mix["WR"])),
        "TE": n * int(ROSTER["TE"]) + int(round(flex * mix["TE"])),
    }


def scarcity_scales(n_teams: int | None = None) -> dict[str, float]:
    """QB/TE are deeper in 6-team; 10-team is tighter. 8-team is the baseline."""
    n = normalize_league(n_teams)
    return {
        6: {"QB": 0.70, "TE": 0.80, "WR": 1.05, "RB": 1.00},
        8: {"QB": 1.00, "TE": 1.00, "WR": 1.00, "RB": 1.00},
        10: {"QB": 1.25, "TE": 1.15, "WR": 1.00, "RB": 1.08},
    }[n]


def pos_weight(pos: str, band: str, n_teams: int | None = None) -> float:
    base = float(DRAFT_BANDS[band]["pos_weight"].get(pos, 0.8))
    return base * float(scarcity_scales(n_teams).get(pos, 1.0))


def hunger_from_round(n_teams: int | None = None) -> int:
    n = normalize_league(n_teams)
    return {6: 5, 8: ZERO_STARTER_FROM_ROUND, 10: 3}[n]


def nfl_games_in_season(season: int) -> int:
    return 16 if int(season) < 2021 else 17
