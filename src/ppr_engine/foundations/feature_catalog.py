"""Research feature catalog. Documents grain, denominator, PIT, and production coupling.

Does not import production fitters. Authorized identity drivers are listed explicitly;
EP_FEATURES / Spec A names appear only as frozen-surface documentation.
"""

from __future__ import annotations

from typing import Any

CATALOG_VERSION = "foundations_feature_catalog_v1"

# Drivers the authorized season-PPR identity actually uses (prior_ppg × bins).
AUTHORIZED_IDENTITY = "prior_ppg_x_bins"
AUTHORIZED_IDENTITY_DRIVERS = (
    {
        "name": "prev_ppg",
        "aliases": ("ppg_prior", "prior_ppg"),
        "role": "prior-year PPR points per game",
        "used_by_authorized_identity": True,
    },
    {
        "name": "e_games_bins",
        "aliases": ("production_bins", "e_games"),
        "role": "availability/production-bin games multiplier",
        "used_by_authorized_identity": True,
    },
)

# Frozen production surfaces — documentation only; not consumed as live writers here.
FROZEN_SURFACE_NAMES = (
    "ppr_8team_v1",
    "dae0e05e986e5fe0",
    "e_ppg",
    "e_games",
    "e_points",
    "Spec A / PE_FEATURES_A",
    "EP_FEATURES",
    "DraftScore",
    "slot policy",
    "ppr-engine pick",
    "board manifest contract",
    "promotion.evaluate()",
    "apply-2026",
    "overlay production=false",
)

FEATURES: list[dict[str, Any]] = [
    {
        "name": "target_share",
        "grain": "player-week",
        "numerator": "player targets",
        "denominator": "team-week sum of targets (skill + all positions in player_weeks)",
        "pit": "seasons < Y for preseason Y",
        "production_consumer": False,
        "source": "player_weeks",
    },
    {
        "name": "air_yards_share",
        "grain": "player-week",
        "numerator": "player receiving_air_yards",
        "denominator": "team-week sum of receiving_air_yards",
        "pit": "seasons < Y for preseason Y",
        "production_consumer": False,
        "source": "player_weeks",
    },
    {
        "name": "carry_share",
        "grain": "player-week",
        "numerator": "player carries",
        "denominator": "team-week sum of carries",
        "pit": "seasons < Y for preseason Y",
        "production_consumer": False,
        "source": "player_weeks",
    },
    {
        "name": "snap_share",
        "grain": "player-week",
        "numerator": "offense_snaps",
        "denominator": "team-week sum of offense_snaps",
        "pit": "snap_counts from 2013; null + missingness_reason if unjoined",
        "production_consumer": False,
        "source": "snap_counts via pfr→gsis",
    },
    {
        "name": "inside5_carry_share",
        "grain": "player-week",
        "numerator": "PBP rushes with yardline_100 <= 5 by rusher_player_id",
        "denominator": "team-week inside-5 rushes",
        "pit": "seasons < Y",
        "production_consumer": False,
        "source": "pbp_slim",
    },
    {
        "name": "charted_route_participation",
        "grain": "player-week",
        "numerator": "charted routes run",
        "denominator": "team dropbacks",
        "pit": "blocked: no PIT-valid full-route source in cache",
        "production_consumer": False,
        "source": "none",
        "status": "blocked",
    },
]


def catalog() -> dict[str, Any]:
    return {
        "catalog_version": CATALOG_VERSION,
        "research_only": True,
        "production_consumers": [],
        "authorized_identity": AUTHORIZED_IDENTITY,
        "authorized_identity_drivers": list(AUTHORIZED_IDENTITY_DRIVERS),
        "frozen_surfaces_read_only": list(FROZEN_SURFACE_NAMES),
        "features": list(FEATURES),
    }


def drivers_for_identity(identity: str) -> list[str]:
    if identity != AUTHORIZED_IDENTITY:
        return []
    return [d["name"] for d in AUTHORIZED_IDENTITY_DRIVERS]
