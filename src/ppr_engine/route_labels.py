"""Snap-proxy relabeling and route-type target schema. Does not change production names."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Old production names stay. New boards/reports must prefer the snap_proxy_* aliases.
SNAP_PROXY_RELABEL = [
    {
        "old_name": "route_participation",
        "new_name": "snap_proxy_route_participation",
        "tier": "snap_proxy",
        "formula": "offense_snap_pct (0-1; divide by 100 if stored 0-100)",
        "denominator": "offensive snaps, all play types",
        "te_blocking_excluded": False,
        "coverage_years": "2012-2025 (snap_counts)",
        "current_season_available": True,
    },
    {
        "old_name": "routes",
        "new_name": "snap_proxy_routes",
        "tier": "snap_proxy",
        "formula": "snap_proxy_route_participation * team_dropbacks",
        "denominator": "team_dropbacks",
        "te_blocking_excluded": False,
        "coverage_years": "2012-2025 where snaps and PBP dropbacks exist",
        "current_season_available": True,
    },
    {
        "old_name": "tprr",
        "new_name": "snap_proxy_tprr",
        "tier": "snap_proxy",
        "formula": "targets / (snap_proxy_route_participation * team_dropbacks)",
        "denominator": "snap-implied routes",
        "te_blocking_excluded": False,
        "coverage_years": "2012-2025",
        "current_season_available": True,
    },
    {
        "old_name": "yprr",
        "new_name": "snap_proxy_yprr",
        "tier": "snap_proxy",
        "formula": "receiving_yards / (snap_proxy_route_participation * team_dropbacks)",
        "denominator": "snap-implied routes",
        "te_blocking_excluded": False,
        "coverage_years": "2012-2025",
        "current_season_available": True,
    },
    {
        "old_name": "route_rate_per_dropback",
        "new_name": "snap_proxy_route_rate_per_dropback",
        "tier": "snap_proxy",
        "formula": "targets / team_dropbacks  (not TPRR; no route count)",
        "denominator": "team_dropbacks",
        "te_blocking_excluded": False,
        "coverage_years": "2010-2025 (PBP)",
        "current_season_available": True,
    },
]

ROUTE_TYPE_TAXONOMY = {
    "Vertical": ["go", "fade", "post", "corner", "seam"],
    "Intermediate": ["dig", "deep_over", "cross", "glance"],
    "Short/quick": ["slant", "drag", "out", "speed_out", "whip", "flat", "option"],
    "Sideline timing": ["hitch", "curl", "comeback"],
    "Designed touch": ["bubble_screen", "tunnel_screen", "jet_touch"],
    "RB/TE mismatch": ["wheel", "angle_texas", "leak"],
    "Non-route": ["pass_block", "chip_release", "stay_in_protection"],
}

TIER1_SEASON_AGGREGATES = [
    "route_share_by_type",
    "target_rate_by_type",
    "yprr_by_type",
    "fp_per_route_by_type",
    "red_zone_route_rate",
]


def relabel_map_frame() -> pd.DataFrame:
    rows = []
    for rec in SNAP_PROXY_RELABEL:
        rows.append(
            {
                **rec,
                "is_true_route_metric": False,
                "deprecated_old_name_kept": True,
            }
        )
    return pd.DataFrame(rows)


def attach_snap_proxy_aliases(df: pd.DataFrame) -> pd.DataFrame:
    """Add snap_proxy_* aliases and *_is_true_route=False. Never drop old columns."""
    out = df.copy()
    if "route_participation" in out.columns:
        out["snap_proxy_route_participation"] = pd.to_numeric(out["route_participation"], errors="coerce")
    osp = pd.to_numeric(out.get("offense_snap_pct"), errors="coerce") if "offense_snap_pct" in out.columns else None
    if osp is not None and "snap_proxy_route_participation" not in out.columns:
        out["snap_proxy_route_participation"] = np.where(osp > 1.5, osp / 100.0, osp)
    if "snap_proxy_route_participation" in out.columns and "team_dropbacks" in out.columns:
        out["snap_proxy_routes"] = out["snap_proxy_route_participation"] * pd.to_numeric(
            out["team_dropbacks"], errors="coerce"
        )
    if "tprr" in out.columns:
        out["snap_proxy_tprr"] = pd.to_numeric(out["tprr"], errors="coerce")
    if "yprr" in out.columns:
        out["snap_proxy_yprr"] = pd.to_numeric(out["yprr"], errors="coerce")
    if "route_rate_per_dropback" in out.columns:
        out["snap_proxy_route_rate_per_dropback"] = pd.to_numeric(
            out["route_rate_per_dropback"], errors="coerce"
        )
    for col in (
        "route_participation",
        "routes",
        "tprr",
        "yprr",
        "route_rate_per_dropback",
        "snap_proxy_route_participation",
        "snap_proxy_routes",
        "snap_proxy_tprr",
        "snap_proxy_yprr",
        "snap_proxy_route_rate_per_dropback",
    ):
        if col in out.columns or col.startswith("snap_proxy_"):
            flag = f"{col}_is_true_route"
            if flag not in out.columns:
                out[flag] = False
    return out
