"""Explainability and data-health for research foundations.

Player lineage lists only drivers the authorized identity actually uses.
Registry counts are read from the live JSON — never hard-coded.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ppr_engine.foundations._paths import CACHE_DIR, REGISTRY_PATH
from ppr_engine.foundations.feature_catalog import AUTHORIZED_IDENTITY, AUTHORIZED_IDENTITY_DRIVERS, drivers_for_identity
from ppr_engine.foundations.provenance import envelope

ADP_BLOCK_HOURS = 72.0


def player_lineage_card(
    player: dict[str, Any],
    *,
    identity: str = AUTHORIZED_IDENTITY,
) -> dict[str, Any]:
    allowed = set(drivers_for_identity(identity))
    # Also accept aliases listed on the catalog.
    alias_to_driver = {}
    for d in AUTHORIZED_IDENTITY_DRIVERS:
        alias_to_driver[d["name"]] = d["name"]
        for a in d.get("aliases") or []:
            alias_to_driver[str(a)] = d["name"]
    listed = []
    if identity != AUTHORIZED_IDENTITY:
        return {
            "player_id": player.get("player_id"),
            "identity": identity,
            "drivers": [],
            "note": "lineage omitted: identity is not the authorized prior_ppg_x_bins identity",
            "research_only": True,
        }
    for key, val in player.items():
        mapped = alias_to_driver.get(key)
        if mapped and mapped in allowed:
            listed.append({"driver": mapped, "input_field": key, "value": val})
    return {
        "player_id": player.get("player_id") or player.get("name"),
        "name": player.get("name"),
        "identity": identity,
        "drivers": listed,
        "driver_names": sorted({d["driver"] for d in listed}),
        "not_listed": "EP_FEATURES volume block, FSE captions, uncalibrated P10/P90, empty 2026 injuries",
        "research_only": True,
        "production_consumers": [],
    }


def _injury_2026_status(cache_dir: Path) -> dict[str, Any]:
    p = cache_dir / "injuries_2026.parquet"
    if not p.exists():
        return {"status": "source_missing", "healthy_inferred": False, "rows": 0}
    df = pd.read_parquet(p)
    if df.empty or df.shape == (0, 0):
        return {"status": "fetched_empty", "healthy_inferred": False, "rows": 0, "shape": list(df.shape)}
    return {"status": "present", "healthy_inferred": False, "rows": int(len(df))}


def _depth_status(cache_dir: Path) -> dict[str, Any]:
    p = cache_dir / "depth_charts.parquet"
    if not p.exists():
        return {"status": "missing", "max_season": None, "n_2026": 0}
    df = pd.read_parquet(p, columns=["season"] if "season" in pd.read_parquet(p).columns else None)
    # Re-read minimally
    df = pd.read_parquet(p)
    s = pd.to_numeric(df["season"], errors="coerce") if "season" in df.columns else pd.Series(dtype=float)
    max_s = int(s.max()) if not s.empty else None
    n_2026 = int((s == 2026).sum()) if not s.empty else 0
    stale = max_s is not None and max_s < 2026
    return {
        "status": "stale_max_season_2024" if (max_s == 2024 or (stale and n_2026 == 0)) else ("usable" if n_2026 else "stale"),
        "max_season": max_s,
        "n_2026": n_2026,
        "healthy_role_inferred": False,
    }


def _adp_status(cache_dir: Path, *, as_of: datetime) -> dict[str, Any]:
    man = cache_dir / "adp_snapshots" / "manifest.jsonl"
    if not man.exists():
        return {"status": "missing", "block": True, "age_hours": None, "fetched_at": ""}
    last = None
    for line in man.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if int(rec.get("n_teams") or 0) == 8:
            last = rec
    if last is None:
        return {"status": "missing", "block": True, "age_hours": None, "fetched_at": ""}
    fetched = last.get("fetched_at")
    ts = pd.Timestamp(fetched)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    age = (as_of - ts.to_pydatetime()).total_seconds() / 3600.0
    block = age > ADP_BLOCK_HOURS
    return {
        "status": "stale_over_72h" if block else "fresh",
        "block": block,
        "age_hours": age,
        "fetched_at": fetched,
        "threshold_hours": ADP_BLOCK_HOURS,
    }


def _registry_dashboard(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"status": "source_missing", "n": 0, "by_status": {}}
    payload = json.loads(path.read_text())
    cands = payload.get("candidates") or []
    counts = Counter(str(c.get("status") or "unknown") for c in cands)
    return {
        "path": str(path),
        "registry_version": payload.get("registry_version"),
        "incumbent": payload.get("incumbent"),
        "n_candidates": len(cands),
        "by_status": dict(counts),
        "n_eligible": int(counts.get("eligible", 0)),
        "hardcoded": False,
    }


def data_health_dashboard(
    *,
    cache_dir: Path | None = None,
    registry_path: Path | None = None,
    as_of: datetime | None = None,
) -> dict[str, Any]:
    cache = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    as_of = as_of or datetime.now(timezone.utc)
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=timezone.utc)
    injury = _injury_2026_status(cache)
    depth = _depth_status(cache)
    adp = _adp_status(cache, as_of=as_of)
    registry = _registry_dashboard(registry_path or REGISTRY_PATH)
    return {
        "as_of": as_of.isoformat(),
        "research_only": True,
        "production_consumers": [],
        "injury_empty_neq_healthy": True,
        "injuries_2026": injury,
        "depth_charts": depth,
        "fse_label_only": True,
        "fse_numeric_perturbation": False,
        "intervals_uncalibrated": True,
        "intervals_are_not_confidence": True,
        "adp_72h": adp,
        "registry": registry,
        "overlay_production": False,
        "notes": [
            "Empty 2026 injuries ≠ healthy.",
            "Depth charts max historically 2024 ≠ 2026 role.",
            "FSE is label-only.",
            "Uncalibrated P10/P90 ≠ confidence.",
            "ADP-aware pick fail-closed at 72h.",
        ],
    }


def build_explainability(
    player: dict[str, Any] | None = None,
    *,
    cache_dir: Path | None = None,
    registry_path: Path | None = None,
    as_of: datetime | None = None,
) -> dict[str, Any]:
    card = player_lineage_card(player or {"player_id": "example", "prev_ppg": None, "e_games_bins": None})
    health = data_health_dashboard(cache_dir=cache_dir, registry_path=registry_path, as_of=as_of)
    man = envelope(
        "explainability_data_health",
        sha256="",
        pit_status="pit_unknown",
        row_count=0,
        extra={"registry_n": health["registry"].get("n_candidates"), "hardcoded_registry": False},
    )
    return {"lineage": card, "data_health": health, "manifest": man}
