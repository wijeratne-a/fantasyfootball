"""External projection archive. Schema + harness vs incumbent.

Blocked when no lawful historical snapshots exist. Does not scrape providers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ppr_engine.foundations._paths import DATA_DIR, DATA_RAW
from ppr_engine.foundations.pit import PitRejected, assert_pit_valid, as_utc
from ppr_engine.foundations.provenance import envelope, sha256_frame
from ppr_engine.foundations.validation import PROJECTION_SNAPSHOT_REQUIRED, require_columns

INCUMBENT = "prior_ppg_x_bins"
LAWFUL_PROVIDERS = frozenset({"fixture", "manual_archive", "incumbent_research"})


def assess_external_projection_sources(raw_dir: Path | None = None) -> dict[str, Any]:
    raw = Path(raw_dir) if raw_dir is not None else (DATA_RAW / "external_projections")
    files = list(raw.glob("*.parquet")) + list(raw.glob("*.csv")) + list(raw.glob("*.json")) if raw.exists() else []
    # Also look for any committed historical analyst projection snapshots (not FSE transcripts).
    other = DATA_DIR / "external_analyst"
    extra = []
    if other.exists():
        extra = [p for p in other.rglob("*") if p.suffix in {".parquet", ".csv"} and "fse" not in p.parts]
    lawful = [p for p in files if p.exists()]
    return {
        "research_only": True,
        "production_consumers": [],
        "raw_dir": str(raw),
        "snapshot_files": [str(p) for p in lawful],
        "non_fse_analyst_tables": [str(p) for p in extra],
        "blocked": len(lawful) == 0,
        "block_reason": "no_lawful_historical_projection_snapshots" if not lawful else "",
        "do_not_scrape": True,
        "fse_transcripts_are_not_projection_snapshots": True,
    }


def snapshot_schema() -> dict[str, Any]:
    return {
        "required": list(PROJECTION_SNAPSHOT_REQUIRED),
        "optional": ["provider_player_id", "position", "team", "retrieved_at", "notes"],
        "pit": "snapshot_published_at must be <= as_of; retrieved later is allowed",
        "research_only": True,
    }


def ingest_snapshot_row(row: dict[str, Any], *, as_of) -> dict[str, Any]:
    event = {
        "published_at": row.get("snapshot_published_at") or row.get("published_at"),
        "retrieved_at": row.get("retrieved_at"),
        "occurred_at": row.get("snapshot_published_at"),
    }
    assert_pit_valid(event, as_of=as_utc(as_of) or as_of)
    provider = str(row.get("provider") or "")
    if provider not in LAWFUL_PROVIDERS:
        raise PitRejected(f"provider {provider!r} is not a lawful archive provider (no scrape)")
    return dict(row)


def harness_vs_incumbent(
    snapshots: pd.DataFrame,
    incumbent: pd.DataFrame,
    *,
    metric: str = "season_ppr",
) -> pd.DataFrame:
    """Join archived projections to incumbent predictions. Empty snapshots → empty harness."""
    if snapshots is None or snapshots.empty or incumbent is None or incumbent.empty:
        return pd.DataFrame(
            columns=["player_id", "season", "provider", "external_value", "incumbent_value", "abs_err"]
        )
    require_columns(snapshots, ("player_id", "season", "value"), table="snapshots")
    left = snapshots.copy()
    if "metric" in left.columns:
        left = left[left["metric"].astype(str) == metric]
    inc = incumbent.copy()
    inc_col = "pred_prior_ppg_x_bins" if "pred_prior_ppg_x_bins" in inc.columns else (
        "incumbent_value" if "incumbent_value" in inc.columns else None
    )
    if inc_col is None:
        raise ValueError("incumbent frame needs pred_prior_ppg_x_bins or incumbent_value")
    m = left.merge(
        inc[["player_id", "season", inc_col]].rename(columns={inc_col: "incumbent_value"}),
        on=["player_id", "season"],
        how="inner",
    )
    m["external_value"] = pd.to_numeric(m["value"], errors="coerce")
    m["abs_err"] = (m["external_value"] - m["incumbent_value"]).abs()
    m["incumbent_identity"] = INCUMBENT
    m["research_only"] = True
    return m[["player_id", "season", "provider", "external_value", "incumbent_value", "abs_err", "incumbent_identity", "research_only"]]


def build_external_archive(
    *,
    snapshots: pd.DataFrame | None = None,
    incumbent: pd.DataFrame | None = None,
    raw_dir: Path | None = None,
) -> dict[str, Any]:
    assessment = assess_external_projection_sources(raw_dir)
    snaps = snapshots if snapshots is not None else pd.DataFrame()
    if snaps.empty and assessment["blocked"]:
        man = envelope(
            "external_projection_archive",
            sha256=sha256_frame(pd.DataFrame()),
            pit_status="blocked_no_lawful_source",
            row_count=0,
            extra={"block_reason": assessment["block_reason"], "do_not_scrape": True},
        )
        return {
            "snapshots": snaps,
            "harness": pd.DataFrame(),
            "manifest": man,
            "assessment": assessment,
        }
    harness = harness_vs_incumbent(snaps, incumbent if incumbent is not None else pd.DataFrame())
    man = envelope(
        "external_projection_archive",
        sha256=sha256_frame(snaps),
        pit_status="fixture_only" if not snaps.empty else "blocked_no_lawful_source",
        row_count=len(snaps),
        extra={"do_not_scrape": True, "incumbent": INCUMBENT},
    )
    return {"snapshots": snaps, "harness": harness, "manifest": man, "assessment": assessment}
