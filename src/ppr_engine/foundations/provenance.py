"""Common research-only provenance envelope.

Every foundations dataset carries dataset_id, sha256, PIT status, research_only=true,
and production_consumers=[]. Nothing in this module writes production score columns.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ppr_engine.foundations._paths import DATA_MANIFESTS, FOUNDATIONS_OUTPUT, assert_not_production_write, ensure_foundation_dirs

RESEARCH_ONLY = True
PRODUCTION_CONSUMERS: list[str] = []
ENVELOPE_VERSION = "foundations_provenance_v1"
PIT_STATUSES = frozenset(
    {
        "pit_valid",
        "pit_unknown",
        "pit_rejected",
        "source_missing",
        "fetched_empty",
        "blocked_no_lawful_source",
        "stale",
        "fixture_only",
    }
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_frame(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return sha256_bytes(b"")
    return sha256_bytes(df.to_csv(index=False).encode("utf-8"))


def envelope(
    dataset_id: str,
    *,
    sha256: str = "",
    pit_status: str = "pit_unknown",
    source_paths: list[str] | None = None,
    row_count: int = 0,
    notes: str = "",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if pit_status not in PIT_STATUSES:
        raise ValueError(f"unknown pit_status {pit_status!r}; allowed={sorted(PIT_STATUSES)}")
    body: dict[str, Any] = {
        "envelope_version": ENVELOPE_VERSION,
        "dataset_id": dataset_id,
        "sha256": sha256,
        "pit_status": pit_status,
        "research_only": RESEARCH_ONLY,
        "production_consumers": list(PRODUCTION_CONSUMERS),
        "source_paths": list(source_paths or []),
        "row_count": int(row_count),
        "notes": notes,
        "written_at": utc_now().isoformat(),
    }
    if extra:
        body["extra"] = extra
    return body


def write_manifest(dataset_id: str, payload: dict[str, Any], *, dest_dir: Path | None = None) -> Path:
    ensure_foundation_dirs()
    dest = dest_dir or DATA_MANIFESTS
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{dataset_id}.json"
    assert_not_production_write(path)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    return path


def write_research_table(df: pd.DataFrame, stem: str, *, fmt: str = "parquet") -> Path:
    """Write under output/foundations only. Never board/pick/FSE filenames."""
    ensure_foundation_dirs()
    suffix = ".parquet" if fmt == "parquet" else ".csv"
    path = FOUNDATIONS_OUTPUT / f"{stem}{suffix}"
    assert_not_production_write(path)
    if fmt == "parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)
    return path
