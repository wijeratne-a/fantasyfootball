"""Identity / crosswalk. Collisions never resolve silently.

Curated overrides require author, reason, and date. Missing override → unresolved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from ppr_engine.foundations._paths import IDENTITY_OVERRIDES_PATH
from ppr_engine.foundations.provenance import envelope, sha256_frame


class IdentityCollision(ValueError):
    """Two source keys map to different targets and no override exists."""


REQUIRED_OVERRIDE_COLS = ("gsis_id", "pfr_id", "author", "reason", "date", "status")


@dataclass
class UnresolvedIdentity:
    key_type: str
    key: str
    candidates: list[str]
    reason: str


@dataclass
class CrosswalkResult:
    mapping: dict[str, str]
    unresolved: list[UnresolvedIdentity] = field(default_factory=list)
    overrides_applied: list[dict[str, Any]] = field(default_factory=list)
    collisions_blocked: int = 0


def _clean_id(v: Any) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    s = str(v).strip()
    if s.lower() in {"", "nan", "none", "<na>"}:
        return ""
    return s


def load_overrides(path: Path | None = None) -> pd.DataFrame:
    p = path or IDENTITY_OVERRIDES_PATH
    if not p.exists():
        return pd.DataFrame(columns=list(REQUIRED_OVERRIDE_COLS))
    df = pd.read_csv(p)
    missing = [c for c in REQUIRED_OVERRIDE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"identity override file missing columns {missing}")
    for col in ("author", "reason", "date"):
        bad = df[col].isna() | df[col].astype(str).str.strip().eq("")
        if bad.any():
            raise ValueError(f"identity overrides require non-empty {col} on every row")
    return df


def validate_override_row(row: dict[str, Any]) -> None:
    for col in ("author", "reason", "date"):
        if not str(row.get(col) or "").strip():
            raise ValueError(f"override missing {col}")
    # date must parse
    date.fromisoformat(str(row["date"])[:10])
    if not _clean_id(row.get("gsis_id")) or not _clean_id(row.get("pfr_id")):
        raise ValueError("override requires gsis_id and pfr_id")


def _override_map(overrides: pd.DataFrame, *, from_col: str, to_col: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if overrides is None or overrides.empty:
        return out
    for rec in overrides.to_dict(orient="records"):
        validate_override_row(rec)
        src, dst = _clean_id(rec[from_col]), _clean_id(rec[to_col])
        if rec.get("status", "active") in {"inactive", "rejected"}:
            continue
        out[src] = dst
    return out


def build_pfr_to_gsis(
    tables: list[pd.DataFrame],
    *,
    pfr_col: str = "pfr_id",
    gsis_col: str = "gsis_id",
    overrides: pd.DataFrame | None = None,
) -> CrosswalkResult:
    """Many-to-one pfr→gsis. Ambiguous keys stay unresolved unless an override exists."""
    ov = overrides if overrides is not None else load_overrides()
    forced = _override_map(ov, from_col="pfr_id", to_col="gsis_id")
    pairs: dict[str, set[str]] = {}
    for table in tables:
        if table is None or table.empty:
            continue
        if pfr_col not in table.columns or gsis_col not in table.columns:
            continue
        for pfr, gsis in zip(table[pfr_col].map(_clean_id), table[gsis_col].map(_clean_id)):
            if not pfr or not gsis:
                continue
            pairs.setdefault(pfr, set()).add(gsis)
    mapping: dict[str, str] = {}
    unresolved: list[UnresolvedIdentity] = []
    applied: list[dict[str, Any]] = []
    blocked = 0
    for pfr, gsises in pairs.items():
        if pfr in forced:
            mapping[pfr] = forced[pfr]
            applied.append({"pfr_id": pfr, "gsis_id": forced[pfr], "via": "override"})
            continue
        if len(gsises) == 1:
            mapping[pfr] = next(iter(gsises))
            continue
        blocked += 1
        unresolved.append(
            UnresolvedIdentity(
                key_type="pfr_id",
                key=pfr,
                candidates=sorted(gsises),
                reason="collision_no_override",
            )
        )
    return CrosswalkResult(
        mapping=mapping,
        unresolved=unresolved,
        overrides_applied=applied,
        collisions_blocked=blocked,
    )


def resolve_pfr(pfr_id: str, result: CrosswalkResult) -> str | None:
    pfr = _clean_id(pfr_id)
    if pfr in result.mapping:
        return result.mapping[pfr]
    return None


def never_silent_pick(candidates: list[str], *, key: str, key_type: str = "pfr_id") -> str:
    uniq = sorted({_clean_id(c) for c in candidates if _clean_id(c)})
    if len(uniq) == 1:
        return uniq[0]
    raise IdentityCollision(f"{key_type}={key} has {len(uniq)} candidates {uniq}; no silent resolve")


def crosswalk_manifest(result: CrosswalkResult) -> dict[str, Any]:
    return envelope(
        "identity_crosswalk_pfr_gsis",
        sha256=sha256_frame(
            pd.DataFrame([{"pfr_id": k, "gsis_id": v} for k, v in sorted(result.mapping.items())])
        ),
        pit_status="pit_valid" if not result.unresolved else "pit_unknown",
        row_count=len(result.mapping),
        notes="Collisions blocked unless curated override (author/reason/date) exists.",
        extra={
            "collisions_blocked": result.collisions_blocked,
            "unresolved_n": len(result.unresolved),
            "overrides_applied_n": len(result.overrides_applied),
        },
    )
