"""Canonical slot policy. All pick/queue/readiness consumers read this artifact."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ppr_engine.paths import CONFIG_DIR, OUTPUT_DIR, ROOT

POLICY_PATH = CONFIG_DIR / "slot_policy_current.json"


def _load_raw() -> dict:
    if not POLICY_PATH.exists():
        raise FileNotFoundError(f"missing canonical slot policy: {POLICY_PATH}")
    return json.loads(POLICY_PATH.read_text())


def policy_version(payload: dict | None = None) -> str:
    raw = payload if payload is not None else _load_raw()
    blob = json.dumps(raw, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def load_slot_policy() -> dict:
    raw = _load_raw()
    slots = {int(s["slot"]): s for s in raw.get("slots") or []}
    return {
        "version": raw.get("version") or policy_version(raw),
        "updated_at": raw.get("updated_at"),
        "slots": slots,
        "raw": raw,
    }


def follow_for_slot(slot: int) -> str:
    rec = load_slot_policy()["slots"].get(int(slot))
    if not rec:
        return "engine"
    return str(rec.get("follow_mode") or "engine")


def special_rules_for_slot(slot: int) -> list[dict]:
    rec = load_slot_policy()["slots"].get(int(slot)) or {}
    return list(rec.get("special_rules") or [])


def r16_for_slot(slot: int) -> dict:
    """Map artifact special_rules onto the draft_sim R16 dict."""
    out: dict = {}
    for rule in special_rules_for_slot(slot):
        if rule.get("rule") != "top2_te_no_reach_preference":
            continue
        if not rule.get("enabled", True):
            continue
        out["te_early"] = "prefer"
        out["te_use_precomputed_tier"] = True
        out["te_tier_k"] = 2
        out["te_fall_min"] = 0
        out["te_allow_reach"] = False
    return out


def slot_record(slot: int) -> dict:
    return dict(load_slot_policy()["slots"].get(int(slot)) or {})


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def validate_slot_policy() -> list[str]:
    """Return conflict errors. Slot-level policy_conflict is an acknowledged exception."""
    errs: list[str] = []
    try:
        pol = load_slot_policy()
    except FileNotFoundError as exc:
        return [str(exc)]
    slots = pol["slots"]
    if set(slots) != set(range(1, 9)):
        errs.append(f"slots present {sorted(slots)} != 1..8")

    champ = _read_json(OUTPUT_DIR / "championship_audit.json") or {}
    by_slot = ((champ.get("decisions") or {}).get("by_slot")) or {}
    te = _read_json(OUTPUT_DIR / "te_tier_grid.json") or {}
    te_follow = ((te.get("decisions") or {}).get("by_slot") or {}).get("6") or {}

    from ppr_engine.config import SLOT_FOLLOW

    for s, rec in slots.items():
        mode = rec.get("follow_mode")
        conflict_ok = bool(rec.get("policy_conflict"))
        leftover = SLOT_FOLLOW.get(s)
        if leftover and leftover != mode:
            errs.append(f"slot {s}: config.SLOT_FOLLOW={leftover!r} != artifact {mode!r}")
        champ_follow = (by_slot.get(str(s)) or {}).get("follow")
        if champ_follow and champ_follow != mode and not conflict_ok:
            errs.append(f"slot {s}: championship_audit follow={champ_follow!r} != artifact {mode!r}")
        if s == 6 and te_follow:
            te_mode = te_follow.get("follow") or te_follow.get("te_early")
            if te_mode in ("force", "engine_with_policy") and rec.get("follow_mode") == "engine" and not conflict_ok:
                errs.append("slot 6: te_tier force/engine_with_policy vs artifact without policy_conflict")
        if conflict_ok and not rec.get("evidence_artifacts") and not rec.get("conflict_reason"):
            errs.append(f"slot {s}: policy_conflict set but no evidence_artifacts/conflict_reason")
    return errs


def assert_slot_policy_ok() -> str:
    errs = validate_slot_policy()
    if errs:
        raise SystemExit("slot policy validation failed:\n  " + "\n  ".join(errs))
    return policy_version()
