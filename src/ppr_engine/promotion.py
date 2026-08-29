"""Fail-closed promotion gate. Research artifacts cannot reach pick_dispatch through this module."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ppr_engine.live_status import load_overlay_gate
from ppr_engine.scoring_spec import scoring_hash

REQUIRED_HASH = "dae0e05e986e5fe0"
BARS = ("oos_mae", "cohorts", "year_block_ci", "championship_title_ci", "disruption")
# High rewrite is a disclosed cost, not an automatic pass. Missing disclosure fails.
DISRUPTION_WARN_ABOVE = 0.25


@dataclass
class BarResult:
    name: str
    passed: bool
    reason: str
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class PromotionDecision:
    artifact_name: str
    promotable: bool
    default: str
    scoring_hash_ok: bool
    overlay_blocks: bool
    writes_pick_dispatch: bool
    bars: list[BarResult]

    def as_dict(self) -> dict[str, Any]:
        return {
            "artifact_name": self.artifact_name,
            "promotable": self.promotable,
            "default": self.default,
            "scoring_hash_ok": self.scoring_hash_ok,
            "overlay_blocks": self.overlay_blocks,
            "writes_pick_dispatch": self.writes_pick_dispatch,
            "bars": [asdict(b) for b in self.bars],
            "failed_bars": [b.name for b in self.bars if not b.passed],
        }


def _f(v: Any) -> float | None:
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if x != x or x in (float("inf"), float("-inf")):
        return None
    return x


def _bar_mae(artifact: dict[str, Any]) -> BarResult:
    mae = _f(artifact.get("mae"))
    inc = _f(artifact.get("mae_incumbent"))
    hi = _f(artifact.get("mae_delta_ci_hi"))
    ev = {"mae": mae, "mae_incumbent": inc, "mae_delta_ci_hi": hi}
    if mae is None or inc is None or hi is None:
        return BarResult("oos_mae", False, "missing mae, mae_incumbent, or mae_delta_ci_hi", ev)
    if mae >= inc or hi >= 0:
        return BarResult(
            "oos_mae",
            False,
            "need candidate MAE < incumbent and year-pooled Δ CI hi < 0",
            ev,
        )
    return BarResult("oos_mae", True, "MAE beats incumbent; Δ CI excludes 0 in the right direction", ev)


def _bar_cohorts(artifact: dict[str, Any]) -> BarResult:
    raw = artifact.get("cohorts")
    required = artifact.get("required_cohorts") or ["veteran_all"]
    ev: dict[str, Any] = {"required_cohorts": list(required)}
    if raw is None:
        return BarResult("cohorts", False, "missing cohorts table", ev)
    if isinstance(raw, dict):
        table = {str(k): bool(v) for k, v in raw.items()}
    elif isinstance(raw, list):
        table = {}
        for row in raw:
            if isinstance(row, dict) and "name" in row:
                table[str(row["name"])] = bool(row.get("passed"))
    else:
        return BarResult("cohorts", False, "cohorts must be a dict or list of {name, passed}", ev)
    ev["cohorts"] = table
    missing = [c for c in required if c not in table]
    if missing:
        ev["missing"] = missing
        return BarResult("cohorts", False, f"missing required cohorts: {missing}", ev)
    failed = [c for c in required if not table[c]]
    if failed:
        ev["failed"] = failed
        return BarResult("cohorts", False, f"required cohorts did not pass: {failed}", ev)
    return BarResult("cohorts", True, "required cohorts present and passed", ev)


def _bar_year_block(artifact: dict[str, Any]) -> BarResult:
    lo = _f(artifact.get("year_block_ci_lo"))
    hi = _f(artifact.get("year_block_ci_hi"))
    ev = {"year_block_ci_lo": lo, "year_block_ci_hi": hi}
    if lo is None or hi is None:
        return BarResult("year_block_ci", False, "missing year_block_ci_lo / year_block_ci_hi", ev)
    if hi >= 0:
        return BarResult("year_block_ci", False, "year-block Δ CI includes 0 or favors the incumbent", ev)
    return BarResult("year_block_ci", True, "year-block Δ CI hi < 0", ev)


def _bar_title(artifact: dict[str, Any]) -> BarResult:
    lo = _f(artifact.get("championship_delta_lo"))
    ev = {
        "championship_delta_lo": lo,
        "championship_delta_hi": _f(artifact.get("championship_delta_hi")),
    }
    if lo is None:
        return BarResult("championship_title_ci", False, "missing championship_delta_lo vs production", ev)
    if lo <= 0:
        return BarResult(
            "championship_title_ci",
            False,
            "title Δ vs production CI lo ≤ 0 — keep production",
            ev,
        )
    return BarResult("championship_title_ci", True, "title Δ vs production lo > 0", ev)


def _bar_disruption(artifact: dict[str, Any]) -> BarResult:
    pct = _f(artifact.get("disruption_pct"))
    cap = _f(artifact.get("disruption_max"))
    ev = {"disruption_pct": pct, "disruption_max": cap, "warn_above": DISRUPTION_WARN_ABOVE}
    if pct is None:
        return BarResult("disruption", False, "disruption_pct not disclosed", ev)
    if cap is not None and pct > cap:
        return BarResult("disruption", False, f"disruption {pct:.1%} exceeds cap {cap:.1%}", ev)
    reason = f"disclosed {pct:.1%}"
    if pct > DISRUPTION_WARN_ABOVE:
        reason += f" (high rewrite cost; warn threshold {DISRUPTION_WARN_ABOVE:.0%})"
    return BarResult("disruption", True, reason, ev)


def evaluate(artifact: dict[str, Any] | None) -> PromotionDecision:
    """Default deny. Missing evidence fails the bar. Never writes pick_dispatch."""
    art = dict(artifact or {})
    name = str(art.get("name") or art.get("artifact") or "unnamed")
    got = str(art.get("scoring_hash") or "")
    want = scoring_hash()
    hash_ok = got == want == REQUIRED_HASH
    bars = [
        _bar_mae(art),
        _bar_cohorts(art),
        _bar_year_block(art),
        _bar_title(art),
        _bar_disruption(art),
    ]
    if not hash_ok:
        bars.insert(
            0,
            BarResult(
                "scoring_hash",
                False,
                f"scoring_hash {got or 'missing'} ≠ {REQUIRED_HASH}",
                {"got": got or None, "required": REQUIRED_HASH, "code": want},
            ),
        )
    gate = load_overlay_gate()
    overlay_prod = bool(gate.get("production"))
    wants_live = bool(art.get("production_live") or art.get("write_pick_dispatch"))
    overlay_blocks = overlay_prod is False and wants_live
    if overlay_blocks:
        bars.append(
            BarResult(
                "overlay",
                False,
                "overlay_gate production=false; refusing live pick write",
                {"overlay_gate": gate.get("production"), "policy": gate.get("policy")},
            )
        )
    elif wants_live:
        bars.append(
            BarResult(
                "overlay",
                False,
                "this module never writes pick_dispatch even if overlay_gate passed",
                {"overlay_gate": gate.get("production")},
            )
        )
    promotable = all(b.passed for b in bars) and hash_ok and not wants_live
    return PromotionDecision(
        artifact_name=name,
        promotable=promotable,
        default="deny",
        scoring_hash_ok=hash_ok,
        overlay_blocks=overlay_blocks,
        writes_pick_dispatch=False,
        bars=bars,
    )


def evaluate_path(path: str | Path) -> PromotionDecision:
    p = Path(path)
    if not p.exists():
        return evaluate({"name": str(p), "scoring_hash": None})
    try:
        payload = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return evaluate({"name": str(p), "scoring_hash": None})
    if not isinstance(payload, dict):
        return evaluate({"name": str(p), "scoring_hash": None})
    return evaluate(payload)


def artifact_from_v6a_csvs(output_dir: Path) -> dict[str, Any]:
    """Load v6a comparison + championship CSVs. Missing files → missing fields (deny)."""
    import pandas as pd

    from ppr_engine.scoring_spec import scoring_hash as sh

    art: dict[str, Any] = {
        "name": "ppg_v6a_rolling3",
        "scoring_hash": sh(),
        "required_cohorts": ["veteran_all"],
        "production_live": False,
    }
    cmp_path = output_dir / "ppg_v6_rolling_model_comparison.csv"
    champ_path = output_dir / "ppg_v6_championship_summary.csv"
    if cmp_path.exists():
        cmp = pd.read_csv(cmp_path)
        row = cmp[
            (cmp["model_name"] == "v4_blend_with_roll_games")
            & (cmp["position"] == "ALL")
            & (cmp["cohort"] == "veteran_all")
        ]
        if not row.empty:
            r = row.iloc[0]
            art["mae"] = float(r["ppg_mae"])
            art["mae_delta_ci_hi"] = float(r["ci_high"])
            art["year_block_ci_lo"] = float(r["ci_low"])
            art["year_block_ci_hi"] = float(r["ci_high"])
            inc = cmp[
                (cmp["model_name"] == "ppg_v4_blend")
                & (cmp["position"] == "ALL")
                & (cmp["cohort"] == "veteran_all")
            ]
            if not inc.empty:
                art["mae_incumbent"] = float(inc.iloc[0]["ppg_mae"])
        cohorts = {}
        for cohort, g in cmp[cmp["model_name"] == "v4_blend_with_roll_games"].groupby("cohort"):
            sub = g[g["position"] == "ALL"]
            if sub.empty:
                continue
            cohorts[str(cohort)] = str(sub.iloc[0].get("ci_vs_ref") or "") == "excludes_zero"
        art["cohorts"] = cohorts
    if champ_path.exists():
        ch = pd.read_csv(champ_path)
        roll = ch[ch["variant"] == "roll3"]
        if not roll.empty:
            r = roll.iloc[0]
            art["championship_delta_lo"] = float(r["delta_vs_production_lo"])
            art["championship_delta_hi"] = float(r["delta_vs_production_hi"])
            art["disruption_pct"] = float(r["share_rosters_diff_from_production"])
    return art


class PromotionAuthorizationError(ValueError):
    """Decision artifact failed integrity or eligibility checks."""


def _decision_body(artifact: dict[str, Any], decision: PromotionDecision) -> dict[str, Any]:
    identity = str(artifact.get("forecast_identity") or "")
    return {
        "forecast_identity": identity,
        "forecast_identity_status": "approved_candidate",
        "scoring_hash": str(artifact.get("scoring_hash") or ""),
        "evaluate": decision.as_dict(),
        "source_artifact": {
            k: artifact[k]
            for k in sorted(artifact)
            if k not in {"write_pick_dispatch", "production_live"}
        },
        "writes_pick_dispatch": False,
    }


def decision_fingerprint(body: dict[str, Any]) -> str:
    import hashlib

    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def write_authorized_decision(
    artifact: dict[str, Any],
    *,
    dest_dir: Path | None = None,
) -> dict[str, Any]:
    """Persist a fingerprint-bound approval. Never writes pick_dispatch. Does not register itself."""
    from ppr_engine.board_contract import INCUMBENT_IDENTITY
    from ppr_engine.paths import OUTPUT_DIR, ensure_dirs

    identity = str(artifact.get("forecast_identity") or "")
    if not identity or identity == INCUMBENT_IDENTITY:
        raise PromotionAuthorizationError(
            "promotion decisions are for non-incumbent identities only"
        )
    decision = evaluate(artifact)
    if not decision.promotable:
        raise PromotionAuthorizationError(
            f"evaluate() denied authorization: failed={decision.as_dict().get('failed_bars')}"
        )
    body = _decision_body(artifact, decision)
    fp = decision_fingerprint(body)
    rec = {
        **body,
        "decision_id": fp,
        "payload_sha256": fp,
        "authorized_at_utc": None,
    }
    ensure_dirs()
    out_dir = Path(dest_dir) if dest_dir is not None else (OUTPUT_DIR / "promotion_decisions")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{fp}.json"
    path.write_text(json.dumps(rec, indent=2, default=str) + "\n")
    rec["decision_artifact"] = str(path)
    return rec


def verify_authorized_decision(
    decision_id: str,
    *,
    expected_identity: str,
    decision_path: Path | None = None,
    registry_path: Path | None = None,
) -> tuple[bool, str]:
    """Recompute fingerprint, re-evaluate payload, require known decision_id in registry."""
    from ppr_engine.board_contract import INCUMBENT_IDENTITY, load_identity_registry
    from ppr_engine.paths import OUTPUT_DIR

    if not decision_id:
        return False, "missing decision_id"
    if expected_identity == INCUMBENT_IDENTITY:
        return False, "incumbent must not use a promotion decision"
    registry = load_identity_registry(registry_path)
    allowed = {str(x) for x in (registry.get("approved_decision_ids") or [])}
    if decision_id not in allowed:
        return False, (
            f"decision_id {decision_id[:16]} is not in the approved_forecast_identities registry"
        )
    path = Path(decision_path) if decision_path else (OUTPUT_DIR / "promotion_decisions" / f"{decision_id}.json")
    if not path.exists():
        return False, f"promotion decision artifact missing: {path}"
    try:
        rec = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False, "promotion decision artifact unreadable"
    if not isinstance(rec, dict):
        return False, "promotion decision artifact is not an object"
    stored_id = str(rec.get("decision_id") or "")
    stored_hash = str(rec.get("payload_sha256") or "")
    body = {k: rec[k] for k in rec if k not in {"decision_id", "payload_sha256", "decision_artifact", "authorized_at_utc"}}
    got = decision_fingerprint(body)
    if stored_id != decision_id or stored_hash != got or got != decision_id:
        return False, "promotion decision fingerprint mismatch (mutated or hand-authored body)"
    if str(rec.get("forecast_identity") or "") != expected_identity:
        return False, "promotion decision identity does not match board forecast_identity"
    if rec.get("writes_pick_dispatch") is not False:
        return False, "promotion decision must not write pick_dispatch"
    source = rec.get("source_artifact")
    if not isinstance(source, dict):
        return False, "promotion decision missing source_artifact"
    source = dict(source)
    source.setdefault("forecast_identity", expected_identity)
    source["production_live"] = False
    source["write_pick_dispatch"] = False
    decision = evaluate(source)
    if not decision.promotable:
        return False, "re-evaluate() of promotion source_artifact is not promotable"
    return True, "ok"


def run_promotion_eval(*, artifact_path: str | None = None, v6a: bool = False) -> dict[str, Any]:
    from ppr_engine.paths import OUTPUT_DIR, ensure_dirs

    ensure_dirs()
    if artifact_path:
        decision = evaluate_path(artifact_path)
    elif v6a:
        decision = evaluate(artifact_from_v6a_csvs(OUTPUT_DIR))
    else:
        decision = evaluate({})
    payload = decision.as_dict()
    out = OUTPUT_DIR / "promotion_eval.json"
    out.write_text(json.dumps(payload, indent=2, default=str))
    print(
        f"  promotion {payload['artifact_name']}: promotable={payload['promotable']} "
        f"default={payload['default']} failed={payload['failed_bars']}"
    )
    print("  writes_pick_dispatch=false (hard)")
    return payload
