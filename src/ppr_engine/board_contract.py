"""Pick-board authorization contract. Fail-closed provenance for ppr-engine pick.

Does not import pick_dispatch, draft_score, apply_2026, or FSE modules.
Does not write score-bearing columns. Does not refresh remote data.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ppr_engine.paths import CACHE_DIR, CONFIG_DIR, OUTPUT_DIR, ROOT
from ppr_engine.scoring_spec import LOCKED_HASH, SCORING_SPEC_VERSION, scoring_hash

ARTIFACT_SCHEMA_VERSION = "board_contract_v1"
ARTIFACT_TYPE = "season_ppr_board"
INCUMBENT_IDENTITY = "prior_ppg_x_bins"
RIDGE_DISPLAY_IDENTITY = "ridge_x_bins"
REQUIRED_INCUMBENT_FINGERPRINT = (
    "1d63299d62e5e625c66aec8ac1fd159f8b3377c36dd2c8f6b61a6661c2093379"
)
INCUMBENT_LOCK_PATH = CONFIG_DIR / "incumbent_forecast_lock.json"
REGISTRY_PATH = CONFIG_DIR / "approved_forecast_identities.json"

FORECAST_IDENTITY_STATUS = frozenset(
    {"incumbent", "approved_candidate", "display_only", "research_only", "legacy_unverified"}
)
PICK_ELIGIBLE_STATUSES = frozenset({"incumbent", "approved_candidate"})
PROMOTION_STATUS = frozenset(
    {"incumbent_locked", "approved", "not_approved", "not_applicable"}
)
INJURY_STATUS = frozenset({"fetched_empty", "usable", "stale", "missing", "unknown"})
DEPTH_STATUS = frozenset(
    {"stale", "stale_max_season_2024", "usable", "missing", "unknown"}
)
ROSTER_STATUS = frozenset({"label_only", "usable", "stale", "missing", "unknown"})
ADP_STATUS = frozenset({"fresh", "stale_over_72h", "missing", "unknown"})

SCORE_BEARING = frozenset(
    {
        "e_ppg",
        "e_games",
        "e_points",
        "e_ppg_z",
        "p_model",
        "p_elite",
        "health_factor",
        "production_e_ppg",
        "production_e_games",
        "production_e_points",
    }
)


class BoardContractError(SystemExit):
    """Fail-closed pick/board contract violation."""


class IncumbentUnavailable(BoardContractError):
    """Incumbent prior_ppg × bins cannot be built; ridge fallback is forbidden."""


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    manifest: dict[str, Any] | None = None
    board_path: str = ""
    pick_eligible: bool = False

    def raise_if_blocked(self) -> None:
        if self.ok:
            return
        lines = ["PICK BLOCKED:"] + [f"  - {e}" for e in self.errors]
        raise BoardContractError("\n".join(lines))


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_ts(v: Any) -> datetime | None:
    if v is None or v == "":
        return None
    ts = pd.Timestamp(v)
    if pd.isna(ts):
        return None
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.to_pydatetime()


def canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def fingerprint_payload(payload: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative_to_root(path: Path) -> str:
    p = Path(path).resolve()
    try:
        rel = p.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        rel = p.as_posix()
    return rel


def manifest_path_for(board_path: Path) -> Path:
    board_path = Path(board_path)
    return board_path.with_name(board_path.name + ".manifest.json")


def load_incumbent_lock(path: Path | None = None) -> dict[str, Any]:
    p = path or INCUMBENT_LOCK_PATH
    if not p.exists():
        raise BoardContractError(f"missing incumbent lock: {p}")
    data = json.loads(p.read_text())
    if not isinstance(data, dict):
        raise BoardContractError("incumbent lock is not an object")
    got = fingerprint_payload(data)
    if got != REQUIRED_INCUMBENT_FINGERPRINT:
        raise BoardContractError(
            f"incumbent lock fingerprint mismatch: got={got} required={REQUIRED_INCUMBENT_FINGERPRINT}"
        )
    if data.get("forecast_identity") != INCUMBENT_IDENTITY:
        raise BoardContractError("incumbent lock identity is not prior_ppg_x_bins")
    if data.get("scoring_lock_hash") != LOCKED_HASH:
        raise BoardContractError("incumbent lock scoring hash mismatch")
    return data


def load_identity_registry(path: Path | None = None) -> dict[str, Any]:
    p = path or REGISTRY_PATH
    if not p.exists():
        return {"schema_version": "approved_forecast_identities_v1", "approved_decision_ids": []}
    data = json.loads(p.read_text())
    if not isinstance(data, dict):
        return {"approved_decision_ids": []}
    data.setdefault("approved_decision_ids", [])
    return data


def assign_incumbent_and_ridge_display(
    board: pd.DataFrame,
    ridge: pd.Series,
    *,
    prior_col: str | None = None,
) -> pd.DataFrame:
    """Set production e_ppg from prior PPG. Store ridge as display-only. No ridge fallback."""
    out = board.copy()
    out["ridge_display_e_ppg"] = pd.to_numeric(ridge, errors="coerce")
    col = prior_col
    if col is None:
        for c in ("ppg", "ppg_prior", "prev_ppg"):
            if c in out.columns:
                col = c
                break
    if col is None:
        raise IncumbentUnavailable(
            "APPLY BLOCKED: incumbent prior_ppg column missing; refusing ridge fallback."
        )
    prior = pd.to_numeric(out[col], errors="coerce")
    if int(prior.notna().sum()) == 0:
        raise IncumbentUnavailable(
            "APPLY BLOCKED: incumbent prior_ppg is empty; refusing ridge fallback."
        )
    out["e_ppg"] = prior
    out["production_forecast_identity"] = INCUMBENT_IDENTITY
    out["pick_uses_production_identity"] = True
    return out


def attach_identity_aliases(board: pd.DataFrame) -> pd.DataFrame:
    """Copy production columns and ridge×bins display points. Same e_games bins."""
    out = board.copy()
    e_ppg = pd.to_numeric(out.get("e_ppg"), errors="coerce")
    e_games = pd.to_numeric(out.get("e_games"), errors="coerce")
    ridge = pd.to_numeric(out.get("ridge_display_e_ppg"), errors="coerce")
    out["production_e_ppg"] = e_ppg
    out["production_e_games"] = e_games
    out["production_e_points"] = e_ppg.fillna(0) * e_games.fillna(0)
    out["ridge_display_e_games"] = e_games
    out["ridge_display_e_points"] = ridge.fillna(0) * e_games.fillna(0)
    if "e_points" not in out.columns:
        out["e_points"] = out["production_e_points"]
    return out


def inspect_data_health(
    *,
    n_teams: int = 8,
    now: datetime | None = None,
    fse_context_path: Path | None = None,
) -> dict[str, Any]:
    """Read local artifacts only. Empty injuries are not health."""
    now = now or utc_now()
    injury_status = "unknown"
    inj_path = CACHE_DIR / "injuries_2026.parquet"
    if not inj_path.exists():
        injury_status = "missing"
    else:
        try:
            inj = pd.read_parquet(inj_path)
            injury_status = "fetched_empty" if inj.empty else "usable"
        except Exception:  # noqa: BLE001
            injury_status = "unknown"

    depth_status = "unknown"
    dc_path = CACHE_DIR / "depth_charts.parquet"
    if not dc_path.exists():
        depth_status = "missing"
    else:
        try:
            seasons = pd.to_numeric(pd.read_parquet(dc_path, columns=["season"])["season"], errors="coerce")
            mx = int(seasons.max()) if seasons.notna().any() else None
            if mx is None:
                depth_status = "unknown"
            elif mx <= 2024:
                depth_status = "stale_max_season_2024"
            else:
                depth_status = "usable"
        except Exception:  # noqa: BLE001
            depth_status = "unknown"

    roster_status = "label_only"
    if not (CACHE_DIR / "rosters.parquet").exists():
        roster_status = "missing"

    adp_status = "unknown"
    adp_reason = ""
    try:
        from ppr_engine.adp_snapshots import freshness_state

        st = freshness_state(n_teams, now=now)
        if st.get("block"):
            adp_status = "stale_over_72h"
        elif not st.get("ok") and st.get("reason") == "no ADP snapshot":
            adp_status = "missing"
        else:
            adp_status = "fresh"
        adp_reason = str(st.get("reason") or "")
    except Exception as exc:  # noqa: BLE001
        adp_status = "unknown"
        adp_reason = str(exc)

    fse_attached = False
    fse_score = False
    fse_pick = False
    fse_path = fse_context_path or (OUTPUT_DIR / "draft_prep_fse_context.csv")
    if fse_path.exists() and fse_path.stat().st_size > 0:
        fse_attached = True
        try:
            ctx = pd.read_csv(fse_path)
            if "score_changed_by_fse" in ctx.columns:
                fse_score = bool(pd.Series(ctx["score_changed_by_fse"]).astype(str).str.lower().isin(["true", "1"]).any())
            if "pick_changed_by_fse" in ctx.columns:
                fse_pick = bool(pd.Series(ctx["pick_changed_by_fse"]).astype(str).str.lower().isin(["true", "1"]).any())
        except Exception:  # noqa: BLE001
            pass

    source_manifest = ""
    ingest = CACHE_DIR / "ingest_manifest.json"
    if ingest.exists():
        source_manifest = relative_to_root(ingest)

    return {
        "injury_status": injury_status,
        "depth_chart_status": depth_status,
        "roster_status": roster_status,
        "adp_status": adp_status,
        "adp_reason": adp_reason,
        "source_manifest": source_manifest,
        "fse_attached": fse_attached,
        "fse_score_changed": fse_score,
        "fse_pick_changed": fse_pick,
        "fse_context_artifact": relative_to_root(fse_path) if fse_attached else "",
        "injury_overlay_production": False,
        "depth_chart_overlay_production": False,
        "interval_status": "uncalibrated",
    }


def build_manifest(
    *,
    board_path: Path,
    board_sha256: str,
    forecast_identity: str,
    forecast_identity_status: str,
    pick_eligible: bool,
    pick_eligibility_reason: str,
    created_at_utc: datetime,
    as_of_utc: datetime,
    prediction_columns: dict[str, str],
    promotion: dict[str, Any],
    data_health: dict[str, Any],
    forecast_identity_version: str,
    n_rows: int,
) -> dict[str, Any]:
    lock = load_incumbent_lock()
    fse_attached = bool(data_health.get("fse_attached"))
    fse_score = bool(data_health.get("fse_score_changed"))
    fse_pick = bool(data_health.get("fse_pick_changed"))
    if pick_eligible and (fse_score or fse_pick):
        raise BoardContractError(
            "refusing pick-eligible manifest: FSE score/pick change flags are true"
        )
    rel = relative_to_root(board_path)
    body = {
        "artifact_type": ARTIFACT_TYPE,
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "board_path": rel,
        "board_sha256": board_sha256,
        "n_rows": int(n_rows),
        "created_at_utc": created_at_utc.astimezone(timezone.utc).isoformat(),
        "as_of_utc": as_of_utc.astimezone(timezone.utc).isoformat(),
        "scoring_lock_id": SCORING_SPEC_VERSION,
        "scoring_lock_hash": scoring_hash(),
        "forecast_identity": forecast_identity,
        "forecast_identity_version": forecast_identity_version,
        "forecast_identity_status": forecast_identity_status,
        "prediction_columns": dict(prediction_columns),
        "benchmark_reference": {
            "metric": lock.get("metric") or "mae",
            "value": lock.get("mae"),
            "evaluation_artifact": lock.get("evaluation_artifact"),
            "evaluation_as_of_policy": lock.get("evaluation_as_of_policy"),
        },
        "promotion": dict(promotion),
        "data_health": {
            "injury_status": data_health.get("injury_status") or "unknown",
            "depth_chart_status": data_health.get("depth_chart_status") or "unknown",
            "roster_status": data_health.get("roster_status") or "label_only",
            "adp_status": data_health.get("adp_status") or "unknown",
            "source_manifest": data_health.get("source_manifest") or "",
        },
        "label_layers": {
            "fse_attached": fse_attached,
            "fse_score_changed": False,
            "fse_pick_changed": False,
            "fse_claims_are_official_confirmation": False,
            "fse_context_artifact": data_health.get("fse_context_artifact") or "",
            "injury_overlay_production": False,
            "depth_chart_overlay_production": False,
        },
        "interval_status": "uncalibrated",
        "draftscore_title_advantage": "unproven_ci_includes_zero",
        "pick_eligible": bool(pick_eligible),
        "pick_eligibility_reason": pick_eligibility_reason,
        "incumbent_lock_id": lock.get("lock_id"),
        "incumbent_lock_fingerprint": REQUIRED_INCUMBENT_FINGERPRINT,
    }
    return body


def write_manifest(path: Path, manifest: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    return path


def write_board_with_manifest(
    board: pd.DataFrame,
    board_path: Path,
    *,
    forecast_identity: str,
    forecast_identity_status: str,
    pick_eligible: bool,
    pick_eligibility_reason: str,
    prediction_columns: dict[str, str] | None = None,
    promotion: dict[str, Any] | None = None,
    created_at_utc: datetime | None = None,
    as_of_utc: datetime | None = None,
    data_health: dict[str, Any] | None = None,
    n_teams: int = 8,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Serialize board bytes then bind a sidecar manifest to that SHA-256."""
    board_path = Path(board_path)
    board_path.parent.mkdir(parents=True, exist_ok=True)
    board.to_csv(board_path, index=False)
    sha = sha256_file(board_path)
    created = created_at_utc or utc_now()
    as_of = as_of_utc or created
    health = data_health if data_health is not None else inspect_data_health(n_teams=n_teams, now=now or created)
    cols = prediction_columns or {"e_ppg": "e_ppg", "e_games": "e_games", "e_points": "e_points"}
    lock = load_incumbent_lock()
    promo = promotion or {
        "required": forecast_identity_status != "incumbent",
        "status": "incumbent_locked" if forecast_identity_status == "incumbent" else "not_approved",
        "decision_id": None,
        "decision_artifact": None,
        "authorized_by": "config/incumbent_forecast_lock.json" if forecast_identity_status == "incumbent" else None,
        "authorized_at_utc": None,
    }
    man = build_manifest(
        board_path=board_path,
        board_sha256=sha,
        forecast_identity=forecast_identity,
        forecast_identity_status=forecast_identity_status,
        pick_eligible=pick_eligible,
        pick_eligibility_reason=pick_eligibility_reason,
        created_at_utc=created,
        as_of_utc=as_of,
        prediction_columns=cols,
        promotion=promo,
        data_health=health,
        forecast_identity_version=str(lock.get("forecast_identity_version") or forecast_identity),
        n_rows=int(len(board)),
    )
    write_manifest(manifest_path_for(board_path), man)
    return man


def apply_production_columns(board: pd.DataFrame, manifest: dict[str, Any]) -> pd.DataFrame:
    """Copy manifest-declared prediction columns onto e_ppg / e_games / e_points."""
    mapping = manifest.get("prediction_columns") or {}
    out = board.copy()
    for dest in ("e_ppg", "e_games", "e_points"):
        src = mapping.get(dest) or dest
        if src not in out.columns:
            raise BoardContractError(f"mapped prediction column {dest!r} <- {src!r} is missing")
        if src != dest:
            out[dest] = out[src]
    return out


def _add_data_health_warnings(result: ValidationResult, man: dict[str, Any]) -> None:
    dh = man.get("data_health") or {}
    inj = str(dh.get("injury_status") or "")
    if inj in {"fetched_empty", "missing", "stale", "unknown"}:
        result.warnings.append(
            "DATA HEALTH: injuries_2026 status="
            + inj
            + " — this is NOT a health/cleared/available certificate. "
            "Empty or missing official injury input cannot assert players are healthy."
        )
    dc = str(dh.get("depth_chart_status") or "")
    if dc in {"stale", "stale_max_season_2024", "missing", "unknown"}:
        result.warnings.append(
            "DATA HEALTH: depth_chart_status="
            + dc
            + " — not 2026 depth-chart truth; blocked as a numeric role feature."
        )
    adp = str(dh.get("adp_status") or "")
    if adp == "stale_over_72h":
        result.warnings.append(
            "DATA HEALTH: ADP is stale over the 72-hour policy (ADP-aware pick is blocked)."
        )
    elif adp in {"missing", "unknown"}:
        result.warnings.append(f"DATA HEALTH: ADP status={adp}.")
    if str(dh.get("roster_status") or "") == "label_only":
        result.warnings.append("DATA HEALTH: roster/draft-pick fields are labels only, not score inputs.")
    result.warnings.append(
        "INTERVALS: interval_status=uncalibrated — not confidence, probability, or guaranteed P10/P90 coverage."
    )
    result.warnings.append(
        "DraftScore title advantage vs ADP is unproven (title CIs include zero). Navigation context only."
    )
    ll = man.get("label_layers") or {}
    if ll.get("fse_attached"):
        result.warnings.append(
            "FSE: label-only context attached. score_changed_by_fse=false, pick_changed_by_fse=false. "
            "Captions are not official confirmation and are not independent consensus."
        )
    else:
        result.warnings.append("FSE: not attached to this board.")


def validate_pick_board_contract(
    board_path: Path | str,
    manifest_path: Path | str | None = None,
    requested_as_of: datetime | str | None = None,
    now_utc: datetime | None = None,
    *,
    registry_path: Path | None = None,
    adp_aware: bool = True,
    n_teams: int = 8,
) -> ValidationResult:
    board_path = Path(board_path)
    man_path = Path(manifest_path) if manifest_path else manifest_path_for(board_path)
    now = now_utc or utc_now()
    req_as_of = _parse_ts(requested_as_of) if requested_as_of is not None else now
    result = ValidationResult(ok=False, board_path=str(board_path))

    if not board_path.exists():
        result.errors.append(f"board file does not exist: {board_path}")
        return result
    if not man_path.exists():
        result.errors.append(
            f"manifest absent ({man_path}). Legacy/unverified boards are not pick-eligible. "
            "Run board-audit, then build an authorized incumbent board via apply-2026."
        )
        return result
    try:
        man = json.loads(man_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        result.errors.append(f"manifest unreadable/malformed: {exc}")
        return result
    if not isinstance(man, dict):
        result.errors.append("manifest is not an object")
        return result
    result.manifest = man

    if man.get("artifact_schema_version") != ARTIFACT_SCHEMA_VERSION:
        result.errors.append(
            f"unsupported artifact_schema_version {man.get('artifact_schema_version')!r} "
            f"(required {ARTIFACT_SCHEMA_VERSION})"
        )
    if man.get("artifact_type") != ARTIFACT_TYPE:
        result.errors.append(f"artifact_type {man.get('artifact_type')!r} != {ARTIFACT_TYPE}")

    rel = str(man.get("board_path") or "")
    if not rel:
        result.errors.append("manifest board_path is empty")
    else:
        declared = Path(rel)
        if not declared.is_absolute():
            declared = (ROOT / rel)
        try:
            if declared.resolve() != board_path.resolve():
                result.errors.append(
                    f"manifest board_path {rel} does not bind to {board_path}"
                )
        except Exception:  # noqa: BLE001
            result.errors.append("manifest board_path could not be resolved")

    want_sha = str(man.get("board_sha256") or "")
    got_sha = sha256_file(board_path)
    if want_sha != got_sha:
        result.errors.append(
            f"board SHA-256 mismatch: manifest={want_sha[:16] or 'missing'} file={got_sha[:16]}"
        )

    if man.get("scoring_lock_id") != SCORING_SPEC_VERSION:
        result.errors.append(
            f"scoring lock id mismatch: {man.get('scoring_lock_id')!r} != {SCORING_SPEC_VERSION}"
        )
    if man.get("scoring_lock_hash") != LOCKED_HASH or scoring_hash() != LOCKED_HASH:
        result.errors.append(
            f"scoring lock hash mismatch: manifest={man.get('scoring_lock_hash')} "
            f"required={LOCKED_HASH} runtime={scoring_hash()}"
        )

    identity = str(man.get("forecast_identity") or "")
    status = str(man.get("forecast_identity_status") or "")
    if not identity:
        result.errors.append("forecast identity missing")
    if status not in FORECAST_IDENTITY_STATUS:
        result.errors.append(f"forecast_identity_status {status!r} is missing or unsupported")
    if status in {"display_only", "research_only", "legacy_unverified"}:
        result.errors.append(
            f"board forecast identity is {identity} with status {status}. "
            "This identity has no approved promotion decision and cannot be used for a pick recommendation. "
            "Use an incumbent-authorized board or run board-audit for details."
        )
    if status not in PICK_ELIGIBLE_STATUSES:
        result.errors.append(f"forecast_identity_status {status!r} is not incumbent or approved_candidate")

    if status == "incumbent":
        try:
            lock = load_incumbent_lock()
        except BoardContractError as exc:
            result.errors.append(str(exc).replace("missing incumbent lock", "incumbent lock invalid", 1) if False else str(exc))
            lock = {}
        if identity != INCUMBENT_IDENTITY:
            result.errors.append(
                f"incumbent status requires identity {INCUMBENT_IDENTITY}, got {identity}"
            )
        if man.get("incumbent_lock_fingerprint") != REQUIRED_INCUMBENT_FINGERPRINT:
            result.errors.append("incumbent lock fingerprint on manifest does not match checked-in lock")
        promo = man.get("promotion") or {}
        if promo.get("status") != "incumbent_locked":
            result.errors.append("incumbent board requires promotion.status=incumbent_locked")
        if lock and man.get("incumbent_lock_id") != lock.get("lock_id"):
            result.errors.append("incumbent_lock_id does not match checked-in lock")
    elif status == "approved_candidate":
        promo = man.get("promotion") or {}
        if not promo.get("required"):
            result.errors.append("approved_candidate requires promotion.required=true")
        if promo.get("status") != "approved":
            result.errors.append("approved_candidate requires promotion.status=approved")
        decision_id = str(promo.get("decision_id") or "")
        if not decision_id:
            result.errors.append("approved_candidate missing promotion.decision_id")
        else:
            from ppr_engine.promotion import verify_authorized_decision

            dec_path = promo.get("decision_artifact")
            ok_dec, why = verify_authorized_decision(
                decision_id,
                expected_identity=identity,
                decision_path=Path(dec_path) if dec_path else None,
                registry_path=registry_path,
            )
            if not ok_dec:
                result.errors.append(why)

    mapping = man.get("prediction_columns")
    if not isinstance(mapping, dict) or not mapping:
        result.errors.append("prediction_columns mapping is absent")
    else:
        try:
            df_head = pd.read_csv(board_path, nrows=1)
            cols = set(df_head.columns)
            for dest in ("e_ppg", "e_games", "e_points"):
                src = mapping.get(dest)
                if not src:
                    result.errors.append(f"prediction_columns missing {dest}")
                elif src not in cols:
                    result.errors.append(f"prediction column {dest} maps to missing {src}")
        except Exception as exc:  # noqa: BLE001
            result.errors.append(f"could not read board columns: {exc}")

    if man.get("pick_eligible") is not True:
        result.errors.append(
            f"pick_eligible is {man.get('pick_eligible')!r}: {man.get('pick_eligibility_reason') or 'not eligible'}"
        )

    as_of = _parse_ts(man.get("as_of_utc"))
    if as_of is None:
        result.errors.append("as_of_utc missing or unparseable")
    else:
        if as_of > now:
            result.errors.append("as_of_utc is in the future relative to now_utc")
        if req_as_of is not None and as_of.date() > req_as_of.date():
            result.errors.append("board as_of_utc is after requested as-of")

    ll = man.get("label_layers") or {}
    if ll.get("fse_score_changed") or ll.get("fse_pick_changed"):
        result.errors.append("FSE indicates score or pick mutation; pick-eligible boards must be label-only")
    if ll.get("injury_overlay_production") or ll.get("depth_chart_overlay_production"):
        result.errors.append("production injury/depth overlay is enabled without approved overlay provenance")

    if adp_aware:
        live = inspect_data_health(n_teams=n_teams, now=now)
        live_adp = str(live.get("adp_status") or "")
        if live_adp == "stale_over_72h":
            result.errors.append(
                "ADP-aware pick blocked: ADP is stale over the 72-hour policy. "
                "--allow-stale is not a contract bypass."
            )
        elif live_adp in {"missing", "unknown"}:
            result.errors.append(f"ADP-aware pick blocked: ADP status={live_adp}.")

    _add_data_health_warnings(result, man)

    result.ok = len(result.errors) == 0
    result.pick_eligible = result.ok
    return result


def format_validation_report(result: ValidationResult, *, for_pick: bool = False) -> str:
    lines = []
    man = result.manifest or {}
    if result.ok:
        lines.append("BOARD CONTRACT: pick-eligible" if for_pick else "BOARD CONTRACT: valid")
    else:
        lines.append("PICK BLOCKED:" if for_pick else "BOARD CONTRACT: not pick-eligible")
        for e in result.errors:
            lines.append(f"  ERROR: {e}")
    if man:
        lines.append(f"Board: {result.board_path}")
        sha = str(man.get('board_sha256') or "")
        lines.append(f"Board SHA-256 prefix: {sha[:16]}")
        lines.append(f"Scoring lock: {man.get('scoring_lock_id')} / {man.get('scoring_lock_hash')}")
        lines.append(
            f"Forecast identity: {man.get('forecast_identity')} "
            f"({man.get('forecast_identity_status')})"
        )
        lines.append(f"Prediction columns: {json.dumps(man.get('prediction_columns') or {})}")
        lines.append(f"as_of_utc: {man.get('as_of_utc')}")
        promo = man.get("promotion") or {}
        lines.append(
            f"Authorization: status={promo.get('status')} "
            f"decision_id={promo.get('decision_id')} "
            f"lock={man.get('incumbent_lock_id')}"
        )
        lines.append(
            "FSE commentary and label-only annotations did not change this ranking/recommendation."
        )
    for w in result.warnings:
        lines.append(f"  WARNING: {w}")
    return "\n".join(lines)


def audit_board(
    board_path: Path | str,
    manifest_path: Path | str | None = None,
    *,
    now_utc: datetime | None = None,
    requested_as_of: datetime | str | None = None,
) -> ValidationResult:
    """Read-only inspection. Does not write a manifest, board, cache, or pick."""
    return validate_pick_board_contract(
        board_path,
        manifest_path,
        requested_as_of=requested_as_of,
        now_utc=now_utc,
        adp_aware=True,
    )
