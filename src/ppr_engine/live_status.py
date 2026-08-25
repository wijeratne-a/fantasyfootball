"""Versioned, evidence-weighted live availability overlay. Spec A is frozen."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from ppr_engine.config import APPLY_SEASON, LIVE_OVERLAY_POLICY, LIVE_OVERLAY_PRODUCTION
from ppr_engine.names import norm_name
from ppr_engine.paths import DATA_DIR, OUTPUT_DIR, ensure_dirs

OVERRIDE_PATH = DATA_DIR / "injury_overrides.csv"
GATE_PATH = OUTPUT_DIR / "overlay_gate.json"

# Reviewable season-level availability presets (17-game). Not hard-coded truth.
STATUS_PRESETS: dict[str, dict[str, Any]] = {
    "out": {"health_mult": 0.65, "role_mult": 1.0, "e_games_mid": 11.0},
    "doubtful": {"health_mult": 0.85, "role_mult": 1.0, "e_games_mid": 14.5},
    "questionable": {"health_mult": 0.94, "role_mult": 1.0, "e_games_mid": 15.5},
    "pup": {"health_mult": 0.70, "role_mult": 0.95, "e_games_mid": 12.0},
    "ir": {"health_mult": 0.50, "role_mult": 0.95, "e_games_mid": 8.5},
    "haircut": {"health_mult": 1.0, "role_mult": 1.0, "e_games_mid": None},
    "suspension": {"health_mult": 1.0, "role_mult": 1.0, "e_games_mid": None},
    "legal": {"health_mult": 1.0, "role_mult": 1.0, "e_games_mid": None},
}

INJURY_CLASSES = {"injury", "pup", "ir", "out", "doubtful", "questionable"}
NON_INJURY_CLASSES = {"suspension", "off_field_risk", "legal"}

SOURCE_TIER = {
    "nfl_official": 1,
    "team_report": 1,
    "nflverse": 1,
    "verified": 2,
    "reputable_outlet": 2,
    "beat": 3,
    "manual": 3,
    "rumor": 4,
}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_ts(v) -> datetime | None:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    s = str(v).strip()
    if not s or s.lower() in ("nan", "none", ""):
        return None
    ts = pd.to_datetime(s, utc=True, errors="coerce")
    if pd.isna(ts):
        return None
    if getattr(ts, "tzinfo", None) is None:
        ts = ts.tz_localize("UTC")
    return ts.to_pydatetime()


def load_overlay_gate() -> dict:
    if not GATE_PATH.exists():
        return {
            "production": bool(LIVE_OVERLAY_PRODUCTION),
            "policy": LIVE_OVERLAY_POLICY,
            "passed": False,
            "reason": "no overlay_gate.json",
        }
    try:
        return json.loads(GATE_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return {"production": False, "policy": "off", "passed": False, "reason": "unreadable gate"}


def write_overlay_gate(payload: dict) -> None:
    ensure_dirs()
    GATE_PATH.write_text(json.dumps(payload, indent=2, default=str))


def overlay_columns() -> list[str]:
    return [
        "season",
        "player_id",
        "name",
        "team",
        "position",
        "status",
        "availability_class",
        "health_mult",
        "expected_games_low",
        "expected_games_mid",
        "expected_games_high",
        "role_mult",
        "confidence",
        "source_type",
        "source_url",
        "source_published_at",
        "as_of",
        "expires_at",
        "analyst_note",
        "review_status",
    ]


def empty_overlay() -> pd.DataFrame:
    return pd.DataFrame(columns=overlay_columns())


def load_overrides(path=None) -> pd.DataFrame:
    p = path or OVERRIDE_PATH
    if not p.exists():
        return empty_overlay()
    df = pd.read_csv(p)
    for c in overlay_columns():
        if c not in df.columns:
            df[c] = pd.NA
    return df


DISPLAY_REVIEW_STATUSES = {"draft-ready", "needs_review"}
BLOCKING_LIVE_STATUSES = {"out", "pup", "ir", "suspension"}
ADP_ONLY_LIVE_STATUSES = {"questionable", "doubtful"}
ANNOTATION_LIVE_STATUSES = {"haircut", "legal"}


def _time_valid_mask(df: pd.DataFrame, as_of: datetime | None = None) -> pd.Series:
    as_of = as_of or utc_now()
    exp = df["expires_at"].map(parse_ts) if "expires_at" in df.columns else pd.Series([None] * len(df), index=df.index)
    asof_row = df["as_of"].map(parse_ts) if "as_of" in df.columns else pd.Series([None] * len(df), index=df.index)
    not_expired = exp.map(lambda t: t is None or t >= as_of)
    not_future = asof_row.map(lambda t: t is None or t <= as_of)
    return not_expired & not_future


def _active_mask(df: pd.DataFrame, as_of: datetime | None = None, *, display: bool = False) -> pd.Series:
    status = df["review_status"].astype(str).str.lower().str.strip()
    if display:
        visible = status.isin(DISPLAY_REVIEW_STATUSES) | status.eq("") | status.eq("nan")
    else:
        visible = status.eq("draft-ready")
    return visible & _time_valid_mask(df, as_of)


def classify_live_effect(status: str, review_status: str, *, production: bool = False) -> str:
    st = str(status or "").lower().strip()
    rev = str(review_status or "").lower().strip()
    if st in BLOCKING_LIVE_STATUSES:
        return "manual_decision_required"
    if st in ADP_ONLY_LIVE_STATUSES:
        return "manual_decision_required"
    if rev == "needs_review" or st in ANNOTATION_LIVE_STATUSES:
        return "annotation_only"
    if production and rev == "draft-ready":
        return "approved_availability_adjustment"
    return "annotation_only"


def live_pick_action(status: str, review_status: str, live_effect: str) -> str:
    """BLOCKED | ADP_ONLY | ANNOTATION | NONE for pick protocol."""
    st = str(status or "").lower().strip()
    if st in BLOCKING_LIVE_STATUSES:
        return "BLOCKED"
    if str(live_effect) == "manual_decision_required" or st in ADP_ONLY_LIVE_STATUSES:
        return "ADP_ONLY"
    if st or str(review_status or "").lower() == "needs_review":
        return "ANNOTATION"
    return "NONE"


def active_overrides(
    df: pd.DataFrame | None = None,
    *,
    season: int | None = None,
    as_of: datetime | None = None,
    policy: str | None = None,
    display: bool = False,
) -> pd.DataFrame:
    raw = df if df is not None else load_overrides()
    if raw is None or raw.empty:
        return empty_overlay()
    out = raw.copy()
    if season is not None and "season" in out.columns:
        out = out[pd.to_numeric(out["season"], errors="coerce") == int(season)]
    out = out[_active_mask(out, as_of, display=display)]
    pol = str(policy or load_overlay_gate().get("policy") or LIVE_OVERLAY_POLICY).lower()
    out["_tier"] = out["source_type"].astype(str).str.lower().map(lambda s: SOURCE_TIER.get(s, 3))
    aclass = out["availability_class"].astype(str).str.lower()
    if pol in ("off", "none"):
        return empty_overlay()
    if pol == "official":
        out = out[out["_tier"].eq(1) | aclass.isin(["pup", "ir", "suspension"])]
    elif pol in ("high_confidence", "official_high"):
        out = out[out["_tier"].le(2)]
    return out.drop(columns=["_tier"], errors="ignore")


def classify_report_status(status: object) -> str | None:
    s = str(status or "").strip().lower()
    if not s or s in ("nan", "none", "healthy", "probable"):
        return None
    if "pup" in s or "physically unable" in s:
        return "pup"
    if "injured reserve" in s or s == "ir" or "injured-reserve" in s:
        return "ir"
    if "out" in s:
        return "out"
    if "doubtful" in s:
        return "doubtful"
    if "questionable" in s:
        return "questionable"
    return None


def official_rows_from_injuries(
    injuries: pd.DataFrame,
    *,
    season: int,
    as_of: datetime | None,
    week_max: int | None = 1,
) -> pd.DataFrame:
    """Time-valid official labels from nflverse reports dated <= as_of."""
    if injuries is None or injuries.empty:
        return empty_overlay()
    df = injuries.copy()
    id_col = "gsis_id" if "gsis_id" in df.columns else ("player_id" if "player_id" in df.columns else None)
    if id_col is None:
        return empty_overlay()
    seas = pd.to_numeric(df.get("season"), errors="coerce")
    df = df[seas == int(season)]
    if week_max is not None and "week" in df.columns:
        wk = pd.to_numeric(df["week"], errors="coerce")
        df = df[wk.isna() | wk.le(week_max)]
    if as_of is not None and "date_modified" in df.columns:
        dt = pd.to_datetime(df["date_modified"], utc=True, errors="coerce")
        df = df[dt.notna() & (dt <= pd.Timestamp(as_of))]
    if df.empty:
        return empty_overlay()
    mapped = df["report_status"].map(classify_report_status) if "report_status" in df.columns else None
    df = df.assign(_status=mapped)
    df = df[df["_status"].notna()]
    if df.empty:
        return empty_overlay()
    # Strongest label per player (out/ir/pup > doubtful > questionable)
    rank = {"ir": 0, "pup": 1, "out": 2, "doubtful": 3, "questionable": 4}
    df["_rank"] = df["_status"].map(rank).fillna(9)
    df = df.sort_values(["_rank", "date_modified"], ascending=[True, False])
    df = df.drop_duplicates(id_col, keep="first")
    rows = []
    for _, r in df.iterrows():
        st = str(r["_status"])
        preset = STATUS_PRESETS.get(st, STATUS_PRESETS["questionable"])
        aclass = "injury"
        if st in ("pup", "ir"):
            aclass = st
        # Official-only overlay excludes questionable unless policy is full.
        rows.append(
            {
                "season": int(season),
                "player_id": r.get(id_col),
                "name": r.get("full_name") or r.get("name"),
                "team": r.get("team"),
                "position": r.get("position") or r.get("pos"),
                "status": st,
                "availability_class": aclass,
                "health_mult": preset["health_mult"],
                "expected_games_low": None,
                "expected_games_mid": preset.get("e_games_mid"),
                "expected_games_high": None,
                "role_mult": preset["role_mult"],
                "confidence": 0.9 if st in ("out", "ir", "pup") else 0.6,
                "source_type": "nflverse",
                "source_url": "nflverse injuries",
                "source_published_at": str(r.get("date_modified") or ""),
                "as_of": (as_of or utc_now()).isoformat(),
                "expires_at": None,
                "analyst_note": f"official {st}",
                "review_status": "draft-ready",
            }
        )
    return pd.DataFrame(rows)


def _apply_injury_multiplier(status: str, aclass: str, health_mult, role_mult) -> tuple[float, float, str]:
    """Injury multipliers only. Legal/suspension are tags, not health."""
    st = str(status or "").lower()
    ac = str(aclass or "").lower()
    if ac in NON_INJURY_CLASSES or st in ("legal", "suspension"):
        return 1.0, 1.0, ac if ac in NON_INJURY_CLASSES else st
    try:
        hm = float(health_mult)
    except (TypeError, ValueError):
        hm = float(STATUS_PRESETS.get(st, {}).get("health_mult", 1.0))
    try:
        rm = float(role_mult)
    except (TypeError, ValueError):
        rm = 1.0
    if not np.isfinite(hm):
        hm = 1.0
    if not np.isfinite(rm):
        rm = 1.0
    return float(np.clip(hm, 0.0, 1.0)), float(np.clip(rm, 0.0, 1.0)), ac or "injury"


def match_override_index(board: pd.DataFrame, overrides: pd.DataFrame) -> tuple[dict[Any, int], list[str]]:
    """player_id first, then name+pos. Returns board_index -> overlay row pos, unmatched names."""
    unmatched: list[str] = []
    mapping: dict[Any, int] = {}
    if overrides is None or overrides.empty or board.empty:
        return mapping, unmatched
    id_map = {}
    if "player_id" in board.columns:
        for i, pid in enumerate(overrides["player_id"].astype(str)):
            if pid and pid.lower() not in ("nan", "none", ""):
                id_map[pid] = i
        for idx, pid in board["player_id"].astype(str).items():
            if pid in id_map:
                mapping[idx] = id_map[pid]
    name_pos = {}
    ov_names = overrides["name"].map(norm_name)
    ov_pos = overrides["position"].astype(str).str.upper() if "position" in overrides.columns else pd.Series("", index=overrides.index)
    for i, (nk, pos) in enumerate(zip(ov_names, ov_pos)):
        if nk:
            name_pos[(nk, pos)] = i
            name_pos.setdefault((nk, ""), i)
    b_names = board["name"].map(norm_name) if "name" in board.columns else pd.Series("", index=board.index)
    b_pos = board["pos"].astype(str).str.upper() if "pos" in board.columns else pd.Series("", index=board.index)
    for idx, (nk, pos) in zip(board.index, zip(b_names, b_pos)):
        if idx in mapping:
            continue
        hit = name_pos.get((nk, pos))
        if hit is None:
            hit = name_pos.get((nk, ""))
        if hit is not None:
            mapping[idx] = hit
        else:
            # only log overlay names that never matched
            pass
    matched_ov = set(mapping.values())
    for i, row in overrides.reset_index(drop=True).iterrows():
        if i not in matched_ov:
            unmatched.append(str(row.get("name") or row.get("player_id") or i))
    return mapping, unmatched


def apply_live_status(
    board: pd.DataFrame,
    *,
    overrides: pd.DataFrame | None = None,
    injuries_current: pd.DataFrame | None = None,
    season: int | None = None,
    as_of: datetime | None = None,
    policy: str | None = None,
    production: bool | None = None,
) -> pd.DataFrame:
    """Attach live availability/role columns. Never boosts. Spec A p_model unchanged.

    Production scoring uses live multipliers only when the overlay gate passed.
    """
    out = board.copy()
    season = int(season if season is not None else APPLY_SEASON)
    gate = load_overlay_gate()
    pol = str(policy if policy is not None else gate.get("policy") or LIVE_OVERLAY_POLICY)
    prod = bool(gate.get("production")) if production is None else bool(production)
    if pol == "auto":
        pol = str(gate.get("policy") or "off")

    # Display includes needs_review. Scoring still draft-ready only, and only if the gate passed.
    display_pol = "full"
    score_pol = pol if (prod and pol not in ("off", "none")) else "off"
    curated_display = active_overrides(
        overrides if overrides is not None else load_overrides(),
        season=season,
        as_of=as_of,
        policy=display_pol,
        display=True,
    )
    official = official_rows_from_injuries(
        injuries_current if injuries_current is not None else pd.DataFrame(),
        season=season,
        as_of=as_of,
        week_max=1,
    )
    official_display = official
    if score_pol == "official":
        official_score = official[official["status"].isin(["out", "doubtful", "pup", "ir"])] if not official.empty else official
        curated_score = active_overrides(
            overrides if overrides is not None else load_overrides(),
            season=season,
            as_of=as_of,
            policy="official",
        )
    elif score_pol in ("high_confidence", "official_high"):
        official_score = official[official["status"].isin(["out", "doubtful", "pup", "ir"])] if not official.empty else official
        curated_score = active_overrides(
            overrides if overrides is not None else load_overrides(),
            season=season,
            as_of=as_of,
            policy="high_confidence",
        )
    elif score_pol == "full":
        official_score = official
        curated_score = curated_display
    else:
        official_score = empty_overlay()
        curated_score = empty_overlay()
    frames = [c for c in (official_display, curated_display) if c is not None and not c.empty]
    combined = pd.concat(frames, ignore_index=True) if frames else empty_overlay()
    score_frames = [c for c in (official_score, curated_score) if c is not None and not c.empty]
    combined_score = pd.concat(score_frames, ignore_index=True) if score_frames else empty_overlay()

    hist_hf = pd.to_numeric(out.get("health_factor"), errors="coerce").fillna(1.0) if "health_factor" in out.columns else pd.Series(1.0, index=out.index)
    live_a = hist_hf.copy()
    live_r = pd.Series(1.0, index=out.index, dtype=float)
    live_status = pd.Series("", index=out.index, dtype=object)
    live_class = pd.Series("", index=out.index, dtype=object)
    live_note = pd.Series("", index=out.index, dtype=object)
    live_source = pd.Series("", index=out.index, dtype=object)
    live_source_url = pd.Series("", index=out.index, dtype=object)
    live_published_at = pd.Series("", index=out.index, dtype=object)
    live_as_of = pd.Series("", index=out.index, dtype=object)
    live_expires_at = pd.Series("", index=out.index, dtype=object)
    live_evidence_tier = pd.Series("", index=out.index, dtype=object)
    live_effect = pd.Series("", index=out.index, dtype=object)
    live_review_status = pd.Series("", index=out.index, dtype=object)
    live_confidence = pd.Series(np.nan, index=out.index, dtype=float)
    off_field = pd.Series("", index=out.index, dtype=object)
    unmatched: list[str] = []

    if not combined.empty:
        mapping, unmatched = match_override_index(out, combined.reset_index(drop=True))
        comb = combined.reset_index(drop=True)
        for bidx, oidx in mapping.items():
            row = comb.iloc[int(oidx)]
            hm, rm, ac = _apply_injury_multiplier(
                row.get("status"),
                row.get("availability_class"),
                row.get("health_mult"),
                row.get("role_mult"),
            )
            live_a.loc[bidx] = min(float(hist_hf.loc[bidx]), hm)
            live_r.loc[bidx] = min(1.0, rm)
            live_status.loc[bidx] = str(row.get("status") or "")
            live_class.loc[bidx] = ac
            live_note.loc[bidx] = str(row.get("analyst_note") or "")
            live_source.loc[bidx] = str(row.get("source_type") or "")
            live_source_url.loc[bidx] = str(row.get("source_url") or "")
            live_published_at.loc[bidx] = str(row.get("source_published_at") or row.get("as_of") or "")
            live_as_of.loc[bidx] = str(row.get("as_of") or "")
            live_expires_at.loc[bidx] = str(row.get("expires_at") or "")
            live_evidence_tier.loc[bidx] = str(row.get("source_type") or "")
            live_review_status.loc[bidx] = str(row.get("review_status") or "")
            live_effect.loc[bidx] = classify_live_effect(
                row.get("status"), row.get("review_status"), production=bool(prod)
            )
            try:
                live_confidence.loc[bidx] = float(row.get("confidence"))
            except (TypeError, ValueError):
                live_confidence.loc[bidx] = np.nan
            if ac in NON_INJURY_CLASSES:
                off_field.loc[bidx] = ac
                live_a.loc[bidx] = float(hist_hf.loc[bidx])
                live_r.loc[bidx] = 1.0

    score_a = hist_hf.copy()
    score_r = pd.Series(1.0, index=out.index, dtype=float)
    if not combined_score.empty:
        smap, _ = match_override_index(out, combined_score.reset_index(drop=True))
        scomb = combined_score.reset_index(drop=True)
        for bidx, oidx in smap.items():
            row = scomb.iloc[int(oidx)]
            hm, rm, ac = _apply_injury_multiplier(
                row.get("status"),
                row.get("availability_class"),
                row.get("health_mult"),
                row.get("role_mult"),
            )
            if ac in NON_INJURY_CLASSES:
                continue
            score_a.loc[bidx] = min(float(hist_hf.loc[bidx]), hm)
            score_r.loc[bidx] = min(1.0, rm)

    out["health_factor"] = hist_hf
    out["live_availability_mult"] = live_a.clip(0.0, 1.0)
    out["live_role_mult"] = live_r.clip(0.0, 1.0)
    out["live_status"] = live_status
    out["live_availability_class"] = live_class
    out["live_class"] = live_class
    out["live_note"] = live_note
    out["live_source"] = live_source
    out["live_source_url"] = live_source_url
    out["live_published_at"] = live_published_at
    out["live_as_of"] = live_as_of
    out["live_expires_at"] = live_expires_at
    out["live_evidence_tier"] = live_evidence_tier
    out["live_effect"] = live_effect
    out["live_review_status"] = live_review_status
    out["live_confidence"] = live_confidence
    flagged = live_status.fillna("").astype(str).str.lower()
    out["live_review_required"] = ~flagged.isin(["", "nan", "none"])
    out["manual_review_required"] = out["live_review_required"] | (
        live_effect.isin(["manual_decision_required", "annotation_only"]) & flagged.ne("")
    )
    out["off_field_risk"] = off_field
    out["live_overlay_policy"] = pol
    out["live_overlay_production"] = bool(prod)
    out["live_unmatched"] = ""
    if unmatched:
        out.attrs["live_unmatched"] = unmatched

    ppg = None
    for c in ("ppg_prior", "prev_ppg", "ppg"):
        if c in out.columns:
            ppg = pd.to_numeric(out[c], errors="coerce")
            break
    if ppg is None:
        ppg = pd.Series(0.0, index=out.index)
    out["exp_ppg_hist"] = ppg.fillna(0) * hist_hf
    out["exp_ppg_live"] = ppg.fillna(0) * out["live_availability_mult"] * out["live_role_mult"]
    if prod and pol not in ("off", "none"):
        out["exp_ppg"] = ppg.fillna(0) * score_a.clip(0, 1) * score_r.clip(0, 1)
        out["score_health_factor"] = score_a.clip(0.0, 1.0)
    else:
        out["exp_ppg"] = out["exp_ppg_hist"]
        out["score_health_factor"] = hist_hf
    return out
