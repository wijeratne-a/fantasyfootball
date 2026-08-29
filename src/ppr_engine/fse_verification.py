"""Official-source verification workflow for FSE claims.

Fantasy Stock Exchange is Tier 4 analyst commentary. It is never confirmation
of injury, roster, eligibility, suspension, or depth-chart facts.

This module does not import pick_dispatch or draft_score. It does not write
e_ppg, e_games, e_points, or any pick-affecting field. After a logged Tier 1
confirmation it may only populate label-only annotation fields on the FSE
context artifact (recent_verified_transaction / recent_verified_eligibility).
Automated search snippets are not confirmation.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

import pandas as pd

from ppr_engine.names import norm_name

VERIFICATION_STATUSES = (
    "unverified",
    "verification_queued",
    "confirmed_tier_1",
    "confirmed_tier_2",
    "partially_confirmed",
    "contradicted",
    "no_official_source_found",
    "not_verifiable_opinion",
    "expired",
)

TIER_1 = "NFL/team official transaction wire, official roster, official injury report, league eligibility notice"
TIER_2 = "NFL-controlled or directly attributable primary reporting"
TIER_3 = "reputable independent reporting — context only, not confirmation when Tier 1 should exist"
TIER_4 = "analyst commentary including Fantasy Stock Exchange — never confirmation"

# nflverse/NFL roster status_description_abbr (reserve list)
PUP_CODES = {"R34", "PUP"}
IR_CODES = {"R09", "IR"}
NFI_CODES = {"R36", "NFI"}
SUSPENSION_CODES = {"SUS", "SUSP"}
INACTIVE_STATUSES = {"RES", "CUT", "RET", "E14"}

NFLVERSE_ROSTER_URL = "https://github.com/nflverse/nflverse-data"
PLAYER_STATE_TYPES = {"eligibility", "transaction", "injury"}
NOT_CURRENT_STATE_TYPES = {"retrospective", "projection", "draft_strategy", "unstructured_opinion"}

_RETRO_RE = re.compile(
    r"\b(last season|last year|week \d+|coming off|got traded|when he got traded)\b",
    re.I,
)
_PUP_RE = re.compile(r"\b(pup|activated from|cleared from the pup|designated to return)\b", re.I)
_SUSPEND_RE = re.compile(r"\b(suspend(?:ed|sion)?)\b", re.I)
_PRACTICE_RE = re.compile(r"\b(practice|cleared|full go|week one)\b", re.I)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def default_verification(claim_mode: str, primary_type: str) -> str:
    if primary_type in NOT_CURRENT_STATE_TYPES:
        return "not_verifiable_opinion"
    if claim_mode in {"projected", "opinion"}:
        return "not_verifiable_opinion"
    if primary_type in {"transaction", "eligibility", "injury", "depth_chart"}:
        return "verification_queued"
    return "unverified"


def verification_query(player_name: str, primary_type: str, claim_text: str) -> str:
    who = player_name or "unresolved player"
    return f"Tier 1 official source for {who} {primary_type}: {claim_text[:180]}"


def apply_logged_confirmation(
    *,
    source_url: str,
    source_tier: int,
    published_at_utc: str,
    matched_statement: str,
    primary_type: str,
) -> str:
    """Only a logged official source may set confirmed_*. FSE itself cannot."""
    if not source_url or not published_at_utc or not matched_statement:
        return "unverified"
    if source_tier == 1 and primary_type in {"transaction", "eligibility"}:
        return "confirmed_tier_1"
    if source_tier == 1 and primary_type in {"injury", "depth_chart"}:
        return "confirmed_tier_1"
    if source_tier == 2:
        return "confirmed_tier_2"
    if source_tier == 3:
        return "partially_confirmed"
    return "unverified"


def label_only_annotation(status: str, primary_type: str) -> str:
    if status == "confirmed_tier_1" and primary_type == "transaction":
        return "recent_verified_transaction"
    if status == "confirmed_tier_1" and primary_type == "eligibility":
        return "recent_verified_eligibility"
    if status == "partially_confirmed" and primary_type == "eligibility":
        return "official_roster_active"
    return ""


def looks_retrospective(text: str) -> bool:
    return bool(_RETRO_RE.search(text or ""))


def _latest_roster(roster: pd.DataFrame) -> pd.DataFrame:
    if roster is None or roster.empty:
        return pd.DataFrame()
    df = roster.copy()
    if "season" in df.columns:
        df = df[df["season"] == df["season"].max()]
    if "week" in df.columns:
        df["week"] = pd.to_numeric(df["week"], errors="coerce")
        df = df.sort_values("week").drop_duplicates(
            subset=["gsis_id"] if "gsis_id" in df.columns else [c for c in ("full_name", "player_name") if c in df.columns],
            keep="last",
        )
    return df


def _roster_row(roster: pd.DataFrame, player_id: str, player_name: str) -> dict | None:
    if roster is None or roster.empty:
        return None
    pid = str(player_id or "").strip()
    id_col = "gsis_id" if "gsis_id" in roster.columns else ("player_id" if "player_id" in roster.columns else "")
    if pid and id_col and id_col in roster.columns:
        hit = roster[roster[id_col].astype(str) == pid]
        if not hit.empty:
            return hit.iloc[-1].to_dict()
    name_col = "full_name" if "full_name" in roster.columns else ("player_name" if "player_name" in roster.columns else "")
    if name_col and player_name:
        n = norm_name(player_name)
        hit = roster[roster[name_col].map(norm_name) == n]
        if len(hit) == 1:
            return hit.iloc[0].to_dict()
    return None


def _code(row: dict) -> str:
    return str(row.get("status_description_abbr") or row.get("status") or "").strip().upper()


def _status(row: dict) -> str:
    return str(row.get("status") or "").strip().upper()


def load_official_roster(season: int = 2026) -> pd.DataFrame:
    try:
        from ppr_engine.ingest import load_table

        df = load_table("rosters")
    except Exception:
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    if "season" in df.columns:
        df = df[df["season"] == int(season)]
    return _latest_roster(df)


def load_official_injuries(season: int = 2026) -> pd.DataFrame:
    try:
        from ppr_engine.ingest import load_table

        df = load_table(f"injuries_{season}")
    except Exception:
        return pd.DataFrame()
    return df if df is not None else pd.DataFrame()


def verify_one(claim: dict, roster_row: dict | None, injury_row: dict | None, *, checked_at: str) -> dict:
    """Resolve one queued factual claim against official roster/injury tables.

    FSE text is never the confirmation. Empty 2026 injury feed → no_official_source_found
    for body-part claims, not a silent healthy assumption.
    """
    out = dict(claim)
    primary = str(claim.get("primary_claim_type") or "")
    text = str(claim.get("claim_text") or claim.get("transcript_excerpt") or "")
    mode = str(claim.get("claim_mode") or "")

    if primary in NOT_CURRENT_STATE_TYPES or mode in {"projected", "opinion"}:
        out["verification_status"] = "not_verifiable_opinion"
        out["verification_source"] = ""
        out["verification_source_tier"] = 4
        out["verification_checked_at"] = checked_at
        out["matched_statement"] = ""
        out["label_only_annotation"] = ""
        return out

    if looks_retrospective(text) and primary == "transaction":
        out["verification_status"] = "not_verifiable_opinion"
        out["primary_claim_type"] = "retrospective"
        out["engine_treatment"] = "not_actionable"
        out["verification_source"] = ""
        out["verification_source_tier"] = 4
        out["verification_checked_at"] = checked_at
        out["matched_statement"] = "retrospective language in excerpt; not current player-state"
        out["label_only_annotation"] = ""
        out["notes"] = (str(out.get("notes") or "") + " Retrospective; not current roster evidence.").strip()
        return out

    if primary not in {"eligibility", "transaction", "injury", "depth_chart"}:
        return out

    if roster_row is None and (injury_row is None or (isinstance(injury_row, dict) and not injury_row)):
        out["verification_status"] = "no_official_source_found"
        out["verification_source"] = NFLVERSE_ROSTER_URL
        out["verification_source_tier"] = 1
        out["verification_checked_at"] = checked_at
        out["matched_statement"] = "no matching official roster/injury row for this player"
        out["label_only_annotation"] = ""
        return out

    if primary == "depth_chart":
        out["verification_status"] = "no_official_source_found"
        out["verification_source"] = NFLVERSE_ROSTER_URL
        out["verification_source_tier"] = 1
        out["verification_checked_at"] = checked_at
        out["matched_statement"] = "official roster status is not a depth-chart starter/committee source"
        out["label_only_annotation"] = ""
        return out

    if primary == "injury":
        if not injury_row:
            extra = ""
            if roster_row and (_PUP_RE.search(text) or re.search(r"\bcleared\b", text, re.I)):
                extra = (
                    f"; official roster status={_status(roster_row)} abbr={_code(roster_row)} "
                    "team=" + str(roster_row.get("team") or "") +
                    " (active roster is not confirmation of the FSE PUP-clearance or practice claim)"
                )
            out["verification_status"] = "no_official_source_found"
            out["verification_source"] = "nflverse load_injuries (apply-season file)"
            out["verification_source_tier"] = 1
            out["verification_checked_at"] = checked_at
            out["matched_statement"] = (
                "official 2026 injury report file is empty; FSE body-part claim is not confirmation" + extra
            )
            out["label_only_annotation"] = ""
            return out
        rpt = str(injury_row.get("report_status") or injury_row.get("status") or "").lower()
        out["verification_status"] = "confirmed_tier_1" if rpt else "partially_confirmed"
        out["verification_source"] = str(injury_row.get("source_url") or "nflverse injuries")
        out["verification_source_tier"] = 1
        out["verification_checked_at"] = checked_at
        out["matched_statement"] = f"official injury report_status={rpt or 'listed'}"
        out["label_only_annotation"] = ""
        return out

    # eligibility / transaction vs official roster
    code = _code(roster_row or {})
    st = _status(roster_row or {})
    team = str((roster_row or {}).get("team") or "")
    src_asof = str((roster_row or {}).get("season") or "")
    statement = f"nflverse {src_asof} roster status={st} abbr={code} team={team}"
    source = NFLVERSE_ROSTER_URL

    if primary == "eligibility" and _SUSPEND_RE.search(text):
        if code in SUSPENSION_CODES or "SUSP" in st:
            out["verification_status"] = "confirmed_tier_1"
            out["matched_statement"] = statement + " (official reserve/suspension code)"
        else:
            out["verification_status"] = "no_official_source_found"
            out["matched_statement"] = statement + "; no official suspension/eligibility ruling on the roster"
        out["verification_source"] = source
        out["verification_source_tier"] = 1
        out["verification_checked_at"] = checked_at
        out["label_only_annotation"] = label_only_annotation(out["verification_status"], "eligibility")
        return out

    if primary == "eligibility" and (_PUP_RE.search(text) or _PRACTICE_RE.search(text)):
        if code in PUP_CODES:
            if re.search(r"\b(activated|cleared)\b", text, re.I):
                out["verification_status"] = "contradicted"
                out["matched_statement"] = statement + " (still PUP on official roster)"
            else:
                out["verification_status"] = "confirmed_tier_1"
                out["matched_statement"] = statement + " (official PUP)"
        elif st == "ACT":
            # Active is consistent with a PUP exit but is not the transaction wire
            out["verification_status"] = "partially_confirmed"
            out["matched_statement"] = statement + "; official roster is active — PUP-exit transaction not separately logged"
        else:
            out["verification_status"] = "no_official_source_found"
            out["matched_statement"] = statement
        out["verification_source"] = source
        out["verification_source_tier"] = 1
        out["verification_checked_at"] = checked_at
        out["label_only_annotation"] = label_only_annotation(out["verification_status"], "eligibility")
        return out

    if primary == "transaction":
        out["verification_status"] = "no_official_source_found"
        out["verification_source"] = source
        out["verification_source_tier"] = 1
        out["verification_checked_at"] = checked_at
        out["matched_statement"] = statement + "; no official transaction-wire match in this pass"
        out["label_only_annotation"] = ""
        return out

    if primary == "eligibility":
        out["verification_status"] = "no_official_source_found"
        out["verification_source"] = source
        out["verification_source_tier"] = 1
        out["verification_checked_at"] = checked_at
        out["matched_statement"] = statement
        out["label_only_annotation"] = ""
        return out

    return out


def verify_claims(
    claims: pd.DataFrame,
    *,
    roster: pd.DataFrame | None = None,
    injuries: pd.DataFrame | None = None,
    checked_at: str | None = None,
) -> pd.DataFrame:
    """Fail-closed verification pass. Never writes scores."""
    if claims is None or claims.empty:
        return claims if claims is not None else pd.DataFrame()
    checked_at = checked_at or utc_now().isoformat()
    roster = _latest_roster(roster) if roster is not None else pd.DataFrame()
    injuries = injuries if injuries is not None else pd.DataFrame()
    inj_by_id = {}
    if not injuries.empty:
        id_col = "gsis_id" if "gsis_id" in injuries.columns else ("player_id" if "player_id" in injuries.columns else "")
        if id_col:
            for _, r in injuries.iterrows():
                inj_by_id[str(r.get(id_col) or "")] = r.to_dict()

    rows = []
    for _, r in claims.iterrows():
        d = r.to_dict()
        pid = str(d.get("player_id") or "").strip()
        if str(d.get("player_id") or "").lower() in {"nan", "none"}:
            pid = ""
            d["player_id"] = ""
        rrow = _roster_row(roster, pid, str(d.get("player_name") or ""))
        irow = inj_by_id.get(pid) if pid else None
        rows.append(verify_one(d, rrow, irow, checked_at=checked_at))
    out = pd.DataFrame(rows)
    if "label_only_annotation" not in out.columns:
        out["label_only_annotation"] = ""
    return out


def label_only_rows(claims: pd.DataFrame) -> pd.DataFrame:
    """Annotations that may be shown on draft-prep. Never include score columns."""
    cols = [
        "claim_id",
        "player_id",
        "player_name",
        "primary_claim_type",
        "verification_status",
        "verification_source",
        "verification_source_tier",
        "verification_checked_at",
        "matched_statement",
        "label_only_annotation",
        "published_at_utc",
    ]
    if claims is None or claims.empty:
        return pd.DataFrame(columns=cols)
    keep = claims[claims["label_only_annotation"].fillna("").astype(str).str.len() > 0].copy()
    for c in cols:
        if c not in keep.columns:
            keep[c] = ""
    keep["score_changed_by_fse"] = False
    keep["pick_changed_by_fse"] = False
    return keep[cols + ["score_changed_by_fse", "pick_changed_by_fse"]]
