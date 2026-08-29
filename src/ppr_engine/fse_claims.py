"""Extract timestamped FSE claims. Research/review only.

Does not import pick_dispatch or draft_score. Does not write score columns.
A repeated FSE mention is still one analyst, not independent confirmation.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import pandas as pd

from ppr_engine.fse_verification import default_verification, looks_retrospective, verification_query
from ppr_engine.names import last_first_token, norm_name

CLAIM_TYPES = (
    "transaction",
    "eligibility",
    "injury",
    "depth_chart",
    "role_usage",
    "rookie_profile",
    "projection",
    "draft_strategy",
    "retrospective",
    "unstructured_opinion",
)

AMBIGUOUS_SURNAMES = {
    "brown",
    "williams",
    "johnson",
    "jones",
    "smith",
    "davis",
    "miller",
    "wilson",
    "moore",
    "taylor",
    "thomas",
    "harris",
    "martin",
    "jackson",
    "white",
    "clark",
    "lewis",
    "walker",
    "hall",
    "allen",
    "young",
    "king",
    "scott",
    "green",
    "baker",
    "adams",
    "nelson",
    "carter",
    "mitchell",
    "rice",
    "jones",
}

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("eligibility", re.compile(r"\b(suspend(?:ed|sion)?|ineligible|activated from|cleared (?:the )?pup|designated to return)\b", re.I)),
    ("injury", re.compile(
        r"\b(acl|achilles|hamstring|concussion|injured reserve|\bir\b|pup\b|"
        r"questionable|limited (?:in )?practice|\bdnp\b|out for (?:the )?season|"
        r"return timeline|sprain(?:ed)?|\btorn\b|"
        r"(?:ankle|foot|knee|shoulder|quad) (?:injury|sprain|strain|issue)|"
        r"(?:injured|injury) (?:to )?(?:his )?(?:ankle|foot|knee|shoulder|quad))\b",
        re.I,
    )),
    ("transaction", re.compile(r"\b(was traded|got traded|traded to|traded for|signed with|released|waived|claimed off waivers)\b", re.I)),
    ("depth_chart", re.compile(
        r"\b(the starter|is the starter|named the starter|is starting|"
        r"starting (?:rb|wr|qb|te|running back|quarterback|wide receiver)|"
        r"backup|committee|depth chart|wr1|rb1|qb1|te1|lead back|bell cow)\b",
        re.I,
    )),
    ("role_usage", re.compile(r"\b(target share|goal[- ]?line|receiving role|workload|snap count|route participation)\b", re.I)),
    ("rookie_profile", re.compile(r"\b(rookie|draft capital|combine|college production|landing spot|landing role)\b", re.I)),
    ("projection", re.compile(r"\b(league winner|breakout|bust|finish as|must draft)\b", re.I)),
    ("draft_strategy", re.compile(r"\b(zero rb|hero rb|robust rb|late[- ]round qb|positional run)\b", re.I)),
    ("retrospective", re.compile(r"\blast (?:season|year)\b", re.I)),
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_utc(ts) -> datetime | None:
    if ts is None or (isinstance(ts, float) and pd.isna(ts)):
        return None
    s = str(ts).strip()
    if not s or s.lower() in {"nan", "none"}:
        return None
    s = s.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        try:
            dt = pd.to_datetime(s, utc=True).to_pydatetime()
        except (ValueError, TypeError):
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def player_index(board: pd.DataFrame) -> dict:
    """Canonical identity tables from the current board. Conservative matching."""
    full: dict[str, list[dict]] = defaultdict(list)
    last: dict[str, list[dict]] = defaultdict(list)
    if board is None or board.empty:
        return {"full": {}, "last": {}}
    name_col = "player_name" if "player_name" in board.columns else "name"
    for _, r in board.iterrows():
        nm = str(r.get(name_col) or "")
        rec = {
            "player_id": str(r.get("player_id") or "").strip(),
            "player_name": nm,
            "position": str(r.get("pos") or r.get("position") or ""),
            "team": str(r.get("team") or r.get("NFL_team") or r.get("board_team") or ""),
            "adp": r.get("adp"),
            "name_norm": norm_name(nm),
        }
        if rec["name_norm"]:
            full[rec["name_norm"]].append(rec)
        last_tok, _ = last_first_token(nm)
        if last_tok:
            last[last_tok].append(rec)
    return {"full": dict(full), "last": dict(last)}


def resolve_mention(raw: str, idx: dict, context: str = "") -> dict:
    """Do not guess Brown/Williams/Rice when multiple board matches exist."""
    n = norm_name(raw)
    out = {
        "player_raw_mention": raw,
        "player_id": "",
        "player_name": "",
        "position": "",
        "team_mentioned": "",
        "player_resolution_status": "unresolved",
    }
    if not n:
        return out
    hits = list(idx.get("full", {}).get(n) or [])
    if not hits:
        # try last name only if unique
        last_tok, first = last_first_token(raw)
        cands = list(idx.get("last", {}).get(last_tok) or [])
        if first:
            cands = [c for c in cands if c["name_norm"].split()[:1] == [first] or c["name_norm"].startswith(first)]
            if len(cands) != 1:
                # first-token filter still ambiguous or empty
                cands = list(idx.get("last", {}).get(last_tok) or [])
                if first and len([c for c in cands if first in c["name_norm"].split()[:1] or c["name_norm"].startswith(first)]) == 1:
                    cands = [c for c in cands if first in c["name_norm"].split()[:1] or c["name_norm"].startswith(first)]
        if len(cands) > 1:
            # context may contain first name
            ctx = norm_name(context)
            narrowed = [c for c in cands if c["name_norm"] in ctx or c["name_norm"].split()[0] in ctx.split()]
            if len(narrowed) == 1:
                cands = narrowed
            else:
                out["player_resolution_status"] = "ambiguous"
                out["player_raw_mention"] = raw
                return out
        hits = cands
    if len(hits) == 1:
        h = hits[0]
        out.update(
            {
                "player_id": h["player_id"],
                "player_name": h["player_name"],
                "position": h["position"],
                "player_resolution_status": "resolved",
            }
        )
        return out
    if len(hits) > 1:
        out["player_resolution_status"] = "ambiguous"
        return out
    return out


def classify_window(text: str) -> tuple[str, str, str]:
    """Return primary type, claim_mode, engine_treatment default."""
    t = text or ""
    for kind, pat in PATTERNS:
        if pat.search(t):
            if kind in {"projection", "draft_strategy", "retrospective", "unstructured_opinion"}:
                return kind, "opinion" if kind == "unstructured_opinion" else ("projected" if kind == "projection" else "interpreted"), "not_actionable"
            if kind in {"role_usage", "rookie_profile"}:
                return kind, "interpreted", "manual_review"
            if kind in {"transaction", "eligibility", "injury", "depth_chart"}:
                return kind, "factual", "official_verification_needed"
    if re.search(r"\b(love him|must draft|league winner|smash|lock)\b", t, re.I):
        return "unstructured_opinion", "opinion", "not_actionable"
    return "", "", "not_actionable"


def _mentions_in_text(text: str, idx: dict) -> list[str]:
    found = []
    ntext = " " + norm_name(text) + " "
    for full in sorted(idx.get("full", {}), key=len, reverse=True):
        if len(full.split()) < 2:
            continue
        if f" {full} " in ntext:
            found.append(full)
    return found


def _capitalized_token(text: str, last: str) -> bool:
    for tok in re.findall(r"[A-Za-z][A-Za-z'-]*", text or ""):
        if tok.lower() == last and tok[:1].isupper():
            return True
    return False


def _last_name_hits(text: str, idx: dict) -> list:
    """Unique last names may resolve. Ambiguous surnames only for factual claims.

    Require a capitalized token so auto-caption 'means that' cannot match Bub Means.
    """
    last_hits = []
    ntext = " " + norm_name(text) + " "
    primary, _, _ = classify_window(text)
    for last, cands in idx.get("last", {}).items():
        if len(last) < 4 or f" {last} " not in ntext:
            continue
        if not _capitalized_token(text, last):
            continue
        unique = len(cands) == 1 and last not in AMBIGUOUS_SURNAMES
        if unique:
            last_hits.append(cands[0]["name_norm"])
        elif primary in {"injury", "eligibility", "transaction"}:
            last_hits.append(("__ambiguous__", last))
    return last_hits[:3]


def _collapse_video(rows: list[dict]) -> list[dict]:
    """One row per video × player × primary type; keep earliest timestamp."""
    best: dict[tuple, dict] = {}
    for r in rows:
        key = (
            r["video_id"],
            r.get("player_id") or norm_name(r.get("player_raw_mention") or ""),
            r["primary_claim_type"],
        )
        prev = best.get(key)
        if prev is None or float(r["start_seconds"]) < float(prev["start_seconds"]):
            best[key] = r
    return list(best.values())


def extract_claims(
    *,
    video: dict,
    segments: list[dict],
    transcript_hash: str,
    caption_type: str,
    idx: dict,
    context_n: int = 4,
) -> list[dict]:
    """Extract reviewable claims. No transcript timestamp → no claim.

    A claim starts only at a segment that mentions a player. Overlapping windows
    collapse to one row per video × player × claim type.
    """
    if not segments or not video.get("video_id") or not video.get("published_at_utc"):
        return []
    if not transcript_hash:
        return []
    rows = []
    n = len(segments)
    ctx_n = max(1, int(context_n))
    for i, seg in enumerate(segments):
        start = seg.get("start_seconds")
        if start is None or not pd.notna(start):
            continue
        seed = str(seg.get("text") or "").strip()
        if len(seed) < 8:
            continue
        names = _mentions_in_text(seed, idx) or _last_name_hits(seed, idx)
        if not names:
            continue
        j = min(n, i + ctx_n)
        window_segs = segments[i:j]
        excerpt = " ".join(str(s.get("text") or "").strip() for s in window_segs).strip()
        if len(excerpt) < 12:
            continue
        end = float(window_segs[-1].get("start_seconds") or start) + float(window_segs[-1].get("duration_seconds") or 0)
        primary, mode, treatment = classify_window(excerpt)
        if not primary:
            continue
        for raw in names:
            if isinstance(raw, tuple) and raw and raw[0] == "__ambiguous__":
                resolved = {
                    "player_raw_mention": raw[1],
                    "player_id": "",
                    "player_name": "",
                    "position": "",
                    "team_mentioned": "",
                    "player_resolution_status": "ambiguous",
                }
                raw_key = raw[1]
            else:
                raw_key = raw if isinstance(raw, str) else str(raw)
                resolved = resolve_mention(raw_key, idx, excerpt)
            cid = hashlib.sha256(
                f"{video['video_id']}|{raw_key}|{primary}".encode()
            ).hexdigest()[:16]
            ver = default_verification(mode, primary)
            rows.append(
                {
                    "claim_id": cid,
                    "video_id": video["video_id"],
                    "video_title": video.get("title") or "",
                    "video_url": video.get("url") or "",
                    "published_at_utc": video["published_at_utc"],
                    "caption_type": caption_type,
                    "transcript_hash": transcript_hash,
                    "start_seconds": float(start),
                    "end_seconds": float(end),
                    "transcript_excerpt": excerpt[:800],
                    "player_raw_mention": resolved["player_raw_mention"] or raw_key,
                    "player_id": resolved["player_id"],
                    "player_name": resolved["player_name"],
                    "position": resolved["position"],
                    "team_mentioned": resolved.get("team_mentioned") or "",
                    "player_resolution_status": resolved["player_resolution_status"],
                    "primary_claim_type": primary,
                    "secondary_claim_types": "",
                    "claim_text": excerpt[:400],
                    "claim_mode": mode,
                    "claim_time_valid": "yes",
                    "engine_treatment": treatment if resolved["player_resolution_status"] != "ambiguous" else "rejected",
                    "verification_status": ver if resolved["player_resolution_status"] != "ambiguous" else "unverified",
                    "verification_source": "",
                    "verification_checked_at": "",
                    "verification_query": verification_query(resolved["player_name"] or raw_key, primary, excerpt),
                    "hindsight_risk": "current_window_not_a_historic_backtest",
                    "duplicate_claim_group": "",
                    "reviewer_status": "pending",
                    "notes": "This claim does not change e_ppg, e_games, e_points, DraftScore, or pick recommendations.",
                    "current_alert": True,
                }
            )
    return _dedupe_rows(_collapse_video(rows))


def _norm_claim_key(player_id: str, raw: str, primary: str, text: str) -> str:
    who = player_id or norm_name(raw)
    t = re.sub(r"\s+", " ", (text or "").lower())
    if primary == "injury":
        keys = [k for k in ("acl", "achilles", "hamstring", "concussion", "ir", "pup", "out for") if k in t]
        stub = "injury:" + ",".join(keys)
    elif primary == "depth_chart":
        keys = [k for k in ("starter", "backup", "committee", "wr1", "rb1") if k in t]
        stub = "dc:" + ",".join(keys)
    elif primary == "transaction":
        keys = [k for k in ("traded", "signed", "released", "waived") if k in t]
        stub = "tx:" + ",".join(keys)
    elif primary == "eligibility":
        keys = [k for k in ("suspend", "ineligible", "activated", "pup") if k in t]
        stub = "el:" + ",".join(keys)
    else:
        stub = t[:80]
    return f"{who}|{primary}|{stub}"


def _dedupe_rows(rows: list[dict]) -> list[dict]:
    groups: dict[str, str] = {}
    gid = 0
    for r in rows:
        key = _norm_claim_key(r["player_id"], r["player_raw_mention"], r["primary_claim_type"], r["claim_text"])
        if key not in groups:
            gid += 1
            groups[key] = f"g{gid:04d}"
        r["duplicate_claim_group"] = groups[key]
    return rows


def independent_source_count(claims: pd.DataFrame) -> dict[str, int]:
    """One channel = one source. Repeated videos do not inflate this."""
    if claims is None or claims.empty:
        return {}
    out = {}
    for g, sub in claims.groupby("duplicate_claim_group"):
        out[str(g)] = 1
    return out


def apply_expiry(claims: pd.DataFrame, as_of: datetime, expiry_days: dict) -> pd.DataFrame:
    out = claims.copy()
    if out.empty:
        out["expired"] = pd.Series(dtype=bool)
        out["current_alert"] = pd.Series(dtype=bool)
        return out
    as_of = as_of if as_of.tzinfo else as_of.replace(tzinfo=timezone.utc)
    expired = []
    current = []
    for _, r in out.iterrows():
        pub = parse_utc(r.get("published_at_utc"))
        kind = str(r.get("primary_claim_type") or "")
        days = expiry_days.get(kind)
        is_exp = False
        text = str(r.get("claim_text") or r.get("transcript_excerpt") or "")
        if kind == "retrospective" or looks_retrospective(text):
            # Keep the row for classification. It is not current player-state evidence.
            is_exp = False
            cur = False
        elif kind in {"projection", "draft_strategy", "unstructured_opinion"}:
            is_exp = False
            cur = True
        elif days is None:
            is_exp = False
            cur = True
        else:
            if pub is None:
                is_exp = True
                cur = False
            else:
                is_exp = (as_of - pub) > timedelta(days=int(days))
                cur = not is_exp
        if str(r.get("verification_status")) == "expired":
            is_exp = True
            cur = False
        expired.append(is_exp)
        current.append(cur and not is_exp)
    out["expired"] = expired
    out["current_alert"] = current
    out.loc[out["expired"], "verification_status"] = out.loc[out["expired"], "verification_status"].where(
        out.loc[out["expired"], "verification_status"].isin(["confirmed_tier_1", "confirmed_tier_2", "contradicted"]),
        "expired",
    )
    return out


def review_priority(row: dict) -> int:
    kind = row.get("primary_claim_type")
    if not row.get("current_alert"):
        return 90
    order = {
        "eligibility": 1,
        "transaction": 2,
        "injury": 3,
        "depth_chart": 4,
        "role_usage": 5,
        "rookie_profile": 6,
        "projection": 8,
        "draft_strategy": 8,
        "retrospective": 9,
        "unstructured_opinion": 9,
    }
    return int(order.get(kind, 7))
