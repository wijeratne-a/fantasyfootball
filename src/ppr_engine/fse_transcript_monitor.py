"""Fantasy Stock Exchange 21-day (3-week) transcript monitor.

Research-only, label-only evidence. Not a projection model, ranking override,
ADP substitute, or news-based score-adjustment system.

Allowed purposes
----------------
Show that a recent Fantasy Stock Exchange video mentioned a player. Preserve the
exact claim, transcript timestamp, video title, URL/ID, publication time, and
caption type. Classify the claim. Flag it for human review. Link it to existing
displayed engine labels without changing those labels or any score.
Provide an independent-verification workflow using official sources. Generate
daily diffs of new videos, new claims, repeats, transcript availability, and
unresolved high-priority factual assertions.

Forbidden uses
--------------
Do not treat a video ranking, “must draft,” “league winner,” or confidence
statement as a numeric projection. Do not convert analyst language into an
automatic e_games haircut, role remap, target-share prediction, or DraftScore
change. Do not treat analyst opinion as an official injury, roster, eligibility,
or depth-chart source. Do not scrape or ingest undated videos/claims as live
information. Do not use a current 2026 opinion to backtest older seasons unless
matching historic content was available before each target season under a
separately approved research task. Do not call analyst mentions “confirmed”
solely because the channel published them. Do not write to output/board_2026_8.csv
score columns or any queue/pick file.

Scoring lock: ppr_8team_v1 / dae0e05e986e5fe0.
Frozen: Spec A, DraftScore, slot policy, overlay production=false. Pick consumes
only a board with a SHA-bound authorization manifest. FSE cannot write that
manifest or any score/pick field.

This module does not import pick_dispatch or draft_score. Current YouTube
commentary cannot be point-in-time backtested as a historic season-projection
source merely because it is timestamped today. Output is evidence and
human-review context, not a live numerical adjustment.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from ppr_engine.fse_claims import (
    apply_expiry,
    extract_claims,
    independent_source_count,
    parse_utc,
    player_index,
    review_priority,
    utc_now,
)
from ppr_engine.fse_verification import (
    default_verification,
    label_only_annotation,
    label_only_rows,
    load_official_injuries,
    load_official_roster,
    verify_claims,
)
from ppr_engine.names import norm_name
from ppr_engine.paths import CONFIG_DIR, DATA_DIR, OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.scoring_spec import LOCKED_HASH, scoring_hash

CHANNEL_NAME = "Fantasy Stock Exchange"
CHANNEL_HANDLE = "@FantasyStockExchange"
CHANNEL_ID = "UCnW5EElk92fFI1htFAKKunQ"
CHANNEL_URL = "https://www.youtube.com/@FantasyStockExchange"
RSS_URL = f"https://www.youtube.com/feeds/videos.xml?channel_id={CHANNEL_ID}"
DEFAULT_LOOKBACK_DAYS = 21

TRANSCRIPT_STATUS = (
    "available",
    "unavailable",
    "disabled",
    "not_yet_published",
    "language_unavailable",
    "retrieval_failed",
    "unknown",
)

CLAIM_COLUMNS = [
    "claim_id",
    "video_id",
    "video_title",
    "video_url",
    "published_at_utc",
    "caption_type",
    "transcript_hash",
    "start_seconds",
    "end_seconds",
    "transcript_excerpt",
    "player_raw_mention",
    "player_id",
    "player_name",
    "position",
    "team_mentioned",
    "player_resolution_status",
    "primary_claim_type",
    "secondary_claim_types",
    "claim_text",
    "claim_mode",
    "claim_time_valid",
    "engine_treatment",
    "verification_status",
    "verification_source",
    "verification_source_tier",
    "verification_checked_at",
    "verification_query",
    "matched_statement",
    "hindsight_risk",
    "duplicate_claim_group",
    "reviewer_status",
    "notes",
    "current_alert",
    "expired",
    "independent_source_count",
    "label_only_annotation",
]


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


SCORE_DENYLIST = frozenset(
    {
        "e_ppg",
        "e_games",
        "e_points",
        "e_ppg_z",
        "p_model",
        "p_elite",
        "health_factor",
        "draft_score_r1_3",
        "draft_score_r4_6",
        "draft_score_r7_plus",
        "draft_score_base",
        "prev_target_share",
        "prev_air_yards_share",
        "prev_route_participation",
        "prev_backfield_touch_share",
    }
)

_BLOCKED_NAME = re.compile(
    r"^(board_2026|queue_|pick_cards|pick_card_|current_queue|current_manual_review_queue)",
    re.I,
)

ATOM = "{http://www.w3.org/2005/Atom}"
YT = "{http://www.youtube.com/xml/schemas/2015}"
MEDIA = "{http://search.yahoo.com/mrss/}"

HIGH_PRIORITY_TYPES = {"eligibility", "transaction", "injury", "depth_chart"}
PLAYER_STATE_TYPES = {"eligibility", "transaction", "injury", "depth_chart", "role_usage", "rookie_profile"}
RETRYABLE_TRANSCRIPT = frozenset({"retrieval_failed", "language_unavailable", "unknown"})
NEVER_RETRY_TRANSCRIPT = frozenset({"disabled", "not_yet_published"})


class FSEMonitorWriteBlocked(Exception):
    """Raised when the monitor is asked to write a score-bearing or pick surface."""


class FSEChannelMismatch(Exception):
    """Resolved channel identity does not match the locked FSE channel."""


class FSEUndatedRejected(Exception):
    """No published_at: the item cannot enter the current-news monitor."""


def load_config(path: Path | None = None) -> dict:
    p = path or (CONFIG_DIR / "fse_monitor_config.json")
    cfg = json.loads(p.read_text())
    return cfg


def load_caption_retry_ledger(path: Path) -> dict:
    if path is None or not Path(path).exists():
        return {"attempts_by_day": {}, "by_video": {}}
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return {"attempts_by_day": {}, "by_video": {}}
    if not isinstance(data, dict):
        return {"attempts_by_day": {}, "by_video": {}}
    data.setdefault("attempts_by_day", {})
    data.setdefault("by_video", {})
    return data


def save_caption_retry_ledger(path: Path, ledger: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ledger, indent=2) + "\n")


def backoff_hours(attempts: int, retry_cfg: dict) -> float:
    base = float(retry_cfg.get("base_backoff_hours") or 24)
    cap = float(retry_cfg.get("max_backoff_hours") or 168)
    n = max(1, int(attempts or 1))
    return min(cap, base * (2 ** (n - 1)))


def seed_failed_backoff(ledger: dict, prior_index: pd.DataFrame, now: datetime, retry_cfg: dict) -> dict:
    """Record already-failed videos so this run does not immediately re-hit 429s."""
    ledger.setdefault("attempts_by_day", {})
    ledger.setdefault("by_video", {})
    if prior_index is None or prior_index.empty:
        return ledger
    wait = backoff_hours(1, retry_cfg)
    nxt = (now + timedelta(hours=wait)).isoformat()
    for _, r in prior_index.iterrows():
        vid = str(r.get("video_id") or "").strip()
        st = str(r.get("transcript_status") or "").strip()
        if not vid or st not in RETRYABLE_TRANSCRIPT:
            continue
        if vid in ledger["by_video"]:
            continue
        ledger["by_video"][vid] = {
            "attempts": 1,
            "last_status": st,
            "last_error": str(r.get("retrieval_error") or "")[:400],
            "last_attempt_at_utc": now.isoformat(),
            "next_eligible_at_utc": nxt,
        }
    return ledger


def plan_caption_fetches(
    windowed: list[dict],
    *,
    prior_by_id: dict[str, dict],
    ledger: dict,
    retry_cfg: dict,
    now: datetime,
    cache_dir: Path | None,
    retry_failed_captions: bool,
    max_per_run_override: int | None = None,
) -> dict:
    """Fetch cache hits and new IDs. Retry only previously failed videos under caps."""
    max_run = int(max_per_run_override if max_per_run_override is not None else retry_cfg.get("max_per_run") or 3)
    max_day = int(retry_cfg.get("max_per_day") or 6)
    day_key = now.date().isoformat()
    used_today = int((ledger.get("attempts_by_day") or {}).get(day_key) or 0)
    remaining_day = max(0, max_day - used_today)
    cap = min(max_run, remaining_day) if retry_failed_captions else 0

    cache_ids: set[str] = set()
    first_fetch_ids: set[str] = set()
    first_candidates: list[str] = []
    retry_candidates: list[str] = []
    skip_retry: dict[str, str] = {}
    retain: dict[str, str] = {}

    for v in windowed:
        vid = str(v.get("video_id") or "")
        if not vid:
            continue
        if cache_dir is not None and load_cached_transcript(vid, cache_dir):
            cache_ids.add(vid)
            continue
        prior = prior_by_id.get(vid)
        if prior is None:
            first_candidates.append(vid)
            continue
        if not isinstance(prior, dict):
            prior = dict(prior)
        prior_status = str(prior.get("transcript_status") or "").strip()
        if prior_status in NEVER_RETRY_TRANSCRIPT:
            retain[vid] = prior_status
            skip_retry[vid] = f"never_retry:{prior_status}"
            continue
        if prior_status == "available":
            retain[vid] = "available"
            skip_retry[vid] = "prior_available_without_cache_file"
            continue
        if prior_status in RETRYABLE_TRANSCRIPT:
            rec = (ledger.get("by_video") or {}).get(vid) or {}
            next_el = parse_utc(rec.get("next_eligible_at_utc"))
            if not retry_failed_captions:
                skip_retry[vid] = "retries_disabled"
                retain[vid] = prior_status
                continue
            if next_el is not None and next_el > now:
                skip_retry[vid] = "backoff"
                retain[vid] = prior_status
                continue
            retry_candidates.append(vid)
            continue
        first_fetch_ids.add(vid)

    retry_ids = set(retry_candidates[:cap])
    for vid in retry_candidates[cap:]:
        skip_retry[vid] = "daily_or_run_cap"
        prior = prior_by_id.get(vid) or {}
        if not isinstance(prior, dict):
            prior = dict(prior) if prior is not None else {}
        retain[vid] = str(prior.get("transcript_status") or "retrieval_failed")
    max_new = int(retry_cfg.get("max_new_fetches_per_run") or 3)
    first_fetch_ids = set(first_candidates[:max_new])
    for vid in first_candidates[max_new:]:
        skip_retry[vid] = "new_fetch_cap"
        retain[vid] = "unknown"
    return {
        "cache_ids": cache_ids,
        "first_fetch_ids": first_fetch_ids,
        "retry_ids": retry_ids,
        "skip_retry": skip_retry,
        "retain": retain,
        "retry_cap": cap,
        "used_today_before": used_today,
        "day_key": day_key,
    }


def record_caption_attempt(
    ledger: dict,
    video_id: str,
    status: str,
    error: str,
    now: datetime,
    retry_cfg: dict,
    *,
    count_daily: bool = False,
) -> None:
    ledger.setdefault("attempts_by_day", {})
    ledger.setdefault("by_video", {})
    day_key = now.date().isoformat()
    if count_daily:
        ledger["attempts_by_day"][day_key] = int(ledger["attempts_by_day"].get(day_key) or 0) + 1
    prev = ledger["by_video"].get(video_id) or {}
    attempts = int(prev.get("attempts") or 0) + 1
    wait = backoff_hours(attempts, retry_cfg)
    rec = {
        "attempts": attempts,
        "last_status": status,
        "last_error": (error or "")[:400],
        "last_attempt_at_utc": now.isoformat(),
        "next_eligible_at_utc": (now + timedelta(hours=wait)).isoformat(),
    }
    if status == "available":
        rec["next_eligible_at_utc"] = ""
        rec["resolved"] = True
    ledger["by_video"][video_id] = rec


def _prior_video_rows(prior_index: pd.DataFrame | None) -> list[dict]:
    if prior_index is None or prior_index.empty:
        return []
    rows = []
    for _, r in prior_index.iterrows():
        d = r.to_dict()
        if d.get("video_id") and parse_utc(d.get("published_at_utc")):
            rows.append(d)
    return rows


def window_bounds(as_of: date | datetime | str, lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> tuple[datetime, datetime]:
    if isinstance(as_of, str):
        as_of = date.fromisoformat(as_of[:10])
    if isinstance(as_of, datetime):
        as_of_d = as_of.astimezone(timezone.utc).date() if as_of.tzinfo else as_of.date()
    else:
        as_of_d = as_of
    start = datetime.combine(as_of_d - timedelta(days=int(lookback_days)), datetime.min.time(), tzinfo=timezone.utc)
    end = datetime.combine(as_of_d, datetime.max.time(), tzinfo=timezone.utc)
    return start, end


def in_window(published_at_utc, as_of, lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> bool:
    pub = parse_utc(published_at_utc)
    if pub is None:
        return False
    start, end = window_bounds(as_of, lookback_days)
    return start <= pub <= end


def require_published_at(item: dict) -> str:
    ts = item.get("published_at_utc") or item.get("published_at")
    if not ts or not parse_utc(ts):
        raise FSEUndatedRejected("no published_at: current-news ingestion refused")
    return str(ts)


def normalize_channel_id(cid: str) -> str:
    """YouTube RSS feed-level yt:channelId omits the UC prefix; entries include it."""
    cid = (cid or "").strip()
    if not cid:
        return ""
    if cid.startswith("UC"):
        return cid
    return "UC" + cid


def verify_channel(resolved: dict, cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    cid = normalize_channel_id(str(resolved.get("channel_id") or ""))
    locked = normalize_channel_id(str(cfg.get("channel_id") or CHANNEL_ID))
    if cid != locked:
        raise FSEChannelMismatch(f"channel_id {cid!r} does not match locked FSE identity {locked!r}")
    name = str(resolved.get("channel_name") or "").strip()
    if name and name != CHANNEL_NAME and name != str(cfg.get("channel_name") or CHANNEL_NAME):
        raise FSEChannelMismatch(f"channel_name {name!r} does not match {CHANNEL_NAME!r}")


def guarded_write(path: Path, payload) -> None:
    """Write only FSE evidence artifacts. Never production boards/queues/picks."""
    name = path.name
    if _BLOCKED_NAME.search(name):
        raise FSEMonitorWriteBlocked(f"refused write to frozen/pick surface {name}")
    if name.startswith("board_") and name.endswith(".csv"):
        raise FSEMonitorWriteBlocked(f"refused write to board CSV {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, pd.DataFrame):
        payload.to_csv(path, index=False)
        return
    if isinstance(payload, (dict, list)):
        path.write_text(json.dumps(payload, indent=2, default=str) + "\n")
        return
    path.write_text(str(payload))


def refuse_score_write(columns, path: Path | str | None = None) -> None:
    blocked = [c for c in columns if c in SCORE_DENYLIST]
    dest = Path(path).name if path else "score-bearing field"
    raise FSEMonitorWriteBlocked(
        f"FSE monitor cannot write score-bearing fields {blocked or list(columns)} to {dest}"
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fmt_ts(seconds: float) -> str:
    s = max(0, int(float(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{sec:02d}"
    return f"{m}:{sec:02d}"


def parse_rss(xml_text: str, discovered_at: datetime | None = None) -> list[dict]:
    discovered_at = discovered_at or utc_now()
    root = ET.fromstring(xml_text)
    feed_cid = normalize_channel_id((root.findtext(f"{YT}channelId") or "").strip())
    feed_title = (root.findtext(f"{ATOM}title") or "").strip()
    if feed_cid and feed_cid != CHANNEL_ID:
        raise FSEChannelMismatch(f"RSS channel_id {feed_cid!r} != {CHANNEL_ID}")
    if feed_title and feed_title != CHANNEL_NAME:
        raise FSEChannelMismatch(f"RSS title {feed_title!r} != {CHANNEL_NAME}")
    videos = []
    seen: set[str] = set()
    for entry in root.findall(f"{ATOM}entry"):
        vid = (entry.findtext(f"{YT}videoId") or "").strip()
        if not vid:
            eid = entry.findtext(f"{ATOM}id") or ""
            vid = eid.split(":")[-1].strip()
        if not vid or vid in seen:
            continue
        seen.add(vid)
        entry_cid = normalize_channel_id((entry.findtext(f"{YT}channelId") or feed_cid or CHANNEL_ID).strip())
        title = (entry.findtext(f"{ATOM}title") or "").strip()
        link_el = entry.find(f"{ATOM}link")
        url = (link_el.get("href") if link_el is not None else "") or f"https://www.youtube.com/watch?v={vid}"
        published = (entry.findtext(f"{ATOM}published") or "").strip()
        media = entry.find(f"{MEDIA}group")
        desc = ""
        if media is not None:
            desc_el = media.find(f"{MEDIA}description")
            desc = (desc_el.text or "").strip() if desc_el is not None else ""
        is_short = "/shorts/" in url.lower() or "#shorts" in title.lower()
        videos.append(
            {
                "video_id": vid,
                "channel_id": entry_cid,
                "channel_name": CHANNEL_NAME,
                "title": title,
                "url": url,
                "published_at_utc": published,
                "discovered_at_utc": discovered_at.isoformat(),
                "duration_seconds": "",
                "is_short": bool(is_short),
                "live_or_premiere": "unknown",
                "video_status": "listed",
                "transcript_status": "unknown",
                "caption_type": "",
                "transcript_language": "",
                "duplicate_of_video_id": "",
                "retrieval_error": "",
                "description": desc,
            }
        )
    return videos


def discover_via_rss(*, fetch_text=None, pause_s: float = 1.0) -> tuple[list[dict], dict]:
    """Enumerate recent uploads from the canonical channel RSS feed."""
    meta = {"source_method": "youtube_rss", "url": RSS_URL, "ok": False, "error": ""}
    try:
        if fetch_text is not None:
            body = fetch_text(RSS_URL)
            meta["fetched_at_utc"] = utc_now().isoformat()
        else:
            import httpx

            from ppr_engine.config import HTTP_TIMEOUT, USER_AGENT

            time.sleep(max(0.0, float(pause_s)))
            with httpx.Client(headers={"User-Agent": USER_AGENT, "Accept": "application/atom+xml"}, timeout=HTTP_TIMEOUT, follow_redirects=True) as client:
                resp = client.get(RSS_URL)
                resp.raise_for_status()
                body = resp.text
            meta["http_status"] = resp.status_code
            meta["fetched_at_utc"] = utc_now().isoformat()
        videos = parse_rss(body)
        for v in videos:
            verify_channel(v)
        meta["ok"] = True
        meta["n_entries"] = len(videos)
        return videos, meta
    except FSEChannelMismatch:
        raise
    except Exception as exc:  # noqa: BLE001
        meta["error"] = f"{type(exc).__name__}: {exc}"
        return [], meta


def _ytdlp_published_at(entry: dict) -> str:
    ts = entry.get("timestamp") or entry.get("release_timestamp")
    if ts:
        try:
            return datetime.fromtimestamp(int(ts), tz=timezone.utc).isoformat()
        except (TypeError, ValueError, OSError):
            pass
    ud = str(entry.get("upload_date") or "").strip()
    if len(ud) == 8 and ud.isdigit():
        return datetime(int(ud[:4]), int(ud[4:6]), int(ud[6:8]), tzinfo=timezone.utc).isoformat()
    return ""


def _hydrate_published_at(ydl, video_id: str) -> str:
    try:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
    except Exception:
        return ""
    return _ytdlp_published_at(info or {})


def discover_via_ytdlp(
    *,
    max_videos: int = 80,
    pause_s: float = 1.0,
    known_dated_ids: set[str] | None = None,
    max_hydrate_per_run: int = 5,
) -> tuple[list[dict], dict]:
    """Channel tab extraction. RSS only holds ~15 items; 21 days needs this.

    Flat extraction has IDs but not publish times. Hydrate dates only for IDs
    not already dated. Undated videos are not ingested.
    """
    meta = {"source_method": "yt_dlp", "ok": False, "error": "", "n_entries": 0, "n_hydrated": 0}
    try:
        import yt_dlp
    except ImportError:
        meta["error"] = "yt_dlp not installed"
        return [], meta
    time.sleep(max(0.0, float(pause_s)))
    urls = [
        f"https://www.youtube.com/channel/{CHANNEL_ID}/videos",
        f"https://www.youtube.com/channel/{CHANNEL_ID}/shorts",
        f"https://www.youtube.com/channel/{CHANNEL_ID}/streams",
    ]
    known_dated_ids = set(known_dated_ids or ())
    discovered_at = utc_now()
    by_id: dict[str, dict] = {}
    try:
        flat_opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "extract_flat": "in_playlist",
            "playlistend": int(max_videos),
            "ignore_no_formats_error": True,
        }
        hydrate_opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "noplaylist": True,
            "ignore_no_formats_error": True,
        }
        need_hydrate: list[str] = []
        with yt_dlp.YoutubeDL(flat_opts) as ydl:
            for url in urls:
                info = ydl.extract_info(url, download=False)
                entries = (info or {}).get("entries") or []
                ch = (info or {}).get("channel_id") or CHANNEL_ID
                verify_channel({"channel_id": ch, "channel_name": CHANNEL_NAME})
                for entry in entries:
                    if not entry:
                        continue
                    vid = str(entry.get("id") or "").strip()
                    if not vid or vid in by_id or vid in known_dated_ids:
                        continue
                    published = _ytdlp_published_at(entry)
                    dur = entry.get("duration")
                    is_short = "/shorts/" in url or (dur not in (None, "") and float(dur) <= 60)
                    rec = {
                        "video_id": vid,
                        "channel_id": CHANNEL_ID,
                        "channel_name": CHANNEL_NAME,
                        "title": (entry.get("title") or "").strip(),
                        "url": entry.get("url") or entry.get("webpage_url") or f"https://www.youtube.com/watch?v={vid}",
                        "published_at_utc": published,
                        "discovered_at_utc": discovered_at.isoformat(),
                        "duration_seconds": dur if dur not in (None, "") else "",
                        "is_short": is_short,
                        "live_or_premiere": "live" if entry.get("was_live") or entry.get("live_status") in {"is_live", "was_live"} else "none",
                        "video_status": "listed",
                        "transcript_status": "unknown",
                        "caption_type": "",
                        "transcript_language": "",
                        "duplicate_of_video_id": "",
                        "retrieval_error": "",
                    }
                    by_id[vid] = rec
                    if not published:
                        need_hydrate.append(vid)
        n_hyd = 0
        max_hydrate = int(max_hydrate_per_run if max_hydrate_per_run is not None else 5)
        if need_hydrate:
            need_hydrate = need_hydrate[:max(0, max_hydrate)]
            with yt_dlp.YoutubeDL(hydrate_opts) as ydl:
                for vid in need_hydrate:
                    time.sleep(max(0.2, min(float(pause_s), 0.5)))
                    published = _hydrate_published_at(ydl, vid)
                    n_hyd += 1
                    if published:
                        by_id[vid]["published_at_utc"] = published
                    else:
                        # fail-closed: no published_at → drop from current-news ingest
                        by_id.pop(vid, None)
        dated = [v for v in by_id.values() if parse_utc(v.get("published_at_utc"))]
        meta["ok"] = True
        meta["n_entries"] = len(dated)
        meta["n_hydrated"] = n_hyd
        return dated, meta
    except FSEChannelMismatch:
        raise
    except Exception as exc:  # noqa: BLE001
        meta["error"] = f"{type(exc).__name__}: {exc}"
        dated = [v for v in by_id.values() if parse_utc(v.get("published_at_utc"))]
        return dated, meta


def merge_discoveries(*groups: list[dict]) -> list[dict]:
    by_id: dict[str, dict] = {}
    for group in groups:
        for v in group or []:
            vid = str(v.get("video_id") or "")
            if not vid:
                continue
            if vid not in by_id:
                by_id[vid] = v
                continue
            # prefer a row that already has published_at
            if not parse_utc(by_id[vid].get("published_at_utc")) and parse_utc(v.get("published_at_utc")):
                by_id[vid] = v
    return list(by_id.values())


def discover_recent(
    *,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    pause_s: float = 1.0,
    fetch_text=None,
    prior_index: pd.DataFrame | None = None,
) -> tuple[list[dict], dict]:
    rss_videos, rss_meta = discover_via_rss(fetch_text=fetch_text, pause_s=pause_s)
    ytdlp_videos, ytdlp_meta = ([], {"source_method": "yt_dlp", "ok": False, "skipped": "rss_only_test_fetch"})
    prior_rows = _prior_video_rows(prior_index)
    if fetch_text is None:
        known = {str(v.get("video_id") or "") for v in rss_videos} | {str(v.get("video_id") or "") for v in prior_rows}
        ytdlp_videos, ytdlp_meta = discover_via_ytdlp(
            max_videos=max(40, int(lookback_days) * 4),
            pause_s=pause_s,
            known_dated_ids=known,
            max_hydrate_per_run=5,
        )
    videos = merge_discoveries(rss_videos, ytdlp_videos, prior_rows)
    ok = bool(rss_meta.get("ok") or ytdlp_meta.get("ok") or bool(prior_rows))
    method = "youtube_rss"
    if ytdlp_meta.get("ok"):
        method = "youtube_rss+yt_dlp" if rss_meta.get("ok") else "yt_dlp"
    meta = {
        "source_method": method,
        "ok": ok,
        "error": "" if ok else (rss_meta.get("error") or ytdlp_meta.get("error") or "discovery failed"),
        "rss": rss_meta,
        "yt_dlp": ytdlp_meta,
        "n_entries": len(videos),
    }
    return videos, meta


def filter_index(videos: list[dict], as_of, lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> list[dict]:
    out = []
    for v in videos:
        try:
            require_published_at(v)
        except FSEUndatedRejected:
            continue
        verify_channel(v)
        if in_window(v["published_at_utc"], as_of, lookback_days):
            out.append(v)
    # de-dupe by video_id, keep first
    seen: set[str] = set()
    deduped = []
    for v in out:
        if v["video_id"] in seen:
            continue
        seen.add(v["video_id"])
        deduped.append(v)
    return deduped


def _garbled_rate(segments: list[dict]) -> float:
    if not segments:
        return 1.0
    n_bad = 0
    for s in segments:
        t = str(s.get("text") or "").strip()
        letters = sum(ch.isalpha() for ch in t)
        if not t or letters < max(1, int(0.3 * len(t))):
            n_bad += 1
    return n_bad / len(segments)


def quality_tier(caption_type: str, garbled: float, has_transcript: bool) -> str:
    if not has_transcript:
        return "no_transcript"
    if garbled >= 0.35:
        return "low_text_quality"
    if (caption_type or "") == "manual" and garbled < 0.10:
        return "high_text_quality"
    if garbled < 0.25:
        return "usable_auto_caption"
    return "low_text_quality"


def player_matchability(segments: list[dict], idx: dict) -> str:
    blob = " ".join(str(s.get("text") or "") for s in segments)
    nblob = " " + norm_name(blob) + " "
    hits = 0
    for full in idx.get("full", {}):
        if len(full.split()) >= 2 and f" {full} " in nblob:
            hits += 1
    if hits >= 3:
        return "high"
    if hits >= 1:
        return "partial"
    return "none"


def render_txt(segments: list[dict]) -> str:
    lines = []
    for s in segments:
        start = s.get("start_seconds")
        if start is None:
            continue
        text = str(s.get("text") or "").replace("\n", " ").strip()
        lines.append(f"[{_fmt_ts(float(start))}] {text}")
    return "\n".join(lines) + ("\n" if lines else "")


def content_hash(segments: list[dict]) -> str:
    blob = json.dumps(
        [{"start_seconds": s.get("start_seconds"), "text": s.get("text")} for s in segments],
        ensure_ascii=False,
        sort_keys=True,
    )
    return sha256_text(blob)


def save_transcript(
    *,
    video: dict,
    segments: list[dict],
    caption_type: str,
    language: str,
    source_method: str,
    transcript_dir: Path,
) -> dict:
    """Immutable raw evidence. Hash change → versioned file, never overwrite."""
    transcript_dir.mkdir(parents=True, exist_ok=True)
    h = content_hash(segments)
    record = {
        "video_id": video["video_id"],
        "channel_id": video.get("channel_id") or CHANNEL_ID,
        "title": video.get("title") or "",
        "url": video.get("url") or "",
        "published_at_utc": video.get("published_at_utc") or "",
        "retrieved_at_utc": utc_now().isoformat(),
        "caption_type": caption_type,
        "language": language,
        "source_method": source_method,
        "segments": segments,
        "content_sha256": h,
    }
    canonical = transcript_dir / f"{video['video_id']}.json"
    versioned = transcript_dir / f"{video['video_id']}.{h[:12]}.json"
    txt_path = transcript_dir / f"{video['video_id']}.txt"
    if canonical.exists():
        old = json.loads(canonical.read_text())
        old_h = old.get("content_sha256") or ""
        if old_h == h:
            return record
        # preserve original; write new retrieval as a versioned record
        old_ver = transcript_dir / f"{video['video_id']}.{old_h[:12]}.json"
        if not old_ver.exists():
            old_ver.write_text(json.dumps(old, indent=2) + "\n")
        versioned.write_text(json.dumps(record, indent=2) + "\n")
        record["prior_content_sha256"] = old_h
        record["versioned_path"] = str(versioned)
        return record
    canonical.write_text(json.dumps(record, indent=2) + "\n")
    txt_path.write_text(render_txt(segments))
    if not versioned.exists():
        versioned.write_text(json.dumps(record, indent=2) + "\n")
    return record


def load_cached_transcript(video_id: str, transcript_dir: Path) -> dict | None:
    path = Path(transcript_dir) / f"{video_id}.json"
    if not path.exists():
        return None
    try:
        rec = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    segs = rec.get("segments") or []
    if not segs:
        return None
    return {
        "status": "available",
        "segments": segs,
        "caption_type": rec.get("caption_type") or "auto_generated",
        "language": rec.get("language") or "en",
        "source_method": f"cache:{rec.get('source_method') or 'prior_retrieval'}",
        "content_sha256": rec.get("content_sha256") or "",
    }


def _try_youtube_transcript_api(video_id: str, languages: list[str]) -> dict | None:
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        return None
    try:
        api = YouTubeTranscriptApi()
        fetched = api.fetch(video_id, languages=languages)
        caption_type = "auto_generated" if getattr(fetched, "is_generated", True) else "manual"
        segs = []
        for snip in fetched:
            start = getattr(snip, "start", None)
            dur = getattr(snip, "duration", None)
            text = getattr(snip, "text", None)
            if start is None and isinstance(snip, dict):
                start = snip.get("start")
                dur = snip.get("duration")
                text = snip.get("text")
            segs.append({"start_seconds": float(start or 0), "duration_seconds": float(dur or 0), "text": str(text or "")})
        if not segs:
            return {"status": "unavailable"}
        lang = getattr(fetched, "language_code", None) or (languages[0] if languages else "en")
        return {
            "status": "available",
            "segments": segs,
            "caption_type": caption_type,
            "language": lang,
            "source_method": "youtube_transcript_api",
        }
    except Exception as exc:  # noqa: BLE001
        name = type(exc).__name__
        if "Disabled" in name or "disabled" in str(exc).lower():
            return {"status": "disabled", "error": str(exc)}
        if "Unavailable" in name or "not available" in str(exc).lower():
            return {"status": "unavailable", "error": str(exc)}
        if "NoTranscriptFound" in name or "language" in str(exc).lower():
            return {"status": "language_unavailable", "error": str(exc)}
        return {"status": "retrieval_failed", "error": f"{name}: {exc}"}


def _parse_json3(payload: dict) -> list[dict]:
    segs = []
    for ev in payload.get("events") or []:
        if "segs" not in ev:
            continue
        text = "".join(s.get("utf8") or "" for s in ev.get("segs") or []).strip()
        if not text:
            continue
        start = float(ev.get("tStartMs") or 0) / 1000.0
        dur = float(ev.get("dDurationMs") or 0) / 1000.0
        segs.append({"start_seconds": start, "duration_seconds": dur, "text": text})
    return segs


def _try_timedtext(video_id: str, languages: list[str], *, fetch_text=None, pause_s: float = 1.0) -> dict | None:
    try:
        import httpx

        from ppr_engine.config import HTTP_TIMEOUT, USER_AGENT
    except ImportError:
        httpx = None  # type: ignore
        USER_AGENT = "ppr-engine-fse-monitor"
        HTTP_TIMEOUT = 20.0
    for lang in languages:
        url = f"https://www.youtube.com/api/timedtext?v={video_id}&lang={lang}&fmt=json3"
        try:
            if fetch_text is not None:
                body = fetch_text(url)
            else:
                time.sleep(max(0.0, float(pause_s)))
                with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=HTTP_TIMEOUT, follow_redirects=True) as client:
                    resp = client.get(url)
                    if resp.status_code == 404:
                        continue
                    if resp.status_code >= 400 or not resp.text.strip():
                        continue
                    body = resp.text
            if not body or not body.strip():
                continue
            payload = json.loads(body)
            segs = _parse_json3(payload)
            if segs:
                return {
                    "status": "available",
                    "segments": segs,
                    "caption_type": "auto_generated",
                    "language": lang,
                    "source_method": "youtube_timedtext",
                }
        except Exception:
            continue
    return None


def retrieve_transcript(
    video: dict,
    *,
    languages: list[str] | None = None,
    transcript_fn=None,
    fetch_text=None,
    pause_s: float = 1.0,
    cache_dir: Path | None = None,
) -> dict:
    """Public captions only. Never fabricate. Never use login/cookies/CAPTCHA bypass.

    Cached raw transcripts are preferred so a later API miss does not erase evidence
    or report “no claims” when the meaning is “could not re-fetch.”
    """
    languages = languages or ["en", "en-US", "en-GB"]
    if transcript_fn is not None:
        return transcript_fn(video)
    if video.get("video_status") == "upcoming":
        return {"status": "not_yet_published", "segments": [], "caption_type": "", "language": "", "source_method": ""}
    if cache_dir is not None:
        cached = load_cached_transcript(video["video_id"], cache_dir)
        if cached:
            return cached
    result = _try_youtube_transcript_api(video["video_id"], languages)
    if result and result.get("status") == "available":
        return result
    timed = _try_timedtext(video["video_id"], languages, fetch_text=fetch_text, pause_s=pause_s)
    if timed and timed.get("status") == "available":
        return timed
    if result:
        return {**result, "segments": result.get("segments") or []}
    return {"status": "retrieval_failed", "segments": [], "caption_type": "", "language": "", "source_method": "", "error": "no public caption track retrieved"}


def load_player_board(path: Path | None = None) -> pd.DataFrame:
    for cand in (
        path,
        OUTPUT_DIR / "board_2026_8.csv",
        OUTPUT_DIR / "draft_prep_board.csv",
        OUTPUT_DIR / "definitive_player_board.csv",
    ):
        if cand is not None and Path(cand).exists():
            df = pd.read_csv(cand)
            if "player_name" not in df.columns and "name" in df.columns:
                df["player_name"] = df["name"]
            if "player_id" not in df.columns:
                df["player_id"] = ""
            return df
    return pd.DataFrame(columns=["player_id", "player_name", "pos", "team", "adp"])


def _relation(prior_text: str, cur_text: str, kind: str) -> str:
    a = (prior_text or "").lower()
    b = (cur_text or "").lower()
    if not a or not b:
        return "repeats"
    neg_a = any(w in a for w in ("out for", "torn", "released", "suspended", "backup"))
    pos_a = any(w in a for w in ("cleared", "healthy", "starter", "activated", "signed"))
    neg_b = any(w in b for w in ("out for", "torn", "released", "suspended", "backup"))
    pos_b = any(w in b for w in ("cleared", "healthy", "starter", "activated", "signed"))
    if (neg_a and pos_b) or (pos_a and neg_b):
        return "contradicts"
    if kind in {"injury", "eligibility"} and ("out" in a) != ("out" in b):
        return "contradicts"
    return "repeats"


def build_changes(
    *,
    prior_index: pd.DataFrame,
    prior_claims: pd.DataFrame,
    videos: list[dict],
    claims: pd.DataFrame,
    detected_at: datetime,
) -> pd.DataFrame:
    rows = []
    prior_vids = set(prior_index["video_id"].astype(str)) if prior_index is not None and not prior_index.empty and "video_id" in prior_index.columns else set()
    prior_claim_ids = set(prior_claims["claim_id"].astype(str)) if prior_claims is not None and not prior_claims.empty and "claim_id" in prior_claims.columns else set()
    prior_by_group = {}
    if prior_claims is not None and not prior_claims.empty and "duplicate_claim_group" in prior_claims.columns:
        for _, r in prior_claims.iterrows():
            prior_by_group.setdefault(str(r["duplicate_claim_group"]), []).append(r)

    for v in videos:
        if v["video_id"] not in prior_vids:
            rows.append(
                {
                    "change_id": sha256_text(f"new_video|{v['video_id']}|{detected_at.isoformat()}")[:16],
                    "detected_at_utc": detected_at.isoformat(),
                    "change_type": "new_video",
                    "video_id": v["video_id"],
                    "claim_id": "",
                    "duplicate_claim_group": "",
                    "player_id": "",
                    "player_name": "",
                    "summary": v.get("title") or "",
                    "prior_state": "",
                    "current_state": v.get("transcript_status") or "",
                    "priority": "medium",
                    "required_human_action": "review if high-priority claims appear",
                }
            )
            if v.get("transcript_status") == "available":
                rows.append(
                    {
                        "change_id": sha256_text(f"new_transcript|{v['video_id']}")[:16],
                        "detected_at_utc": detected_at.isoformat(),
                        "change_type": "new_transcript",
                        "video_id": v["video_id"],
                        "claim_id": "",
                        "duplicate_claim_group": "",
                        "player_id": "",
                        "player_name": "",
                        "summary": "transcript now available",
                        "prior_state": "",
                        "current_state": v.get("caption_type") or "",
                        "priority": "low",
                        "required_human_action": "none",
                    }
                )

    if claims is None or claims.empty:
        return pd.DataFrame(rows)

    for _, r in claims.iterrows():
        cid = str(r.get("claim_id") or "")
        if cid not in prior_claim_ids:
            rows.append(
                {
                    "change_id": sha256_text(f"new_claim|{cid}")[:16],
                    "detected_at_utc": detected_at.isoformat(),
                    "change_type": "new_claim",
                    "video_id": r.get("video_id") or "",
                    "claim_id": cid,
                    "duplicate_claim_group": r.get("duplicate_claim_group") or "",
                    "player_id": r.get("player_id") or "",
                    "player_name": r.get("player_name") or "",
                    "summary": (r.get("claim_text") or "")[:240],
                    "prior_state": "",
                    "current_state": r.get("verification_status") or "",
                    "priority": "high" if r.get("primary_claim_type") in HIGH_PRIORITY_TYPES else "medium",
                    "required_human_action": "official verification" if r.get("engine_treatment") == "official_verification_needed" else "review",
                }
            )
        g = str(r.get("duplicate_claim_group") or "")
        priors = prior_by_group.get(g) or []
        if priors:
            rel = _relation(str(priors[0].get("claim_text") or ""), str(r.get("claim_text") or ""), str(r.get("primary_claim_type") or ""))
            ctype = "contradicted_claim" if rel == "contradicts" else "repeated_claim"
            rows.append(
                {
                    "change_id": sha256_text(f"{ctype}|{cid}")[:16],
                    "detected_at_utc": detected_at.isoformat(),
                    "change_type": ctype,
                    "video_id": r.get("video_id") or "",
                    "claim_id": cid,
                    "duplicate_claim_group": g,
                    "player_id": r.get("player_id") or "",
                    "player_name": r.get("player_name") or "",
                    "summary": rel,
                    "prior_state": str(priors[0].get("claim_text") or "")[:180],
                    "current_state": str(r.get("claim_text") or "")[:180],
                    "priority": "high" if ctype == "contradicted_claim" else "low",
                    "required_human_action": "resolve contradiction" if ctype == "contradicted_claim" else "none — same channel, not independent evidence",
                }
            )
        if r.get("expired") and (prior_claims is None or prior_claims.empty or not bool(priors and priors[0].get("expired"))):
            rows.append(
                {
                    "change_id": sha256_text(f"expired|{cid}")[:16],
                    "detected_at_utc": detected_at.isoformat(),
                    "change_type": "expired_claim",
                    "video_id": r.get("video_id") or "",
                    "claim_id": cid,
                    "duplicate_claim_group": g,
                    "player_id": r.get("player_id") or "",
                    "player_name": r.get("player_name") or "",
                    "summary": "no longer a current alert; archived",
                    "prior_state": "current_alert",
                    "current_state": "expired",
                    "priority": "low",
                    "required_human_action": "none",
                }
            )
    return pd.DataFrame(rows)


def join_draft_prep_context(board: pd.DataFrame, claims: pd.DataFrame) -> pd.DataFrame:
    """Appended label-only evidence. Never mutates engine scores or pick rank."""
    name_col = "player_name" if "player_name" in board.columns else "name"
    pos_col = "pos" if "pos" in board.columns else "position"
    team_col = "board_team" if "board_team" in board.columns else ("team" if "team" in board.columns else "NFL_team")
    rows = []
    claims = claims if claims is not None else pd.DataFrame()
    current = claims[claims["current_alert"].astype(bool)] if (not claims.empty and "current_alert" in claims.columns) else claims
    by_pid = {}
    by_name = {}
    if not current.empty:
        for _, r in current.iterrows():
            pid = str(r.get("player_id") or "").strip()
            if pid:
                by_pid.setdefault(pid, []).append(r)
            nm = norm_name(r.get("player_name") or r.get("player_raw_mention") or "")
            if nm:
                by_name.setdefault(nm, []).append(r)
    for _, b in board.iterrows():
        pid = str(b.get("player_id") or "").strip()
        nm = norm_name(b.get(name_col) or "")
        hits = list(by_pid.get(pid) or []) if pid else []
        if not hits:
            hits = list(by_name.get(nm) or [])
        mention_hits = [h for h in hits if str(h.get("primary_claim_type") or "") != "retrospective"]
        state_hits = [h for h in mention_hits if str(h.get("primary_claim_type") or "") in PLAYER_STATE_TYPES]
        types = sorted({str(h.get("primary_claim_type") or "") for h in state_hits if h.get("primary_claim_type")})
        hi = [
            h
            for h in state_hits
            if h.get("primary_claim_type") in HIGH_PRIORITY_TYPES and h.get("engine_treatment") != "not_actionable"
        ]
        latest = ""
        if state_hits:
            pubs = [str(h.get("published_at_utc") or "") for h in state_hits]
            latest = max(pubs) if pubs else ""
        ver_bits = sorted({str(h.get("verification_status") or "") for h in state_hits})
        ids = ",".join(str(h.get("claim_id") or "") for h in state_hits[:8])
        annotation = ""
        matched = ""
        vsrc = ""
        for h in state_hits:
            if str(h.get("verification_status") or "") == "confirmed_tier_1" and h.get("label_only_annotation"):
                annotation = str(h.get("label_only_annotation") or "")
                matched = str(h.get("matched_statement") or "")
                vsrc = str(h.get("verification_source") or "")
                break
        if not annotation:
            for h in state_hits:
                if h.get("label_only_annotation"):
                    annotation = str(h.get("label_only_annotation") or "")
                    matched = str(h.get("matched_statement") or "")
                    vsrc = str(h.get("verification_source") or "")
                    break
        rows.append(
            {
                "player_id": pid,
                "player_name": b.get(name_col) or "",
                "position": b.get(pos_col) or "",
                "team": b.get(team_col) or "",
                "adp": b.get("adp"),
                "draftscore_rank": b.get("ds_r1_rank") if "ds_r1_rank" in board.columns else b.get("adp_rank"),
                "e_ppg": b.get("e_ppg"),
                "e_games": b.get("e_games"),
                "e_points": b.get("e_points"),
                "data_completeness_tier": b.get("data_completeness_tier") if "data_completeness_tier" in board.columns else b.get("data_completeness"),
                "team_change": b.get("team_change"),
                "roster_adp_conflict_flag": b.get("adp_vs_roster_conflict") if "adp_vs_roster_conflict" in board.columns else b.get("roster_adp_conflict_flag"),
                "recent_fse_mention_count": len(mention_hits),
                "recent_fse_player_state_claim_count": len(state_hits),
                "recent_fse_high_priority_claim_count": len(hi),
                "recent_fse_claim_types": "|".join(types),
                "recent_fse_latest_claim_at": latest,
                "recent_fse_verification_summary": "|".join(ver_bits),
                "recent_fse_review_url_or_claim_ids": ids,
                "recent_fse_label_only_annotation": annotation,
                "recent_fse_matched_statement": matched,
                "recent_fse_verification_source": vsrc,
                "score_changed_by_fse": False,
                "pick_changed_by_fse": False,
            }
        )
    ctx = pd.DataFrame(rows)
    ctx["score_changed_by_fse"] = False
    ctx["pick_changed_by_fse"] = False
    return ctx


def _engine_flags(board: pd.DataFrame, player_id: str, player_name: str) -> dict:
    if board is None or board.empty:
        return {}
    name_col = "player_name" if "player_name" in board.columns else "name"
    hit = pd.DataFrame()
    if player_id and "player_id" in board.columns:
        hit = board[board["player_id"].astype(str) == str(player_id)]
    if hit.empty:
        hit = board[board[name_col].map(norm_name) == norm_name(player_name)]
    if hit.empty:
        return {}
    r = hit.iloc[0]
    return {
        "team_change": r.get("team_change"),
        "adp_vs_roster_conflict": r.get("adp_vs_roster_conflict", r.get("roster_adp_conflict_flag")),
        "limited_history": r.get("limited_history"),
        "overlay_applied_to_e_games": r.get("overlay_applied_to_e_games"),
        "data_completeness_tier": r.get("data_completeness_tier", r.get("data_completeness")),
    }


def write_review_md(claims: pd.DataFrame, board: pd.DataFrame, path: Path, as_of: str, window: tuple[datetime, datetime]) -> None:
    lines = [
        "# FSE 21-day (3-week) claim review",
        "",
        "Research-only. **This claim does not change e_ppg, e_games, e_points, DraftScore, or pick recommendations.**",
        "",
        f"Window (UTC): `{window[0].date()}` through `{window[1].date()}` inclusive. As-of `{as_of}`.",
        "",
        "Channel: Fantasy Stock Exchange (`UCnW5EElk92fFI1htFAKKunQ`). One channel is one source; repeats are not consensus.",
        "",
    ]
    if claims is None or claims.empty:
        lines.append("No extractable timestamped claims in this window (or retrieval failed — see run manifest).")
        path.write_text("\n".join(lines) + "\n")
        return
    work = claims.copy()
    work["_pri"] = work.apply(lambda r: review_priority(r.to_dict()), axis=1)
    work = work.sort_values(["_pri", "published_at_utc"], ascending=[True, False])
    shown = work[work["current_alert"].astype(bool)] if "current_alert" in work.columns else work
    shown = shown.head(40)
    for _, r in shown.iterrows():
        vid = r.get("video_id") or ""
        start = r.get("start_seconds")
        url = r.get("video_url") or f"https://www.youtube.com/watch?v={vid}"
        ts_url = f"{url}&t={int(float(start or 0))}s" if start is not None and pd.notna(start) else url
        flags = _engine_flags(board, str(r.get("player_id") or ""), str(r.get("player_name") or ""))
        lines += [
            f"## {r.get('player_name') or r.get('player_raw_mention') or 'unresolved'} — `{r.get('primary_claim_type')}`",
            "",
            f"- Resolution: `{r.get('player_resolution_status')}` · player_id `{r.get('player_id') or ''}`",
            f"- Mode: `{r.get('claim_mode')}` · treatment: `{r.get('engine_treatment')}` · verification: `{r.get('verification_status')}`",
            f"- Published: `{r.get('published_at_utc')}` · caption: `{r.get('caption_type')}` · hash `{r.get('transcript_hash')}`",
            f"- Timestamp: `{_fmt_ts(float(r.get('start_seconds') or 0))}`–`{_fmt_ts(float(r.get('end_seconds') or 0))}` · [source]({ts_url})",
            f"- Duplicate group: `{r.get('duplicate_claim_group')}` (same channel; not independent evidence)",
            f"- Expired/current alert: expired=`{r.get('expired')}` current_alert=`{r.get('current_alert')}`",
            f"- Engine labels (context only, unchanged): team_change=`{flags.get('team_change')}` ADP/roster conflict=`{flags.get('adp_vs_roster_conflict')}` limited_history=`{flags.get('limited_history')}` overlay_applied=`{flags.get('overlay_applied_to_e_games')}`",
            "",
            f"> {r.get('transcript_excerpt') or r.get('claim_text')}",
            "",
            "**This claim does not change e_ppg, e_games, e_points, DraftScore, or pick recommendations.**",
            "",
        ]
    archived = work[~work["current_alert"].astype(bool)] if "current_alert" in work.columns else pd.DataFrame()
    if not archived.empty:
        lines += ["## Archived / expired (not current alerts)", ""]
        for _, r in archived.head(20).iterrows():
            lines.append(
                f"- `{r.get('player_name') or r.get('player_raw_mention')}` `{r.get('primary_claim_type')}` {r.get('published_at_utc')} — archived, retrievable by claim_id `{r.get('claim_id')}`"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def write_report(ctx: dict, path: Path) -> None:
    claims = ctx.get("claims_df")
    videos = ctx.get("index_df")
    quality = ctx.get("quality_df")
    changes = ctx.get("changes_df")
    n_claims = 0 if claims is None or claims.empty else len(claims)
    by_type = claims["primary_claim_type"].value_counts().to_dict() if n_claims else {}
    by_res = claims["player_resolution_status"].value_counts().to_dict() if n_claims else {}
    by_ver = claims["verification_status"].value_counts().to_dict() if n_claims else {}
    hi = []
    if n_claims:
        cur = claims[claims["current_alert"].astype(bool)] if "current_alert" in claims.columns else claims
        cur = cur[cur["primary_claim_type"].isin(HIGH_PRIORITY_TYPES)].copy()
        cur["_pri"] = cur.apply(lambda r: review_priority(r.to_dict()), axis=1)
        cur = cur.sort_values(["_pri", "published_at_utc"], ascending=[True, False])
        who = cur["player_id"].fillna("").astype(str)
        who = who.where(who.str.len() > 0, cur["player_raw_mention"].astype(str))
        cur["_who"] = who
        cur = cur.drop_duplicates(["_who", "primary_claim_type"], keep="first")
        hi = cur.head(25).to_dict("records")
    q_counts = quality["quality_tier"].value_counts().to_dict() if quality is not None and not quality.empty else {}
    t_counts = videos["transcript_status"].value_counts().to_dict() if videos is not None and not videos.empty else {}
    change_counts = changes["change_type"].value_counts().to_dict() if changes is not None and not changes.empty else {}
    err = ctx.get("errors") or []
    lines = [
        "# Fantasy Stock Exchange 21-day (3-week) transcript monitor",
        "",
        "## Research-only / label-only boundary",
        "",
        "This monitor is **not** a projection model, expert-ranking override, ADP substitute, or news-based score-adjustment system. It must never automatically change `e_ppg`, `e_games`, `e_points`, `e_ppg_z`, `p_model`, `health_factor`, DraftScore, Spec A, slot policy, the overlay gate, or `ppr-engine pick`. Current YouTube commentary cannot be point-in-time backtested as a historic season-projection source merely because it is timestamped today.",
        "",
        "**Allowed:** show mentions; preserve exact claim + transcript timestamp + video metadata; classify; flag for human review; link existing display labels without changing them; official-source verification workflow; daily diffs.",
        "",
        "**Forbidden:** treat rankings/must-draft as numeric projections; auto haircut or role remap; treat FSE as official injury/roster/eligibility/depth-chart source; ingest undated items; call a mention confirmed because the channel published it; write production board score columns or queue/pick files.",
        "",
        f"Scoring lock: `ppr_8team_v1` / `{LOCKED_HASH}` (runtime `{scoring_hash()}`). Overlay remains `production=false`. `promotion.evaluate()` remains the only fail-closed route to a pick-affecting change. FSE modules do not import `pick_dispatch` or `draft_score`.",
        "",
        f"**Frozen-surface confirmation:** Spec A, DraftScore, slot policy, `ppr-engine pick`, `apply_2026.py` score computation, and overlay production were not modified. `score_changed_by_fse` and `pick_changed_by_fse` are always false. No FSE data changed e_ppg, e_games, e_points, DraftScore, Spec A, slot policy, overlay production, or pick.",
        "",
        "## Channel and window",
        "",
        f"- channel_name: `{CHANNEL_NAME}`",
        f"- channel_handle: `{CHANNEL_HANDLE}`",
        f"- channel_id: `{CHANNEL_ID}`",
        f"- channel_url: `{CHANNEL_URL}`",
        f"- as_of: `{ctx.get('as_of')}`",
        f"- lookback_days: `{ctx.get('lookback_days')}`",
        f"- UTC window: `{ctx.get('window_start')}` through `{ctx.get('window_end')}` inclusive",
        f"- discovery method: `{ctx.get('discovery_method')}`",
        "",
        "## Discovery and transcripts",
        "",
        f"- videos in window: **{ctx.get('n_videos', 0)}**",
        f"- transcript status counts: `{t_counts}`",
        f"- quality tiers (usability, not truth): `{q_counts}`",
        f"- retrieval limitations: `{ctx.get('retrieval_notes') or 'public captions only; no login/cookies/CAPTCHA bypass'}`",
        f"- errors: `{err or 'none'}`",
        "",
        "If discovery or retrieval failed, prior successful outputs were preserved. A failed fetch is not reported as “no claims.” Titles/descriptions are never used as transcript substitutes.",
        "",
        "## Claims",
        "",
        f"- claim count: **{n_claims}**",
        f"- by primary category: `{by_type}`",
        f"- player_resolution_status: `{by_res}`",
        f"- verification_status: `{by_ver}`",
        f"- unresolved high-priority factual claims: **{ctx.get('n_unresolved_high', 0)}**",
        f"- independent-source count per duplicate group: always 1 (same channel is not consensus).",
        "",
        "### High-priority player claims",
        "",
        "| player | type | published_at_utc | t0–t1 | verification | treatment | required action | source |",
        "|---|---|---|---|---|---|---|---|",
    ]
    if not hi:
        lines.append("| — | — | — | — | — | — | none this run | — |")
    for r in hi:
        t0 = _fmt_ts(float(r.get("start_seconds") or 0))
        t1 = _fmt_ts(float(r.get("end_seconds") or 0))
        url = r.get("video_url") or ""
        action = "official Tier 1 check" if r.get("engine_treatment") == "official_verification_needed" else "human review"
        lines.append(
            f"| {r.get('player_name') or r.get('player_raw_mention')} | {r.get('primary_claim_type')} | {r.get('published_at_utc')} | {t0}–{t1} | {r.get('verification_status')} | {r.get('engine_treatment')} | {action} | [{r.get('video_id')}]({url}&t={int(float(r.get('start_seconds') or 0))}s) |"
        )
    lines += [
        "",
        "Every row above is FSE analyst speech, not an official confirmation. `claim_time_valid=yes` means only that the claim was made at a known time.",
        "",
        "## Diff vs prior run",
        "",
        f"`{change_counts or 'first run or no prior manifest'}`",
        "",
        "## Expiry",
        "",
        "Transaction and confirmed eligibility: expire only when superseded by a newer official record (not implemented as auto-score). Injury / practice / role / camp: expire as current alerts after 7 days unless refreshed or independently verified. Rankings/opinions: archived; they do not outlive the 21-day monitoring window as current alerts. Expired claims remain in the claims CSV with `expired=True` / `current_alert=False`.",
        "",
        "## Verification hierarchy",
        "",
        "Tier 1 NFL/team official → Tier 2 NFL-controlled primary reporting → Tier 3 independent reporting (context only) → Tier 4 FSE/analyst (never confirmation). `confirmed_tier_*` requires a logged source URL, tier, as-of time, and matched factual statement. FSE captions are never that confirmation. Auto-captions can misidentify names; the transcript is never the confirmation.",
        "",
        f"This run's official-source pass: `{ctx.get('verification_counts') or 'n/a'}`. Label-only annotations: `{ctx.get('n_label_only', 0)}`. Retrospective claims are indexed but `current_alert=False` and are not player-state evidence.",
        "",
        "## Caption retrieval vs no-claims",
        "",
        f"`retrieval_failed` means content was not available for review yet (rate-limit/backoff). `no claims found` means a captioned video was examined and nothing extractable was found. Cached successes are reused; only failed IDs are retried, under a daily cap. Retry this run: attempted `{ctx.get('n_caption_retries_attempted', 0)}`, skipped `{ctx.get('n_caption_retries_skipped', 0)}`, cached `{ctx.get('n_cached_transcripts', 0)}`.",
        "",
        "## Tests",
        "",
        f"{ctx.get('test_summary') or 'See pytest output in the operator log. Monitor is not complete on a red suite.'}",
        "",
        "## Operational guide",
        "",
        "Daily:",
        "",
        "```bash",
        "uv run ppr-engine fse-monitor --as-of YYYY-MM-DD --lookback-days 21",
        "```",
        "",
        "Review `output/fse_recent_claim_review.md` from the top (eligibility → transactions → injury → depth chart → role → rookies → opinions). For factual claims, look up a Tier 1 official source before changing any human-facing label. Distinguish **officially verified transaction/eligibility** (Tier 1 URL logged) from **FSE analyst thinks the role will change** (opinion / manual_review). Do not treat a repeated FSE video as a second source.",
        "",
        "Join artifact `output/draft_prep_fse_context.csv` is an appended evidence layer. ADP order and the DraftScore queue remain the primary navigational views. `score_changed_by_fse` and `pick_changed_by_fse` are always false.",
        "",
    ]
    path.write_text("\n".join(lines) + "\n")


def run_monitor(
    as_of: str | date | None = None,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    *,
    discover_fn=None,
    transcript_fn=None,
    board: pd.DataFrame | None = None,
    prior_index: pd.DataFrame | None = None,
    prior_claims: pd.DataFrame | None = None,
    output_dir: Path | None = None,
    transcript_dir: Path | None = None,
    report_path: Path | None = None,
    write_outputs: bool = True,
    preserve_on_failure: bool = True,
    test_summary: str = "",
    official_roster: pd.DataFrame | None = None,
    official_injuries: pd.DataFrame | None = None,
    retry_failed_captions: bool = True,
    retry_ledger_path: Path | None = None,
    max_caption_retries: int | None = None,
    now: datetime | None = None,
) -> dict:
    ensure_dirs()
    cfg = load_config()
    retry_cfg = cfg.get("caption_retry") or {}
    lookback_days = int(lookback_days or cfg.get("lookback_days") or DEFAULT_LOOKBACK_DAYS)
    if as_of is None:
        as_of = utc_now().date().isoformat()
    if not isinstance(as_of, str):
        as_of = str(as_of)[:10]
    start, end = window_bounds(as_of, lookback_days)
    out_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    tdir = Path(transcript_dir) if transcript_dir else (DATA_DIR / "external_analyst" / "fse" / "transcripts")
    board = board if board is not None else load_player_board()
    idx = player_index(board)
    detected = now if now is not None else utc_now()
    if detected.tzinfo is None:
        detected = detected.replace(tzinfo=timezone.utc)

    if prior_index is None:
        prior_index = _read_csv(out_dir / "fse_recent_video_index.csv")
    if prior_claims is None:
        prior_claims = _read_csv(out_dir / "fse_recent_transcript_claims.csv")

    ledger_path = Path(retry_ledger_path) if retry_ledger_path is not None else (
        DATA_DIR / "external_analyst" / "fse" / "caption_retry_ledger.json"
        if out_dir.resolve() == OUTPUT_DIR.resolve()
        else out_dir / "caption_retry_ledger.json"
    )
    ledger = load_caption_retry_ledger(ledger_path)
    ledger = seed_failed_backoff(ledger, prior_index, detected, retry_cfg)

    errors: list[str] = []
    discovery_meta: dict = {}
    videos: list[dict] = []
    try:
        if discover_fn is not None:
            videos = list(discover_fn())
            discovery_meta = {"source_method": "injected", "ok": True, "n_entries": len(videos)}
            for v in videos:
                if v.get("channel_id"):
                    verify_channel(v, cfg)
        else:
            videos, discovery_meta = discover_recent(
                lookback_days=lookback_days,
                pause_s=float(cfg.get("rate_limit_seconds") or 1.0),
                prior_index=prior_index,
            )
            if not discovery_meta.get("ok"):
                errors.append(discovery_meta.get("error") or "discovery failed")
    except FSEChannelMismatch as exc:
        errors.append(str(exc))
        discovery_meta = {"source_method": "rejected_channel", "ok": False, "error": str(exc)}
        videos = []

    if not videos and errors and preserve_on_failure:
        manifest = {
            "as_of": as_of,
            "window_start": start.isoformat(),
            "window_end": end.isoformat(),
            "lookback_days": lookback_days,
            "channel_id": CHANNEL_ID,
            "discovery": discovery_meta,
            "n_videos": 0,
            "n_transcripts_available": 0,
            "n_transcripts_failed": 0,
            "n_claims": 0,
            "n_unresolved_high": 0,
            "errors": errors,
            "note": "discovery/retrieval failed; prior successful outputs were not cleared; this is not a no-claims result",
            "scoring_hash": scoring_hash(),
            "score_changed_by_fse": False,
            "pick_changed_by_fse": False,
            "run_at_utc": detected.isoformat(),
        }
        if write_outputs:
            guarded_write(out_dir / "fse_monitor_run_manifest.json", manifest)
        return {
            "as_of": as_of,
            "lookback_days": lookback_days,
            "window_start": start.isoformat(),
            "window_end": end.isoformat(),
            "n_videos": 0,
            "n_claims": 0,
            "n_unresolved_high": 0,
            "errors": errors,
            "failed": True,
            "manifest": manifest,
            "index_df": pd.DataFrame(),
            "claims_df": pd.DataFrame(),
            "quality_df": pd.DataFrame(),
            "changes_df": pd.DataFrame(),
            "context_df": pd.DataFrame(),
            "discovery_method": discovery_meta.get("source_method"),
            "retrieval_notes": "failed closed; prior outputs preserved",
            "test_summary": test_summary,
        }

    windowed = filter_index(videos, as_of, lookback_days)
    pause = float(cfg.get("rate_limit_seconds") or 1.0)
    languages = list(cfg.get("language_fallback") or ["en", "en-US", "en-GB"])
    expiry = cfg.get("expiry_days") or {}
    quality_rows = []
    claim_rows: list[dict] = []
    n_ok = 0
    n_fail = 0
    n_cached = 0
    n_retry_attempted = 0
    n_retry_skipped = 0
    n_first_fetch = 0

    prior_by_id: dict[str, dict] = {}
    if prior_index is not None and not prior_index.empty:
        for _, r in prior_index.iterrows():
            prior_by_id[str(r.get("video_id") or "")] = r.to_dict()

    plan = plan_caption_fetches(
        windowed,
        prior_by_id=prior_by_id,
        ledger=ledger,
        retry_cfg=retry_cfg,
        now=detected,
        cache_dir=tdir,
        retry_failed_captions=bool(retry_failed_captions) and transcript_fn is None,
        max_per_run_override=max_caption_retries,
    )

    for v in windowed:
        if v.get("duration_seconds") not in ("", None) and pd.notna(v.get("duration_seconds")):
            try:
                dur = float(v["duration_seconds"])
                if dur <= float(cfg.get("short_duration_seconds") or 60):
                    v["is_short"] = True
            except (TypeError, ValueError):
                pass
        vid = str(v.get("video_id") or "")
        prior = prior_by_id.get(vid) or {}
        attempted_network = False
        if transcript_fn is not None:
            tr = retrieve_transcript(
                v,
                languages=languages,
                transcript_fn=transcript_fn,
                pause_s=pause,
                cache_dir=tdir,
            )
        elif vid in plan["cache_ids"]:
            tr = retrieve_transcript(v, languages=languages, pause_s=pause, cache_dir=tdir)
            n_cached += 1
        elif vid in plan["retain"]:
            st = plan["retain"][vid]
            n_retry_skipped += 1
            tr = {
                "status": st or "retrieval_failed",
                "segments": [],
                "caption_type": prior.get("caption_type") or "",
                "language": prior.get("transcript_language") or "",
                "source_method": "",
                "error": (prior.get("retrieval_error") or "") + f"; not retried this run ({plan['skip_retry'].get(vid, 'retained')})",
            }
        elif vid in plan["retry_ids"]:
            attempted_network = True
            n_retry_attempted += 1
            tr = retrieve_transcript(v, languages=languages, pause_s=pause, cache_dir=tdir)
        else:
            attempted_network = True
            n_first_fetch += 1
            tr = retrieve_transcript(v, languages=languages, pause_s=pause, cache_dir=tdir)
        if attempted_network:
            record_caption_attempt(
                ledger,
                vid,
                str(tr.get("status") or "unknown"),
                str(tr.get("error") or ""),
                detected,
                retry_cfg,
                count_daily=vid in plan["retry_ids"],
            )
        status = tr.get("status") or "unknown"
        segs = tr.get("segments") or []
        v["transcript_status"] = status
        v["caption_type"] = tr.get("caption_type") or prior.get("caption_type") or ""
        v["transcript_language"] = tr.get("language") or prior.get("transcript_language") or ""
        v["retrieval_error"] = tr.get("error") or ""
        if v.get("is_short") and status != "available":
            v["retrieval_error"] = (v.get("retrieval_error") or "") + "; short excluded from claims without transcript"
        has = status == "available" and bool(segs)
        if has:
            n_ok += 1
            rec = save_transcript(
                video=v,
                segments=segs,
                caption_type=v["caption_type"] or "auto_generated",
                language=v["transcript_language"] or "en",
                source_method=tr.get("source_method") or "unknown",
                transcript_dir=tdir,
            )
            th = rec["content_sha256"]
            extracted = extract_claims(
                video=v,
                segments=segs,
                transcript_hash=th,
                caption_type=v["caption_type"] or rec["caption_type"],
                idx=idx,
                context_n=int(cfg.get("claim_context_segments") or 4),
            )
            claim_rows.extend(extracted)
        else:
            n_fail += 1
            th = ""
        skip_note = ""
        if vid in plan["skip_retry"]:
            skip_note = f"; retrieval_failed retained ({plan['skip_retry'][vid]}); not a no-claims result"
        quality_rows.append(
            {
                "video_id": v["video_id"],
                "transcript_status": status,
                "caption_type": v.get("caption_type") or "",
                "language": v.get("transcript_language") or "",
                "segment_count": len(segs) if has else 0,
                "character_count": sum(len(str(s.get("text") or "")) for s in segs) if has else 0,
                "garbled_segment_rate": round(garbled := (_garbled_rate(segs) if has else 1.0), 4),
                "player_matchability": player_matchability(segs, idx) if has else "none",
                "quality_tier": quality_tier(v.get("caption_type") or "", garbled, has),
                "notes": "usability only, not claim truth"
                + ("; livestream — extract cautiously" if str(v.get("live_or_premiere") or "").lower() in {"live", "premiere", "replay"} else "")
                + skip_note,
            }
        )

    index_cols = [
        "video_id",
        "channel_id",
        "channel_name",
        "title",
        "url",
        "published_at_utc",
        "discovered_at_utc",
        "duration_seconds",
        "is_short",
        "live_or_premiere",
        "video_status",
        "transcript_status",
        "caption_type",
        "transcript_language",
        "duplicate_of_video_id",
        "retrieval_error",
    ]
    index_df = pd.DataFrame(windowed)
    for c in index_cols:
        if c not in index_df.columns:
            index_df[c] = ""
    if not index_df.empty:
        index_df = index_df[index_cols]

    quality_df = pd.DataFrame(quality_rows)
    claims_df = pd.DataFrame(claim_rows)
    as_of_dt = datetime.combine(date.fromisoformat(as_of), datetime.max.time(), tzinfo=timezone.utc)
    roster = official_roster if official_roster is not None else load_official_roster()
    injuries = official_injuries if official_injuries is not None else load_official_injuries()
    if not claims_df.empty:
        claims_df = verify_claims(claims_df, roster=roster, injuries=injuries, checked_at=detected.isoformat())
        claims_df = apply_expiry(claims_df, as_of_dt, expiry)
        src_counts = independent_source_count(claims_df)
        claims_df["independent_source_count"] = claims_df["duplicate_claim_group"].map(lambda g: src_counts.get(str(g), 1))
        claims_df["independent_source_count"] = 1
        if "label_only_annotation" not in claims_df.columns:
            claims_df["label_only_annotation"] = ""
        claims_df["label_only_annotation"] = [
            r.get("label_only_annotation")
            or label_only_annotation(str(r.get("verification_status") or ""), str(r.get("primary_claim_type") or ""))
            for _, r in claims_df.iterrows()
        ]
        auto_conf = claims_df["verification_status"].isin(["confirmed_tier_1", "confirmed_tier_2"]) & (
            claims_df["verification_source"].fillna("").astype(str).str.len() == 0
        )
        claims_df.loc[auto_conf, "verification_status"] = claims_df.loc[auto_conf, "primary_claim_type"].map(
            lambda t: default_verification("factual", t)
        )
        claims_df.loc[auto_conf, "label_only_annotation"] = ""
        for c in CLAIM_COLUMNS:
            if c not in claims_df.columns:
                claims_df[c] = ""

    annotations_df = label_only_rows(claims_df if not claims_df.empty else pd.DataFrame())
    verification_counts = (
        claims_df["verification_status"].value_counts().to_dict() if not claims_df.empty else {}
    )
    n_retrospective = int((claims_df["primary_claim_type"] == "retrospective").sum()) if not claims_df.empty else 0
    n_current_state = (
        int(
            (
                claims_df["current_alert"].astype(bool)
                & claims_df["primary_claim_type"].isin(list(PLAYER_STATE_TYPES))
            ).sum()
        )
        if not claims_df.empty
        else 0
    )

    changes_df = build_changes(
        prior_index=prior_index,
        prior_claims=prior_claims,
        videos=windowed,
        claims=claims_df,
        detected_at=detected,
    )
    context_df = join_draft_prep_context(board, claims_df if not claims_df.empty else pd.DataFrame())

    n_unresolved_high = 0
    if not claims_df.empty:
        n_unresolved_high = int(
            (
                claims_df["current_alert"].astype(bool)
                & claims_df["primary_claim_type"].isin(list(HIGH_PRIORITY_TYPES))
                & claims_df["verification_status"].isin(["unverified", "verification_queued", "no_official_source_found"])
            ).sum()
        )

    hashes = {
        "index": sha256_text(index_df.to_csv(index=False) if not index_df.empty else ""),
        "claims": sha256_text(claims_df.to_csv(index=False) if not claims_df.empty else ""),
        "quality": sha256_text(quality_df.to_csv(index=False) if not quality_df.empty else ""),
    }
    manifest = {
        "as_of": as_of,
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "lookback_days": lookback_days,
        "channel_id": CHANNEL_ID,
        "channel_name": CHANNEL_NAME,
        "channel_handle": CHANNEL_HANDLE,
        "discovery": discovery_meta,
        "n_videos": int(len(windowed)),
        "n_transcripts_available": int(n_ok),
        "n_transcripts_failed": int(n_fail),
        "n_claims": int(len(claims_df)),
        "n_unresolved_high": n_unresolved_high,
        "n_cached_transcripts": int(n_cached),
        "n_caption_retries_attempted": int(n_retry_attempted),
        "n_caption_retries_skipped": int(n_retry_skipped),
        "n_caption_first_fetch": int(n_first_fetch),
        "n_label_only_annotations": int(len(annotations_df)),
        "n_retrospective_claims": n_retrospective,
        "n_current_player_state_claims": n_current_state,
        "verification_counts": verification_counts,
        "errors": errors,
        "source_hashes": hashes,
        "scoring_hash": scoring_hash(),
        "score_changed_by_fse": False,
        "pick_changed_by_fse": False,
        "run_at_utc": detected.isoformat(),
        "research_only": True,
        "label_only": True,
    }

    if write_outputs:
        guarded_write(out_dir / "fse_recent_video_index.csv", index_df if not index_df.empty else pd.DataFrame(columns=index_cols))
        guarded_write(out_dir / "fse_transcript_quality_report.csv", quality_df)
        guarded_write(
            out_dir / "fse_recent_transcript_claims.csv",
            claims_df if not claims_df.empty else pd.DataFrame(columns=CLAIM_COLUMNS),
        )
        guarded_write(out_dir / "fse_recent_claim_changes.csv", changes_df)
        guarded_write(out_dir / "fse_monitor_run_manifest.json", manifest)
        guarded_write(out_dir / "draft_prep_fse_context.csv", context_df)
        guarded_write(out_dir / "fse_label_only_annotations.csv", annotations_df)
        save_caption_retry_ledger(ledger_path, ledger)
        write_review_md(claims_df, board, out_dir / "fse_recent_claim_review.md", as_of, (start, end))
        report_ctx = {
            "as_of": as_of,
            "lookback_days": lookback_days,
            "window_start": start.isoformat(),
            "window_end": end.isoformat(),
            "n_videos": len(windowed),
            "n_unresolved_high": n_unresolved_high,
            "errors": errors,
            "claims_df": claims_df,
            "index_df": index_df,
            "quality_df": quality_df,
            "changes_df": changes_df,
            "discovery_method": discovery_meta.get("source_method"),
            "retrieval_notes": "public captions only; cache-first; retry only retrieval_failed under daily cap; no login/cookies",
            "test_summary": test_summary,
            "verification_counts": verification_counts,
            "n_label_only": int(len(annotations_df)),
            "n_caption_retries_attempted": int(n_retry_attempted),
            "n_caption_retries_skipped": int(n_retry_skipped),
            "n_cached_transcripts": int(n_cached),
        }
        dest = report_path if report_path is not None else (
            REPORTS_DIR / "fse_14day_transcript_monitor.md" if out_dir.resolve() == OUTPUT_DIR.resolve() else out_dir / "fse_14day_transcript_monitor.md"
        )
        write_report(report_ctx, dest)

    return {
        "as_of": as_of,
        "lookback_days": lookback_days,
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "n_videos": len(windowed),
        "n_claims": int(len(claims_df)),
        "n_unresolved_high": n_unresolved_high,
        "n_cached_transcripts": int(n_cached),
        "n_caption_retries_attempted": int(n_retry_attempted),
        "n_caption_retries_skipped": int(n_retry_skipped),
        "n_label_only_annotations": int(len(annotations_df)),
        "verification_counts": verification_counts,
        "annotations_df": annotations_df,
        "errors": errors,
        "failed": False,
        "manifest": manifest,
        "index_df": index_df,
        "claims_df": claims_df,
        "quality_df": quality_df,
        "changes_df": changes_df,
        "context_df": context_df,
        "discovery_method": discovery_meta.get("source_method"),
        "retrieval_notes": "public captions only",
        "test_summary": test_summary,
        "score_changed_by_fse": False,
        "pick_changed_by_fse": False,
    }
