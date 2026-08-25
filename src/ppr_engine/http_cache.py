"""Respectful HTTP fetch with hash cache (same pattern as the restaurant desk-research tool)."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from ppr_engine.config import HTTP_PAUSE_S, HTTP_TIMEOUT, USER_AGENT
from ppr_engine.paths import HTTP_CACHE_DIR, ensure_dirs


def url_hash(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def fetch_text(
    url: str,
    *,
    refresh: bool = False,
    pause: bool = True,
    pause_s: float | None = None,
    retries: int = 0,
) -> tuple[str, dict]:
    """Return (body, meta). Body is cached under data/cache/http/."""
    ensure_dirs()
    h = url_hash(url)
    body_path = HTTP_CACHE_DIR / f"{h}.txt"
    meta_path = HTTP_CACHE_DIR / f"{h}.json"

    if body_path.exists() and not refresh:
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"url": url}
        return body_path.read_text(errors="ignore"), meta

    wait = HTTP_PAUSE_S if pause_s is None else pause_s
    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        if pause:
            time.sleep(wait if attempt == 0 else wait * (attempt + 1))
        try:
            with httpx.Client(headers=headers, follow_redirects=True, timeout=HTTP_TIMEOUT) as client:
                resp = client.get(url)
                if resp.status_code == 429 and attempt < retries:
                    last_exc = httpx.HTTPStatusError("429", request=resp.request, response=resp)
                    continue
                resp.raise_for_status()
                text = resp.text
            break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt >= retries:
                raise
    else:
        raise last_exc or RuntimeError(f"fetch failed: {url}")

    meta = {
        "url": url,
        "status_code": resp.status_code,
        "content_type": resp.headers.get("content-type", ""),
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "bytes": len(text.encode("utf-8", errors="ignore")),
    }
    body_path.write_text(text, errors="ignore")
    meta_path.write_text(json.dumps(meta, indent=2))
    return text, meta


def fetch_json(url: str, *, refresh: bool = False, **kwargs) -> tuple[object, dict]:
    text, meta = fetch_text(url, refresh=refresh, **kwargs)
    return json.loads(text), meta
