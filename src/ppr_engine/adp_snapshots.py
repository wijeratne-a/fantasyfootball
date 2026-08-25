"""Immutable FFC ADP snapshots, freshness gates, and movement (NA if missing)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ppr_engine.config import (
    ADP_FORMAT,
    ADP_FRESH_HOURS_BLOCK,
    ADP_FRESH_HOURS_WARNING,
    ADP_SOURCE,
    APPLY_SEASON,
    LEAGUE_TEAMS,
)
from ppr_engine.names import norm_name
from ppr_engine.paths import CACHE_DIR, ensure_dirs

SNAP_DIR = CACHE_DIR / "adp_snapshots"
MANIFEST_PATH = SNAP_DIR / "manifest.jsonl"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(ts: datetime | None) -> str:
    if ts is None:
        return ""
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc).isoformat()


def _parse_ts(v) -> datetime | None:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    ts = pd.Timestamp(v)
    if pd.isna(ts):
        return None
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.to_pydatetime()


def content_hash(adp: pd.DataFrame) -> str:
    if adp is None or adp.empty:
        return hashlib.sha256(b"").hexdigest()
    name_col = "name" if "name" in adp.columns else ("player_name" if "player_name" in adp.columns else None)
    pos_col = "pos" if "pos" in adp.columns else ("position" if "position" in adp.columns else None)
    if name_col is None or "adp" not in adp.columns:
        payload = adp.to_csv(index=False).encode()
        return hashlib.sha256(payload).hexdigest()
    rows = []
    pos = adp[pos_col].astype(str).str.upper() if pos_col else pd.Series("", index=adp.index)
    season = pd.to_numeric(adp["season"], errors="coerce") if "season" in adp.columns else pd.Series(np.nan, index=adp.index)
    for nk, p, s, a in zip(
        adp[name_col].map(norm_name),
        pos,
        season,
        pd.to_numeric(adp["adp"], errors="coerce"),
    ):
        if not nk:
            continue
        rows.append((nk, str(p), "" if pd.isna(s) else str(int(s)), "" if pd.isna(a) else f"{float(a):.4f}"))
    rows.sort()
    blob = "\n".join("|".join(r) for r in rows).encode()
    return hashlib.sha256(blob).hexdigest()


def _stamp(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _parse_stem_ts(stem: str) -> datetime | None:
    parts = stem.split("_")
    if len(parts) < 3:
        return None
    raw = "_".join(parts[2:])
    for fmt in ("%Y%m%dT%H%M%SZ", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(raw, fmt)
            return dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _row_fetched_at(adp: pd.DataFrame) -> datetime | None:
    if adp is None or adp.empty or "fetched_at" not in adp.columns:
        return None
    ts = pd.to_datetime(adp["fetched_at"], utc=True, errors="coerce").dropna()
    if ts.empty:
        return None
    return ts.max().to_pydatetime()


def _append_manifest(row: dict) -> None:
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")


def load_manifest() -> list[dict]:
    if not MANIFEST_PATH.exists():
        return []
    out = []
    for line in MANIFEST_PATH.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def snapshot_adp(
    adp: pd.DataFrame,
    *,
    n_teams: int = LEAGUE_TEAMS,
    as_of: datetime | None = None,
    source: str = ADP_SOURCE,
    scoring: str = "ppr",
) -> Path | None:
    """Write an immutable snapshot. Same content hash is skipped, never overwritten."""
    if adp is None or adp.empty:
        return None
    ensure_dirs()
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    digest = content_hash(adp)
    n = int(n_teams)
    for row in reversed(load_manifest()):
        if int(row.get("n_teams") or 0) == n and row.get("content_hash") == digest:
            existing = Path(str(row.get("path") or ""))
            if existing.exists():
                return existing
    fetched = _row_fetched_at(adp) or as_of or utc_now()
    written = as_of or utc_now()
    if written.tzinfo is None:
        written = written.replace(tzinfo=timezone.utc)
    if fetched.tzinfo is None:
        fetched = fetched.replace(tzinfo=timezone.utc)
    fname = f"adp_{n}_{_stamp(written)}.parquet"
    path = SNAP_DIR / fname
    if path.exists():
        fname = f"adp_{n}_{_stamp(written)}_{digest[:8]}.parquet"
        path = SNAP_DIR / fname
    out = adp.copy()
    out["snapshot_date"] = written.strftime("%Y-%m-%d")
    out["n_teams"] = n
    out.to_parquet(path, index=False)
    meta = {
        "source": source,
        "n_teams": n,
        "scoring": scoring,
        "adp_format": f"{n}team_{scoring}",
        "fetched_at": _iso(fetched),
        "source_timestamp": _iso(fetched),
        "written_at": _iso(written),
        "row_count": int(len(out)),
        "content_hash": digest,
        "path": str(path),
        "filename": path.name,
    }
    sidecar = path.with_suffix(".json")
    sidecar.write_text(json.dumps(meta, indent=2, default=str))
    _append_manifest(meta)
    return path


def load_snapshots(n_teams: int = LEAGUE_TEAMS) -> list[tuple[pd.Timestamp, pd.DataFrame]]:
    if not SNAP_DIR.exists():
        return []
    rows: list[tuple[pd.Timestamp, pd.DataFrame]] = []
    for path in sorted(SNAP_DIR.glob(f"adp_{int(n_teams)}_*.parquet")):
        ts = _parse_stem_ts(path.stem)
        sidecar = path.with_suffix(".json")
        if sidecar.exists():
            try:
                meta = json.loads(sidecar.read_text())
                parsed = _parse_ts(meta.get("written_at"))
                if parsed is not None:
                    ts = parsed
            except (OSError, json.JSONDecodeError):
                pass
        if ts is None:
            continue
        try:
            df = pd.read_parquet(path)
        except OSError:
            continue
        rows.append((pd.Timestamp(ts), df))
    rows.sort(key=lambda x: x[0])
    return rows


def latest_snapshot_meta(n_teams: int = LEAGUE_TEAMS) -> dict | None:
    rows = [r for r in load_manifest() if int(r.get("n_teams") or 0) == int(n_teams)]
    if rows:
        return rows[-1]
    snaps = load_snapshots(n_teams)
    if not snaps:
        return None
    ts, df = snaps[-1]
    return {
        "fetched_at": _iso(ts.to_pydatetime()),
        "written_at": _iso(ts.to_pydatetime()),
        "n_teams": int(n_teams),
        "row_count": int(len(df)),
        "content_hash": content_hash(df),
        "source": ADP_SOURCE,
        "adp_format": f"{int(n_teams)}team_ppr",
    }


def freshness_state(n_teams: int = LEAGUE_TEAMS, *, now: datetime | None = None) -> dict:
    now = now or utc_now()
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    meta = latest_snapshot_meta(n_teams)
    if not meta:
        return {
            "ok": False,
            "warn": True,
            "block": True,
            "age_hours": None,
            "fetched_at": "",
            "content_hash": "",
            "source": "",
            "adp_format": f"{int(n_teams)}team_ppr",
            "reason": "no ADP snapshot",
        }
    fetched = _parse_ts(meta.get("fetched_at") or meta.get("written_at"))
    if fetched is None:
        age = None
    else:
        age = (now - fetched).total_seconds() / 3600.0
    warn = age is None or age > float(ADP_FRESH_HOURS_WARNING)
    block = age is None or age > float(ADP_FRESH_HOURS_BLOCK)
    return {
        "ok": not block,
        "warn": warn,
        "block": block,
        "age_hours": age,
        "fetched_at": meta.get("fetched_at") or "",
        "content_hash": meta.get("content_hash") or "",
        "source": meta.get("source") or ADP_SOURCE,
        "adp_format": meta.get("adp_format") or f"{int(n_teams)}team_ppr",
        "reason": (
            "ADP older than block threshold"
            if block
            else ("ADP older than warning threshold" if warn else "ADP fresh")
        ),
        "meta": meta,
    }


class StaleAdpError(SystemExit):
    """Raised when ADP exceeds the block threshold."""


def assert_adp_fresh(n_teams: int = LEAGUE_TEAMS, *, allow_stale: bool = False) -> dict:
    state = freshness_state(n_teams)
    if state["block"] and not allow_stale:
        raise StaleAdpError(
            f"NOT_DRAFT_READY: {state['reason']} (age_hours={state['age_hours']}). "
            "Run: uv run ppr-engine refresh-adp --league 8"
        )
    return state


def _adp_map(df: pd.DataFrame) -> dict[tuple[str, str], float]:
    if df is None or df.empty:
        return {}
    name_col = "name" if "name" in df.columns else ("player_name" if "player_name" in df.columns else None)
    pos_col = "pos" if "pos" in df.columns else ("position" if "position" in df.columns else None)
    if name_col is None or "adp" not in df.columns:
        return {}
    out = {}
    pos = df[pos_col].astype(str).str.upper() if pos_col else pd.Series("", index=df.index)
    season = pd.to_numeric(df["season"], errors="coerce") if "season" in df.columns else None
    for i, (nk, p, adp) in enumerate(
        zip(df[name_col].map(norm_name), pos, pd.to_numeric(df["adp"], errors="coerce"))
    ):
        if season is not None and pd.notna(season.iloc[i]) and int(season.iloc[i]) != int(APPLY_SEASON):
            continue
        if nk and np.isfinite(adp):
            out[(nk, str(p))] = float(adp)
    return out


def _closest_on_or_before(snaps: list[tuple[pd.Timestamp, pd.DataFrame]], target: pd.Timestamp) -> pd.DataFrame | None:
    prior = [(d, df) for d, df in snaps if d <= target]
    if not prior:
        return None
    return max(prior, key=lambda x: x[0])[1]


def attach_adp_movement(
    board: pd.DataFrame,
    *,
    n_teams: int = LEAGUE_TEAMS,
    as_of: datetime | None = None,
    current_adp: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Current ADP + 3d/7d/14d change. Missing windows stay NA. Does not invent a snapshot."""
    out = board.copy()
    as_of_ts = pd.Timestamp(as_of or utc_now())
    if as_of_ts.tzinfo is None:
        as_of_ts = as_of_ts.tz_localize("UTC")
    snaps = load_snapshots(n_teams)
    state = freshness_state(n_teams, now=as_of_ts.to_pydatetime())
    expected_fmt = f"{int(n_teams)}team_ppr"
    fmt = state.get("adp_format") or expected_fmt
    mismatch = fmt not in (expected_fmt, ADP_FORMAT, f"{int(n_teams)}team_{'ppr'}")

    names = out["name"].map(norm_name) if "name" in out.columns else pd.Series("", index=out.index)
    pos = out["pos"].astype(str).str.upper() if "pos" in out.columns else pd.Series("", index=out.index)
    cur = pd.to_numeric(out.get("adp"), errors="coerce")

    def _ago(days: int) -> list[float]:
        hist = _closest_on_or_before(snaps, as_of_ts - pd.Timedelta(days=days))
        mp = _adp_map(hist) if hist is not None else {}
        return [mp.get((nk, p), np.nan) for nk, p in zip(names, pos)]

    a3 = _ago(3)
    a7 = _ago(7)
    a14 = _ago(14)
    out["adp_current"] = cur
    out["adp_3d_ago"] = pd.Series(a3, index=out.index, dtype=float)
    out["adp_7d_ago"] = pd.Series(a7, index=out.index, dtype=float)
    out["adp_14d_ago"] = pd.Series(a14, index=out.index, dtype=float)
    out["adp_3d_change"] = out["adp_current"] - out["adp_3d_ago"]
    out["adp_7d_change"] = out["adp_current"] - out["adp_7d_ago"]
    out["adp_14d_change"] = out["adp_current"] - out["adp_14d_ago"]
    out["adp_change"] = out["adp_7d_change"]
    out["adp_volatility"] = (out["adp_current"] - out["adp_14d_ago"]).abs()
    out["adp_snapshot_at"] = state.get("fetched_at") or ""
    out["adp_age_hours"] = state.get("age_hours")
    out["adp_source"] = state.get("source") or ADP_SOURCE
    out["adp_format"] = fmt
    out["adp_stale"] = bool(state.get("warn"))
    out["adp_source_mismatch"] = bool(mismatch)
    if current_adp is not None:
        pass
    return out


def attach_live_risk_delta(board: pd.DataFrame, *, adp_fade_scale: float = 20.0) -> pd.DataFrame:
    """LiveRiskDelta = availability haircut − market ADP fade. Positive = overlay sees more risk than ADP."""
    out = board.copy()
    hist = pd.to_numeric(out.get("health_factor"), errors="coerce").fillna(1.0)
    live_a = pd.to_numeric(out.get("live_availability_mult"), errors="coerce").fillna(hist)
    avail_adj = (1.0 - live_a).clip(0.0, 1.0)
    chg = pd.to_numeric(out.get("adp_7d_change", out.get("adp_change")), errors="coerce")
    market_adj = (chg / float(adp_fade_scale)).clip(lower=0.0, upper=1.0)
    out["live_risk_delta"] = avail_adj - market_adj
    residual = (avail_adj - market_adj.fillna(0.0)).clip(lower=0.0)
    residual = residual.where(chg.notna(), avail_adj)
    out["live_availability_residual"] = (1.0 - residual).clip(0.0, 1.0)
    prod = out.get("live_overlay_production")
    if prod is not None and bool(pd.Series(prod).astype(bool).all() if not np.isscalar(prod) else prod):
        out["score_health_factor"] = np.minimum(
            pd.to_numeric(out.get("score_health_factor"), errors="coerce").fillna(hist),
            out["live_availability_residual"],
        )
    return out


def refresh_adp(*, n_teams: int = LEAGUE_TEAMS) -> dict:
    """Force-fetch FFC ADP, persist the table cache, write an immutable snapshot."""
    from ppr_engine.config import SEASONS
    from ppr_engine.ingest import fetch_ffc_adp, save_table

    n = int(n_teams)
    years = list(SEASONS) + [APPLY_SEASON] if n == LEAGUE_TEAMS else [APPLY_SEASON]
    df = fetch_ffc_adp(n, years, refresh=True)
    if df is None or df.empty:
        raise SystemExit("refresh-adp: FFC returned no rows")
    if n == LEAGUE_TEAMS:
        save_table("adp_8team_ppr", df)
    else:
        save_table(f"adp_{n}team_ppr", df)
    path = snapshot_adp(df, n_teams=n, source="ffc", scoring="ppr")
    state = freshness_state(n)
    print(f"  snapshot {path} hash={state.get('content_hash', '')[:12]} age_hours={state.get('age_hours')}")
    return {"path": str(path) if path else "", "freshness": state, "rows": int(len(df))}
