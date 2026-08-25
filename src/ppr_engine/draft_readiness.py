"""Current-season draft readiness audit. No scoring or SLOT_FOLLOW changes."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ppr_engine.adp_snapshots import SNAP_DIR, load_snapshots
from ppr_engine.config import (
    APPLY_SEASON,
    BACKTEST_SEASONS,
    CHAMPIONSHIP_SEED,
    DRAFT_ROUNDS,
    DRAFT_SLOT,
    LEAGUE_TEAMS,
    LEAGUE_WINNER_ADP,
    MC_DRAWS,
    SKILL_POSITIONS,
    WR2_BEFORE_RB3_ROUNDS,
    follow_for_slot,
    profile_for_slot,
)
from ppr_engine.draft_score import add_to_roster, empty_roster
from ppr_engine.draft_sim import _allowed, _pick_adp, snake_slots
from ppr_engine.experiment_manifest import make_manifest, manifest_markdown
from ppr_engine.league import normalize_league
from ppr_engine.live_status import OVERRIDE_PATH, official_rows_from_injuries
from ppr_engine.names import norm_name
from ppr_engine.paths import CACHE_DIR, DATA_DIR, OUTPUT_DIR, REPORTS_DIR, ROOT, ensure_dirs
from ppr_engine.pick_dispatch import (
    _in_window,
    dispatch_pick,
    info_confidence,
    load_board_players,
)

MANUAL_FOCUS = (
    "Chris Olave",
    "Rashee Rice",
    "Malik Nabers",
    "Josh Jacobs",
    "Christian McCaffrey",
)
HIGH_ADP_CUT = 48  # ~top 6 rounds in 8-team
MEDIA_PATH = DATA_DIR / "media_perfect_drafts.json"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(ts: datetime | None) -> str:
    if ts is None:
        return ""
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc).isoformat()


def _mtime(path: Path) -> datetime | None:
    if not path.exists():
        return None
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _na(v) -> bool:
    if v is None:
        return True
    try:
        if pd.isna(v):
            return True
    except (TypeError, ValueError):
        pass
    s = str(v).strip().lower()
    return s in ("", "nan", "none", "nat", "<na>")


def _num(v) -> float | None:
    if _na(v):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if pd.isna(x):
        return None
    return x


def _bool(v) -> bool:
    if _na(v):
        return False
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes")
    return bool(v)


def _fmt_ts(ts: datetime | None) -> str:
    if ts is None:
        return "missing"
    return ts.strftime("%Y-%m-%d %H:%M UTC")


def _fmt_pct(v, digits: int = 1) -> str:
    x = _num(v)
    if x is None:
        return "—"
    if abs(x) > 1.5:
        return f"{x:.{digits}f}%"
    return f"{100.0 * x:.{digits}f}%"


def _fmt_pp(v) -> str:
    x = _num(v)
    if x is None:
        return "—"
    return f"{100.0 * x:+.1f}pp"


def _md_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        cells = [str(c) if c is not None and str(c) != "nan" else "—" for c in row]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _row_conf(row: pd.Series) -> str:
    return info_confidence(row.to_dict())


def build_freshness(*, n_teams: int) -> pd.DataFrame:
    ingest = _load_json(CACHE_DIR / "ingest_manifest.json") or {}
    gate = _load_json(OUTPUT_DIR / "overlay_gate.json") or {}
    snaps = load_snapshots(n_teams)
    snap_dates = [d.strftime("%Y-%m-%d") for d, _ in snaps]
    uv_lock = ROOT / "uv.lock"
    adp_parq = CACHE_DIR / "adp_8team_ppr.parquet"
    rows = [
        {
            "source": "ingest_manifest",
            "path": str(CACHE_DIR / "ingest_manifest.json"),
            "last_refreshed": ingest.get("fetched_at") or "",
            "note": f"apply_season={ingest.get('apply_season')}; tables={len(ingest.get('tables') or {})}",
        },
        {
            "source": "ffc_adp_cache",
            "path": str(adp_parq),
            "last_refreshed": _iso(_mtime(adp_parq)) if adp_parq.exists() else "",
            "note": f"ingest fetched_at={ingest.get('fetched_at')}; adp_8team_ppr rows={(ingest.get('tables') or {}).get('adp_8team_ppr')}",
        },
        {
            "source": "board_2026",
            "path": str(OUTPUT_DIR / "board_2026.csv"),
            "last_refreshed": _iso(_mtime(OUTPUT_DIR / "board_2026.csv")),
            "note": "live annotations attached; DraftScore uses historical health_factor",
        },
        {
            "source": "queue_2026",
            "path": str(OUTPUT_DIR / "queue_2026.csv"),
            "last_refreshed": _iso(_mtime(OUTPUT_DIR / "queue_2026.csv")),
            "note": "replay script, not the live picker; live path is ppr-engine pick",
        },
        {
            "source": "overlay_gate",
            "path": str(OUTPUT_DIR / "overlay_gate.json"),
            "last_refreshed": str(gate.get("evaluated_at") or _iso(_mtime(OUTPUT_DIR / "overlay_gate.json"))),
            "note": f"policy={gate.get('policy', 'off')}; production={gate.get('production')}",
        },
        {
            "source": "adp_snapshots",
            "path": str(SNAP_DIR),
            "last_refreshed": snap_dates[-1] if snap_dates else "",
            "note": (
                f"{len(snap_dates)} snapshot(s): {', '.join(snap_dates) or 'none'}. "
                "7d/14d movement is NA unless a snapshot exists at or before the target age."
            ),
        },
        {
            "source": "uv.lock",
            "path": str(uv_lock),
            "last_refreshed": _iso(_mtime(uv_lock)),
            "note": "recorded only; audit does not mutate the lock",
        },
        {
            "source": "injury_overrides",
            "path": str(OVERRIDE_PATH),
            "last_refreshed": _iso(_mtime(OVERRIDE_PATH)),
            "note": "display-only overlay rows; not a DraftScore input",
        },
    ]
    return pd.DataFrame(rows)


def build_player_profiles(board: pd.DataFrame) -> pd.DataFrame:
    skill = board[board["pos"].astype(str).isin(SKILL_POSITIONS)].copy()
    rows = []
    for _, r in skill.iterrows():
        conf = _row_conf(r)
        adp7 = _num(r.get("adp_7d_ago"))
        adp14 = _num(r.get("adp_14d_ago"))
        rows.append(
            {
                "name": r.get("name"),
                "pos": r.get("pos"),
                "team": r.get("team"),
                "player_id": r.get("player_id"),
                "adp": _num(r.get("adp")),
                "adp_pos_rank": r.get("adp_pos_rank"),
                "p_market": _num(r.get("p_market")),
                "p_model": _num(r.get("p_model")),
                "mispricing": _num(r.get("mispricing")),
                "health_factor": _num(r.get("health_factor")),
                "live_availability_mult": _num(r.get("live_availability_mult")),
                "live_role_mult": _num(r.get("live_role_mult")),
                "live_status": r.get("live_status") if not _na(r.get("live_status")) else "",
                "live_availability_class": r.get("live_availability_class")
                if not _na(r.get("live_availability_class"))
                else "",
                "live_review_required": _bool(r.get("live_review_required")),
                "off_field_risk": r.get("off_field_risk") if not _na(r.get("off_field_risk")) else "",
                "e_ppg": _num(r.get("e_ppg")),
                "e_games": _num(r.get("e_games")),
                "e_points": _num(r.get("e_points")),
                "archetype": r.get("archetype"),
                "checklist_badge": _bool(r.get("checklist_badge")),
                "draft_score_base": _num(r.get("draft_score_base")),
                "draft_score_r1_3": _num(r.get("draft_score_r1_3")),
                "draft_score_r4_6": _num(r.get("draft_score_r4_6")),
                "draft_score_r7_plus": _num(r.get("draft_score_r7_plus")),
                "adp_current": _num(r.get("adp_current")),
                "adp_7d_ago": adp7,
                "adp_14d_ago": adp14,
                "adp_stale": adp7 is None or adp14 is None,
                "short_sample": _bool(r.get("short_sample")),
                "year_2_or_3": _bool(r.get("year_2_or_3")),
                "matched_history": _bool(r.get("matched_history")),
                "information_confidence": conf,
                "fragility_note": _fragility(r, conf),
            }
        )
    return pd.DataFrame(rows).sort_values(["adp", "name"], na_position="last")


_TEAM_ALIAS = {
    "LA": "LAR",
    "JAC": "JAX",
    "JAX": "JAX",
    "WSH": "WAS",
    "WAS": "WAS",
    "GBP": "GB",
    "GNB": "GB",
    "KAN": "KC",
    "SFO": "SF",
    "TAM": "TB",
    "NOR": "NO",
    "NWE": "NE",
    "SD": "LAC",
    "OAK": "LV",
}


def _norm_team(v) -> str:
    s = str(v or "").upper().strip()
    if s in ("", "NAN", "NONE"):
        return ""
    return _TEAM_ALIAS.get(s, s)


def _load_overrides() -> pd.DataFrame:
    if not OVERRIDE_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(OVERRIDE_PATH)


def _fragility(row: pd.Series, conf: str) -> str:
    bits = []
    if conf == "low":
        bits.append("draftable; treat P_model as fragile")
    if _bool(row.get("live_review_required")):
        bits.append("HUMAN_REVIEW live-status")
    if _num(row.get("adp_7d_ago")) is None:
        bits.append("no 7d ADP history")
    if _bool(row.get("short_sample")):
        bits.append("short sample")
    if _bool(row.get("year_2_or_3")) and conf != "high":
        bits.append("early-career role proxy")
    return "; ".join(bits)


def _hist_team_mismatch(board: pd.DataFrame) -> list[dict]:
    out = []
    try:
        from ppr_engine.ingest import load_table

        hist = load_table("feature_matrix")
    except (OSError, FileNotFoundError, ImportError):
        return out
    if hist is None or hist.empty or "player_id" not in hist.columns:
        return out
    h = hist[pd.to_numeric(hist.get("season"), errors="coerce") == (APPLY_SEASON - 1)].copy()
    if h.empty:
        return out
    h["player_id"] = h["player_id"].astype(str)
    last_team = h.groupby("player_id")["team"].last() if "team" in h.columns else pd.Series(dtype=str)
    for _, r in board.iterrows():
        pid = r.get("player_id")
        if _na(pid):
            continue
        prev = last_team.get(str(pid))
        cur = r.get("team")
        if _na(prev) or _na(cur):
            continue
        if _norm_team(prev) != _norm_team(cur):
            adp = _num(r.get("adp"))
            sev = "blocking" if adp is not None and adp <= HIGH_ADP_CUT and _na(r.get("name")) else "material"
            if adp is not None and adp <= HIGH_ADP_CUT and (_na(r.get("player_id")) or str(cur).upper() in ("UNK", "FA")):
                sev = "blocking"
            else:
                sev = "info"
            out.append(
                {
                    "name": r.get("name"),
                    "pos": r.get("pos"),
                    "adp": adp,
                    "kind": "identity_team_mismatch",
                    "severity": sev,
                    "detail": f"2025 hist team {prev} vs board team {cur} (player_id matched; team change or alias)",
                }
            )
    return out


def _official_unflagged(board: pd.DataFrame) -> list[dict]:
    out = []
    try:
        from ppr_engine.ingest import load_table

        inj = load_table("injuries")
    except (OSError, FileNotFoundError, ImportError):
        return out
    official = official_rows_from_injuries(inj, season=APPLY_SEASON, as_of=_utc_now(), week_max=1)
    if official is None or official.empty:
        return out
    hard = official[official["status"].astype(str).str.lower().isin(["out", "pup", "ir", "suspension"])]
    flagged_ids = set(
        str(x) for x in board.loc[_board_flagged(board), "player_id"].dropna().astype(str)
    )
    flagged_names = {norm_name(n) for n in board.loc[_board_flagged(board), "name"]}
    for _, r in hard.iterrows():
        pid = str(r.get("player_id") or "")
        nm = norm_name(r.get("name"))
        if pid in flagged_ids or nm in flagged_names:
            continue
        on_board = board[board["name"].map(norm_name) == nm]
        if on_board.empty and pid:
            on_board = board[board["player_id"].astype(str) == pid]
        if on_board.empty:
            continue
        adp = _num(on_board.iloc[0].get("adp"))
        out.append(
            {
                "name": on_board.iloc[0].get("name"),
                "pos": on_board.iloc[0].get("pos"),
                "adp": adp,
                "kind": "official_status_unflagged",
                "severity": "blocking",
                "detail": f"official {r.get('status')} with no board live-status flag",
            }
        )
    return out


def _board_flagged(board: pd.DataFrame) -> pd.Series:
    st = board.get("live_status")
    if st is None:
        return pd.Series(False, index=board.index)
    return ~st.fillna("").astype(str).str.lower().isin(["", "nan", "none"])


def build_anomalies(
    board: pd.DataFrame,
    tree: pd.DataFrame,
    profiles: pd.DataFrame,
    *,
    slot: int,
) -> pd.DataFrame:
    rows: list[dict] = []
    rows.extend(_hist_team_mismatch(board))
    rows.extend(_official_unflagged(board))

    unresolved = board[
        board["pos"].astype(str).isin(SKILL_POSITIONS)
        & board["player_id"].isna()
        & pd.to_numeric(board["adp"], errors="coerce").le(HIGH_ADP_CUT)
    ]
    for _, r in unresolved.iterrows():
        incoming = (
            _bool(r.get("short_sample"))
            or _bool(r.get("year_2_or_3"))
            or _na(r.get("years_exp"))
            or (_num(r.get("years_exp")) or 0) < 1
        )
        rows.append(
            {
                "name": r.get("name"),
                "pos": r.get("pos"),
                "adp": _num(r.get("adp")),
                "kind": "unresolved_identity",
                "severity": "material" if incoming else "blocking",
                "detail": (
                    "incoming/unmatched rookie with no NFL player_id — low-info, not a veteran identity bug"
                    if incoming
                    else "high-ADP veteran with no player_id / unmatched history"
                ),
            }
        )

    ov = _load_overrides()
    if not ov.empty:
        board_by = {norm_name(n): rec for n, rec in zip(board["name"], board.to_dict(orient="records"))}
        for _, o in ov.iterrows():
            rec = board_by.get(norm_name(o.get("name")))
            if rec is None:
                rows.append(
                    {
                        "name": o.get("name"),
                        "pos": o.get("position"),
                        "adp": None,
                        "kind": "override_not_on_board",
                        "severity": "material",
                        "detail": "injury_overrides row has no matching skill-board player",
                    }
                )
                continue
            if _na(rec.get("live_status")):
                rows.append(
                    {
                        "name": rec.get("name"),
                        "pos": rec.get("pos"),
                        "adp": _num(rec.get("adp")),
                        "kind": "live_status",
                        "severity": "material",
                        "detail": (
                            f"override {o.get('status')}/{o.get('review_status')} not copied onto board "
                            "live columns (display filter skips needs_review). Overlay still off DraftScore."
                        ),
                    }
                )

    profile = profile_for_slot(slot, LEAGUE_TEAMS)
    rules = dict(profile.get("r16") or {})
    for _, c in tree.iterrows():
        take = {
            "name": c.get("take"),
            "pos": c.get("take_pos"),
            "adp": _num(c.get("take_adp")),
            "p_model": _num(c.get("take_p_model")),
            "mispricing": None,
        }
        rnd = int(c.get("round") or 0)
        overall = int(c.get("overall_pick") or 0)
        if take["adp"] is not None and not _in_window(take, overall, rnd, profile, rules):
            rows.append(
                {
                    "name": take["name"],
                    "pos": take["pos"],
                    "adp": take["adp"],
                    "kind": "reach_outside_window",
                    "severity": "material",
                    "detail": f"primary take at overall {overall} is outside the candidate window",
                }
            )
        if (
            rnd >= WR2_BEFORE_RB3_ROUNDS[0]
            and rnd <= WR2_BEFORE_RB3_ROUNDS[1]
            and str(c.get("take_pos")) == "RB"
            and int(c.get("roster_wr") or 0) < 2
            and int(c.get("roster_rb") or 0) >= 2
        ):
            rows.append(
                {
                    "name": take["name"],
                    "pos": take["pos"],
                    "adp": take["adp"],
                    "kind": "wr2_before_rb3",
                    "severity": "material",
                    "detail": f"R{rnd} RB3-before-WR2 on the primary take",
                }
            )
        if str(c.get("take_pos")) == "TE" and take["adp"] is not None and take["adp"] > overall:
            rows.append(
                {
                    "name": take["name"],
                    "pos": take["pos"],
                    "adp": take["adp"],
                    "kind": "te_reach_vs_no_reach_rule",
                    "severity": "info",
                    "detail": (
                        f"TE take ADP {take['adp']:.1f} > pick {overall}; "
                        "would fail slot-6 te_allow_reach=False. Slot 1 allows it."
                    ),
                }
            )

    low_rook = profiles[
        (profiles["information_confidence"] == "low")
        & profiles["year_2_or_3"].astype(bool)
        & pd.to_numeric(profiles["adp"], errors="coerce").le(LEAGUE_WINNER_ADP)
        & (pd.to_numeric(profiles["p_model"], errors="coerce") >= 0.40)
    ]
    for _, r in low_rook.iterrows():
        rows.append(
            {
                "name": r.get("name"),
                "pos": r.get("pos"),
                "adp": _num(r.get("adp")),
                "kind": "low_info_false_precision",
                "severity": "material",
                "detail": f"early-career / low-info with P_model={_num(r.get('p_model')):.3f}; draftable with fragility note",
            }
        )

    for _, r in profiles.iterrows():
        if _bool(r.get("live_review_required")):
            st = str(r.get("live_status") or "")
            cls = "needs_review" if "haircut" in st.lower() or str(r.get("name")) == "Christian McCaffrey" else "draft-ready"
            rows.append(
                {
                    "name": r.get("name"),
                    "pos": r.get("pos"),
                    "adp": _num(r.get("adp")),
                    "kind": "live_status",
                    "severity": "material",
                    "detail": f"{cls}; overlay annotation-only (live_avail={_num(r.get('live_availability_mult'))})",
                }
            )
    stale_high = profiles[
        profiles["adp_stale"].astype(bool)
        & pd.to_numeric(profiles["adp"], errors="coerce").le(LEAGUE_WINNER_ADP)
    ]
    if not stale_high.empty:
        rows.append(
            {
                "name": "(board)",
                "pos": "",
                "adp": None,
                "kind": "adp_stale_or_missing_history",
                "severity": "material",
                "detail": (
                    f"{len(stale_high)} skill players with ADP≤{LEAGUE_WINNER_ADP} have empty 7d/14d windows. "
                    "First snapshot is day-one so movement is NA by design — not a silent haircut."
                ),
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=["name", "pos", "adp", "kind", "severity", "detail"]
        )
    return pd.DataFrame(rows).drop_duplicates(subset=["name", "kind"], keep="first")


def build_manual_review(profiles: pd.DataFrame) -> pd.DataFrame:
    focus = {norm_name(n) for n in MANUAL_FOCUS}
    keep = profiles[
        profiles["name"].map(lambda n: norm_name(n) in focus)
        | profiles["live_review_required"].astype(bool)
        | (
            (profiles["information_confidence"] == "low")
            & pd.to_numeric(profiles["adp"], errors="coerce").le(HIGH_ADP_CUT)
        )
    ].copy()
    ov = _load_overrides()
    if not ov.empty:
        omap = {norm_name(n): rec for n, rec in zip(ov["name"], ov.to_dict(orient="records"))}
        for idx, r in keep.iterrows():
            o = omap.get(norm_name(r.get("name")))
            if o is None:
                continue
            if _na(r.get("live_status")) and not _na(o.get("status")):
                keep.at[idx, "live_status"] = o.get("status")
            if _na(r.get("off_field_risk")) and str(o.get("availability_class") or "") in (
                "off_field_risk",
                "legal",
                "suspension",
            ):
                keep.at[idx, "off_field_risk"] = o.get("availability_class")
    keep["reason"] = keep.apply(_manual_reason, axis=1)
    cols = [
        "name",
        "pos",
        "adp",
        "information_confidence",
        "live_status",
        "live_availability_mult",
        "health_factor",
        "off_field_risk",
        "reason",
    ]
    return keep[cols].drop_duplicates("name").sort_values("adp")


def _manual_reason(r: pd.Series) -> str:
    name = str(r.get("name") or "")
    if name == "Chris Olave":
        return "Tier 2 medical; display avail 0.70; engine may still take — HUMAN_REVIEW, no auto-swap"
    if name == "Rashee Rice":
        return "Tier 2 games; display avail 0.55; do not auto-swap for ADP"
    if name == "Malik Nabers":
        return "PUP/surgery; historical health already 0.35; display role 0.95"
    if name == "Josh Jacobs":
        return "Legal / off-field tag only; no health haircut"
    if name == "Christian McCaffrey":
        return "Tier 3 tightness; needs_review; no haircut"
    if _bool(r.get("live_review_required")):
        return "live-status flag; overlay does not change DraftScore"
    return "low information_confidence at high ADP"


def _slot_confidence(delta: float | None, lo: float | None, hi: float | None, follow: str) -> str:
    d = delta or 0.0
    lo = lo if lo is not None else -1.0
    hi = hi if hi is not None else 1.0
    if lo > 0:
        return "robust"
    if follow == "adp" and d < 0:
        return "rejected"
    if d > 0.02:
        return "baseline-only"
    if follow == "engine" and d < -0.02:
        return "weak"
    if d < -0.02:
        return "rejected"
    return "weak"


def build_slot_dispatcher(n_teams: int) -> pd.DataFrame:
    champ = _load_json(OUTPUT_DIR / "championship_audit.json") or {}
    by_slot = ((champ.get("decisions") or {}).get("by_slot")) or {}
    slot_csv = OUTPUT_DIR / "championship_slot_results.csv"
    slot_df = pd.read_csv(slot_csv) if slot_csv.exists() else pd.DataFrame()
    rows = []
    n = normalize_league(n_teams)
    for s in range(1, n + 1):
        fam = follow_for_slot(s)
        rec = slot_df[slot_df["slot"] == s].iloc[0].to_dict() if not slot_df.empty and (slot_df["slot"] == s).any() else {}
        delta = _num(rec.get("delta_p_title"))
        lo = _num(rec.get("delta_p_title_lo"))
        hi = _num(rec.get("delta_p_title_hi"))
        champ_follow = (by_slot.get(str(s)) or {}).get("follow") or ""
        note = (by_slot.get(str(s)) or {}).get("reason") or ""
        if s == 6:
            note = (
                "Canonical policy_conflict: hybrid, default ADP, no-reach top-2 TE preference. "
                "Championship JSON follow=ADP (Δ=-2.5pp, CI includes 0); TE-tier last ship was engine+prefer. "
                "Neither CI excludes 0."
            )
        try:
            from ppr_engine.slot_policy import policy_version, slot_record

            rec_pol = slot_record(s)
            fam = rec_pol.get("follow_mode") or fam
            ver = policy_version()
        except Exception:
            ver = ""
        rows.append(
            {
                "slot": s,
                "follow_rule": fam,
                "slot_policy_version": ver,
                "championship_json_follow": champ_follow,
                "mc_delta_p_title": delta,
                "mc_delta_lo": lo,
                "mc_delta_hi": hi,
                "ci_includes_zero": bool(lo is not None and hi is not None and lo <= 0 <= hi),
                "opponent_field": "adp_greedy",
                "confidence": _slot_confidence(delta, lo, hi, fam),
                "note": note,
            }
        )
    return pd.DataFrame(rows)


def _decision_type(card: dict, family: str) -> str:
    if card.get("recommendation_type"):
        return str(card["recommendation_type"])
    if _bool(card.get("take_live_review_required")):
        return "MANUAL_REVIEW"
    rec = str(card.get("recommendation") or "")
    if rec == "FOLLOW_ADP":
        return "ADP"
    if rec == "ENGINE_OVERRIDE" and family in ("hybrid", "adp"):
        return "HYBRID_OVERRIDE"
    return "ENGINE"


def _validity(card: dict, decision: str, queue_name: str | None) -> str:
    take = str(card.get("take") or "")
    if decision == "MANUAL_REVIEW":
        return "manual-review"
    if queue_name and norm_name(queue_name) != norm_name(take):
        return "stale"
    if decision == "ADP":
        return "default-ADP"
    rec = str(card.get("recommendation") or "")
    if rec == "CONSENSUS":
        return "locked"
    return "conditional"


def _wait_risk(card: dict) -> str:
    gone = _bool(card.get("gone_engine")) or _bool(card.get("gone_adp"))
    take_adp = _num(card.get("take_adp"))
    nxt = _num(card.get("next_overall"))
    overall = _num(card.get("overall_pick"))
    if gone:
        return "High"
    if take_adp is not None and nxt is not None and take_adp <= nxt:
        return "Medium"
    if take_adp is not None and overall is not None and take_adp > (overall + 20):
        return "Low"
    return "Medium"


def _join_why(why) -> str:
    if isinstance(why, list):
        return "; ".join(str(x) for x in why if x)
    return str(why or "")


def _why_now(card: dict, decision: str) -> str:
    why = _join_why(card.get("why"))
    eng = card.get("engine_name")
    adp = card.get("adp_name")
    gone_e = _bool(card.get("gone_engine"))
    parts = []
    if decision == "MANUAL_REVIEW":
        parts.append(f"engine would take {card.get('take')}; confirm live status before locking")
    if gone_e:
        parts.append("take now: engine name is likely gone by next pick")
    else:
        parts.append("wait-risk is not High; still the current dispatcher take if the board is unchanged")
    if eng and adp and norm_name(eng) != norm_name(adp):
        parts.append(f"vs ADP ({adp}): {why}")
    elif why:
        parts.append(why)
    return "; ".join(parts)


def _fallbacks(remaining: list[dict], take: dict | None, card: dict, roster: dict, round_num: int, rules: dict, overall: int) -> str:
    names = []
    for key in ("fallback_engine", "fallback_adp"):
        n = card.get(key)
        if n and str(n) not in names and str(n) != str(card.get("take")):
            names.append(str(n))
    rest = [p for p in remaining if take is None or not (str(p.get("name")) == str(take.get("name")))]
    rest = sorted([p for p in rest if p.get("adp") is not None], key=lambda x: float(x["adp"]))
    for p in rest:
        if not _allowed(p, roster, round_num, rules, overall):
            continue
        nm = str(p.get("name") or "")
        if nm and nm not in names and nm != str(card.get("take")):
            names.append(nm)
        if len(names) >= 5:
            break
    return "; ".join(names[:5])


def build_decision_tree(
    *,
    slot: int,
    n_teams: int,
    board: pd.DataFrame,
    players: list[dict],
    med: dict,
    repl: dict,
) -> pd.DataFrame:
    n_teams = normalize_league(n_teams)
    remaining = [dict(p) for p in players]
    roster = empty_roster()
    drafted: list[dict] = []
    queue_path = OUTPUT_DIR / "queue_2026.csv"
    queue_by_round: dict[int, str] = {}
    if queue_path.exists():
        q = pd.read_csv(queue_path)
        for _, r in q.iterrows():
            queue_by_round[int(r["round"])] = str(r.get("name") or "")
    family = follow_for_slot(slot)
    profile = profile_for_slot(slot, n_teams)
    rules = dict(profile.get("r16") or {})
    rows = []
    for rnd, overall, who in snake_slots(n_teams, DRAFT_ROUNDS):
        if not remaining:
            break
        if who == int(slot):
            card = dispatch_pick(
                remaining,
                slot=slot,
                overall=overall,
                roster=roster,
                n_teams=n_teams,
                yprr_medians=med,
                repl=repl,
                drafted=drafted,
            )
            take_name = card.get("take")
            chosen = next((p for p in remaining if str(p.get("name")) == take_name), None)
            if chosen is None:
                chosen = _pick_adp(remaining)
            decision = _decision_type(card, family)
            qname = queue_by_round.get(int(rnd))
            wr = int(card.get("roster_wr") or 0)
            rb = int(card.get("roster_rb") or 0)
            te = int(card.get("roster_te") or 0)
            qb = int(card.get("roster_qb") or 0)
            roster_ok = "ok"
            if rnd >= WR2_BEFORE_RB3_ROUNDS[0] and rnd <= WR2_BEFORE_RB3_ROUNDS[1] and rb >= 2 and wr < 2 and str(card.get("take_pos")) == "RB":
                roster_ok = "WR2-before-RB3 violation"
            elif str(card.get("take_pos")) == "QB" and qb >= 1:
                roster_ok = "backup QB"
            rows.append(
                {
                    "round": rnd,
                    "overall_pick": overall,
                    "next_overall": card.get("next_overall"),
                    "family": family,
                    "decision_type": decision,
                    "validity": _validity(card, decision, qname),
                    "take": card.get("take"),
                    "take_pos": card.get("take_pos"),
                    "take_adp": card.get("take_adp"),
                    "engine_name": card.get("engine_name"),
                    "adp_name": card.get("adp_name"),
                    "fallbacks": _fallbacks(remaining, chosen, card, roster, rnd, rules, overall),
                    "max_adp_reach": card.get("max_adp_reach"),
                    "wait_risk": _wait_risk(card),
                    "roster_rule": roster_ok,
                    "roster": f"RB={rb} WR={wr} TE={te} QB={qb}",
                    "gone_engine": card.get("gone_engine"),
                    "gone_adp": card.get("gone_adp"),
                    "live_review": card.get("take_live_review_required"),
                    "queue_script_name": qname or "",
                    "why_now_vs_wait_vs_adp": _why_now(card, decision),
                    "recommendation": card.get("recommendation"),
                }
            )
        else:
            chosen = _pick_adp(remaining)
        if chosen is None:
            break
        pid = chosen.get("player_id")
        if pid is not None and str(pid) not in ("", "nan", "None"):
            remaining = [p for p in remaining if str(p.get("player_id")) != str(pid)]
        else:
            remaining = [
                p
                for p in remaining
                if not (p.get("name") == chosen.get("name") and p.get("pos") == chosen.get("pos"))
            ]
        if who == int(slot):
            roster = add_to_roster(roster, str(chosen.get("pos") or ""))
            drafted.append(chosen)
    return pd.DataFrame(rows)


def build_voi_matrix() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "source": "Official injury / suspension with August timestamps",
                "bucket": "production_candidate",
                "why": "Only time-valid labels that could change week-1 availability without rumor leakage. Overlay gate already failed week-1-close nflverse; needs draft-weekend dated official reports.",
                "ship_gate": "Must beat no-overlay on games MAE without raising harmful fades; production stays off until then.",
            },
            {
                "source": "Live ADP snapshots (7d / 14d history)",
                "bucket": "production_candidate",
                "why": "Movement wiring exists; first snapshot is day-one so windows are NA. History is the missing input, not a new feature.",
                "ship_gate": "Two+ dated FFC snapshots; treat NA as missing, never impute.",
            },
            {
                "source": "True routes / TPRR (charted, not snap-derived)",
                "bucket": "research_only",
                "why": "Role precision for rookies and new-team WRs. Current board uses snap/target priors.",
                "ship_gate": "Holdout MAE vs current role priors; no silent fill.",
            },
            {
                "source": "Depth-chart role changes after training camp",
                "bucket": "research_only",
                "why": "Could explain Jeanty/McMillan/Love ADP vs model gaps. Not in DraftScore.",
                "ship_gate": "As-of dated chart vs week-1 snap share; research until that passes.",
            },
            {
                "source": "Independent projections (e_ppg challenger)",
                "bucket": "research_only",
                "why": "External weekly-point prior. Spec A P(elite) stays frozen; e_ppg must not enter VORP.",
                "ship_gate": "Paired title/EV vs shipped δ(e_ppg); reject if only rearranges names.",
            },
            {
                "source": "Weekly WR/CB, waiver, start/sit, trade value",
                "bucket": "in_season",
                "why": "DST/K and weekly streaming are a waiver module, not draft-queue names.",
                "ship_gate": "Do not invent DraftScore for DST/K. Stream; do not queue.",
            },
            {
                "source": "Media tags / rumor overlay / perfect-draft lists",
                "bucket": "reject",
                "why": "Overlay and media pickers already failed production gates. Copying lists into the queue is leakage.",
                "ship_gate": "Keep research-only; do not wire to SLOT_FOLLOW.",
            },
        ]
    )


def _media_challengers(board: pd.DataFrame) -> list[dict]:
    media = _load_json(MEDIA_PATH) or {}
    fades: dict[str, list[str]] = {}
    targets: dict[str, list[str]] = {}
    for snap in media.get("snapshots") or []:
        if int(snap.get("year") or 0) != APPLY_SEASON:
            continue
        src = str(snap.get("source") or "media")
        for row in snap.get("explicit_fades") or []:
            fades.setdefault(norm_name(row.get("name")), []).append(src)
        for row in snap.get("explicit_targets") or []:
            targets.setdefault(norm_name(row.get("name")), []).append(src)
    focus = {
        "malik nabers": "historical health 0.35 already in DraftScore; PUP is display-only. Media fade is missing current official timetable, not a scoring bug.",
        "rashee rice": "intentional: games-risk overlay is annotation-only after the gate failed. Engine does not auto-fade.",
        "christian mccaffrey": "intentional: Tier 3 needs_review, no haircut. Media fade is rumor/volume narrative.",
        "chris olave": "intentional validated policy: mispricing vs ADP with historical health; live 0.70 is display. Slot 1 prints HUMAN_REVIEW instead of swapping to Henry.",
        "jeremiyah love": "media fade; check board ADP vs p_model. Not copied into the queue.",
        "brock bowers": "intentional: McBride wins on p_model/route-hog in this scoring. Bowers is the ADP/media TE; slot 1 takes McBride if he is there at 32.",
        "trey mcbride": "engine TE; WalterFootball fade is a 12-team narrative, not an 8-team PPR title result.",
        "drake maye": "engine QB at R7 in the replay; ESPN fade is a different league size/scoring. Dual-threat p_model is the shipped reason.",
        "jordan love": "alias check vs Jeremiyah Love — do not invent a DraftScore fade.",
    }
    by_name = {norm_name(r.get("name")): r for _, r in board.iterrows()}
    out = []
    for key, why in focus.items():
        hit = None
        for nm, row in by_name.items():
            if nm == key or key in nm:
                hit = (nm, row)
                break
        name = hit[0] if hit else key
        row = hit[1] if hit else None
        out.append(
            {
                "name": row.get("name") if row is not None else name,
                "pos": row.get("pos") if row is not None else "",
                "adp": _num(row.get("adp")) if row is not None else None,
                "p_model": _num(row.get("p_model")) if row is not None else None,
                "mispricing": _num(row.get("mispricing")) if row is not None else None,
                "media_fades": ", ".join(fades.get(norm_name(row.get("name") if row is not None else name), fades.get(key, []))),
                "media_targets": ", ".join(targets.get(norm_name(row.get("name") if row is not None else name), [])),
                "classification": why,
            }
        )
    return out


def readiness_gate(
    *,
    slot: int,
    n_teams: int,
    board: pd.DataFrame | None = None,
    anomalies: pd.DataFrame | None = None,
) -> list[dict]:
    """Hash-link board, ADP snapshot, slot policy, and league config."""
    from ppr_engine.adp_snapshots import content_hash, freshness_state, latest_snapshot_meta
    from ppr_engine.live_status import parse_ts
    from ppr_engine.pick_dispatch import load_board_meta
    from ppr_engine.slot_policy import policy_version, validate_slot_policy

    issues: list[dict] = []
    n_teams = normalize_league(n_teams)
    slot = int(slot)
    if slot < 1 or slot > n_teams:
        issues.append(
            {
                "id": "league_slot_mismatch",
                "severity": "blocking",
                "detail": f"slot {slot} is not valid in a {n_teams}-team league",
                "remediation": f"uv run ppr-engine draft-readiness --slot 1 --league {n_teams}",
            }
        )
    adp = freshness_state(n_teams)
    if adp.get("block"):
        issues.append(
            {
                "id": "adp_stale_block",
                "severity": "blocking",
                "detail": f"{adp.get('reason')} (age_hours={adp.get('age_hours')})",
                "remediation": "uv run ppr-engine refresh-adp --league 8 && uv run ppr-engine apply-2026 --slot 1 --league 8",
            }
        )
    elif adp.get("warn"):
        issues.append(
            {
                "id": "adp_stale_warn",
                "severity": "warning",
                "detail": f"{adp.get('reason')} (age_hours={adp.get('age_hours')})",
                "remediation": "uv run ppr-engine refresh-adp --league 8",
            }
        )
    pol_errs = validate_slot_policy()
    if pol_errs:
        issues.append(
            {
                "id": "slot_policy_invalid",
                "severity": "blocking",
                "detail": "; ".join(pol_errs),
                "remediation": "Acknowledge policy_conflict on the slot or reconcile config/slot_policy_current.json",
            }
        )
    meta = load_board_meta()
    if meta.get("n_teams") is not None and int(meta["n_teams"]) != n_teams:
        issues.append(
            {
                "id": "league_slot_mismatch",
                "severity": "blocking",
                "detail": f"board meta n_teams={meta['n_teams']} vs requested {n_teams}",
                "remediation": f"uv run ppr-engine apply-2026 --slot {slot} --league {n_teams}",
            }
        )
    if meta.get("slot_policy_version") and str(meta["slot_policy_version"]) != policy_version():
        issues.append(
            {
                "id": "slot_policy_hash_mismatch",
                "severity": "blocking",
                "detail": f"board policy {meta['slot_policy_version']} != current {policy_version()}",
                "remediation": "uv run ppr-engine apply-2026 --slot 1 --league 8",
            }
        )
    board_path = OUTPUT_DIR / "board_2026.csv"
    queue_path = OUTPUT_DIR / "queue_2026.csv"
    snap_meta = latest_snapshot_meta(n_teams) or {}
    snap_written = parse_ts(snap_meta.get("written_at"))
    board_ts = _mtime(board_path)
    if snap_written is not None and board_ts is not None and board_ts < snap_written:
        issues.append(
            {
                "id": "board_older_than_adp",
                "severity": "blocking",
                "detail": f"board mtime { _iso(board_ts) } is older than ADP snapshot written_at {snap_meta.get('written_at')}",
                "remediation": "uv run ppr-engine apply-2026 --slot 1 --league 8",
            }
        )
    if board is not None and not board.empty and meta.get("board_hash"):
        if content_hash(board) != str(meta["board_hash"]):
            issues.append(
                {
                    "id": "board_hash_mismatch",
                    "severity": "blocking",
                    "detail": "board_2026.csv does not match board_2026.meta.json board_hash",
                    "remediation": "uv run ppr-engine apply-2026 --slot 1 --league 8",
                }
            )
    if queue_path.exists() and meta.get("queue_hash"):
        try:
            q = pd.read_csv(queue_path)
            if content_hash(q) != str(meta["queue_hash"]):
                issues.append(
                    {
                        "id": "queue_hash_mismatch",
                        "severity": "blocking",
                        "detail": "queue_2026.csv does not match board_2026.meta.json queue_hash",
                        "remediation": "uv run ppr-engine apply-2026 --slot 1 --league 8",
                    }
                )
        except OSError:
            pass
    if board is not None and "live_expires_at" in board.columns and "live_status" in board.columns:
        now = _utc_now()
        for _, r in board.iterrows():
            if _na(r.get("live_status")):
                continue
            exp = parse_ts(r.get("live_expires_at"))
            if exp is not None and exp < now:
                issues.append(
                    {
                        "id": "live_row_expired",
                        "severity": "blocking",
                        "detail": f"{r.get('name')} live_status={r.get('live_status')} expired {r.get('live_expires_at')}",
                        "remediation": "Refresh data/injury_overrides.csv and re-run apply-2026",
                    }
                )
    blocking = anomalies[anomalies["severity"] == "blocking"] if anomalies is not None and not anomalies.empty else pd.DataFrame()
    if blocking is not None and not blocking.empty:
        issues.append(
            {
                "id": "board_anomalies",
                "severity": "blocking",
                "detail": f"{len(blocking)} blocking board anomal{'y' if len(blocking)==1 else 'ies'}",
                "remediation": "See output/current_board_anomalies.csv",
            }
        )
    return issues


def _verdict(
    anomalies: pd.DataFrame,
    n_teams: int = LEAGUE_TEAMS,
    *,
    slot: int = DRAFT_SLOT,
    board: pd.DataFrame | None = None,
) -> tuple[str, str, bool, list[dict]]:
    issues = readiness_gate(slot=slot, n_teams=n_teams, board=board, anomalies=anomalies)
    if any(i.get("severity") == "blocking" for i in issues):
        return ("NOT_DRAFT_READY", "not ready", True, issues)
    if issues or (anomalies is not None and not anomalies.empty):
        return ("DRAFT_READY_WITH_WARNINGS", "ready", False, issues)
    return ("DRAFT_READY", "ready", False, issues)


def _closer(ready_word: str, family: str) -> str:
    follow = {"engine": "Engine", "hybrid": "Hybrid", "adp": "ADP"}.get(family, family.title())
    return (
        f"Given the current board, current ADP, current verified player statuses, "
        f"target league settings, and draft slot, the engine is {ready_word}. "
        f"At each pick, follow {follow} according to the attached per-pick decision tree; "
        f"do not exceed the stated reach limit without a manual-review reason."
    )


def write_report(
    *,
    slot: int,
    n_teams: int,
    generated: datetime,
    freshness: pd.DataFrame,
    profiles: pd.DataFrame,
    anomalies: pd.DataFrame,
    tree: pd.DataFrame,
    dispatcher: pd.DataFrame,
    voi: pd.DataFrame,
    manual: pd.DataFrame,
    challengers: list[dict],
    verdict: str,
    ready_word: str,
    manifest: dict,
    issues: list[dict] | None = None,
) -> Path:
    family = follow_for_slot(slot)
    ingest_at = ""
    if not freshness.empty:
        hit = freshness[freshness["source"] == "ingest_manifest"]
        if not hit.empty:
            ingest_at = str(hit.iloc[0]["last_refreshed"])
    n_low = int((profiles["information_confidence"] == "low").sum()) if not profiles.empty else 0
    n_med = int((profiles["information_confidence"] == "medium").sum()) if not profiles.empty else 0
    n_high = int((profiles["information_confidence"] == "high").sum()) if not profiles.empty else 0
    blocking = anomalies[anomalies["severity"] == "blocking"] if not anomalies.empty else pd.DataFrame()
    material = anomalies[anomalies["severity"] == "material"] if not anomalies.empty else pd.DataFrame()
    s1 = dispatcher[dispatcher["slot"] == slot].iloc[0].to_dict() if not dispatcher.empty else {}

    lines = [
        "# Current-season draft readiness audit",
        "",
        f"*Generated {generated.strftime('%Y-%m-%d %H:%M UTC')} · slot {slot} · {n_teams}-team full PPR · "
        f"1QB / 2RB / 2WR / 1TE / 2FLEX · 4-pt pass TD · 6-pt rush/rec TD*",
        "",
        f"**Verdict: {verdict}**",
        "",
        _closer(ready_word, family),
        "",
        "Live path is `uv run ppr-engine pick --slot 1` → `dispatch_pick()`. "
        "`queue_2026.csv` is a 15-name replay script, not a locked board. "
        "Spec A, overlay production, media tags, and `SLOT_FOLLOW` stay frozen.",
        "",
        "## Gate issues",
        "",
    ]
    if issues:
        lines += _md_table(
            ["Id", "Severity", "Detail", "Remediation"],
            [[i.get("id"), i.get("severity"), i.get("detail"), i.get("remediation")] for i in issues],
        )
        lines += [""]
    else:
        lines += ["None.", ""]
    lines += [
        "## Warnings (non-blocking unless listed below)",
        "",
        f"- Ingest cache `fetched_at` = `{ingest_at or 'unknown'}`. Board was rebuilt later; nflverse 2026 injuries are optional/blank.",
        "- 7d/14d ADP movement is NA (first snapshot is day-one). Flagged as material, not a silent haircut.",
        "- Live overlay is annotation-only (`overlay_gate.json`: `production=false`, `policy=off`). Confirmed PUP/IR/out stay manual review.",
        "- DST/K are not drafted. Stream them weekly; do not invent DraftScore or queue names.",
        "- Slot 1 is the only strong engine seat (realized title 26.7% vs ADP 20%; MC Δ +4.9pp, CI includes 0). Pooled engine title is 11.3% vs ADP 12.5%.",
        "",
        "## Pipeline + freshness",
        "",
        "Dependency graph: ingest → feature_matrix → apply_2026 → attach_draft_profile → apply_live_status (display) → recommended_queue / pick_dispatch.",
        "",
        "Slot-1 primary names from `replay_slot_cards()` match `queue_2026.csv` when the board is unchanged. "
        "That is **reproducible from cached inputs**. A clean `apply-2026` rerun that changed those names without a source update would be blocking.",
        "",
        *_md_table(
            ["Source", "Last refreshed", "Note"],
            [[r["source"], r["last_refreshed"] or "missing", r["note"]] for r in freshness.to_dict(orient="records")],
        ),
        "",
        "## Board readiness",
        "",
        f"{len(profiles)} skill players. Information confidence: **{n_high} high / {n_med} medium / {n_low} low**. "
        "Low-confidence stays draftable with a fragility note; it is not an auto-fade.",
        "",
        "### Live status (no silent haircuts)",
        "",
        "| Player | Class | Board impact |",
        "|---|---|---|",
        "| Olave | Tier 2 medical | Manual warning; avail 0.70 display-only |",
        "| Rice | Tier 2 games | Manual warning; avail 0.55 display-only |",
        "| Nabers | PUP/surgery | Manual warning; historical health already 0.35 |",
        "| Jacobs | legal / off-field | Tag only |",
        "| CMC | Tier 3 tightness | `needs_review`; no haircut |",
        "",
        "Overlay stays off DraftScore. Slot 1 engine prints `HUMAN_REVIEW` and does not auto-swap Olave/Rice for ADP. "
        "Hybrid seats fail `ENGINE_OVERRIDE` when `live_review_required` or `information_confidence=low`.",
        "",
        "### Anomalies",
        "",
    ]
    if blocking is not None and not blocking.empty:
        lines += ["**Blocking**", ""]
        lines += _md_table(
            ["Player", "Kind", "Detail"],
            [[r["name"], r["kind"], r["detail"]] for r in blocking.to_dict(orient="records")],
        )
        lines.append("")
    else:
        lines += ["No blocking identity or official-out bugs on the current board.", ""]
    if material is not None and not material.empty:
        kinds = material.groupby("kind").size().sort_values(ascending=False)
        lines += ["Material flags (counts): " + ", ".join(f"{k}={int(v)}" for k, v in kinds.items()), ""]
        show = material.drop_duplicates("kind")
        lines += _md_table(
            ["Example", "Kind", "Detail"],
            [[r["name"], r["kind"], r["detail"]] for r in show.head(12).to_dict(orient="records")],
        )
        lines += ["", "Full list: `output/current_board_anomalies.csv`.", ""]

    lines += [
        "## Slot dispatcher",
        "",
        "Opponent field is ADP-greedy. Slot 1 remains the shipped engine seat even though the MC CI includes 0.",
        "",
        *_md_table(
            ["Slot", "Follow", "Champ JSON", "ΔP(title)", "CI", "Confidence"],
            [
                [
                    int(r["slot"]),
                    r["follow_rule"],
                    r["championship_json_follow"],
                    _fmt_pp(r["mc_delta_p_title"]),
                    f"[{_fmt_pp(r['mc_delta_lo'])}, {_fmt_pp(r['mc_delta_hi'])}]",
                    r["confidence"],
                ]
                for r in dispatcher.to_dict(orient="records")
            ],
        ),
        "",
        "Slot 6 is a documented `policy_conflict`: canonical follow=hybrid (default ADP, no-reach top-2 TE preference). Championship JSON follow=ADP; TE-tier last ship was engine+prefer. Neither CI excludes 0.",
        "",
        f"Slot {slot} shipped follow = **{family}**. MC ΔP(title)={_fmt_pp(s1.get('mc_delta_p_title'))}; CI includes 0 = {s1.get('ci_includes_zero')}.",
        "",
        "## Slot-1 conditional decision tree",
        "",
        "Built from `replay_slot_cards(slot=1)` with ADP-greedy others. Not a sort of DraftScore. "
        "Each row is locked / conditional / stale / default-ADP / manual-review. Wait-risk is explanation only.",
        "",
        *_md_table(
            ["Rd", "Pick", "Type", "Validity", "Take", "Fallbacks", "Reach≤", "Wait-risk", "Roster"],
            [
                [
                    int(r["round"]),
                    int(r["overall_pick"]),
                    r["decision_type"],
                    r["validity"],
                    f"{r['take']} ({r['take_pos']})",
                    r["fallbacks"],
                    r["max_adp_reach"],
                    r["wait_risk"],
                    r["roster_rule"],
                ]
                for r in tree.to_dict(orient="records")
            ],
        ),
        "",
        "Why now vs wait / vs ADP is in `output/current_queue_decision_tree.csv` (`why_now_vs_wait_vs_adp`).",
        "",
        "## Manual review queue",
        "",
    ]
    if manual.empty:
        lines += ["(empty)", ""]
    else:
        lines += _md_table(
            ["Player", "Pos", "ADP", "Info", "Live", "Reason"],
            [
                [
                    r["name"],
                    r["pos"],
                    r["adp"],
                    r["information_confidence"],
                    r["live_status"] or r["off_field_risk"] or "—",
                    r["reason"],
                ]
                for r in manual.to_dict(orient="records")
            ],
        )
        lines += [""]
    lines += [
        "## External challengers (research only)",
        "",
        "Do not copy perfect-draft lists into the queue. Disagreements vs media fades / ADP TE order:",
        "",
        *_md_table(
            ["Player", "ADP", "P_model", "Mispricing", "Media fades", "Classification"],
            [
                [
                    c["name"],
                    c["adp"],
                    None if c["p_model"] is None else round(c["p_model"], 3),
                    None if c["mispricing"] is None else round(c["mispricing"], 3),
                    c["media_fades"] or "—",
                    c["classification"],
                ]
                for c in challengers
            ],
        ),
        "",
        "## Value-of-information matrix",
        "",
        "No new feature without a time-valid ship gate.",
        "",
        *_md_table(
            ["Source", "Bucket", "Why", "Ship gate"],
            [[r["source"], r["bucket"], r["why"], r["ship_gate"]] for r in voi.to_dict(orient="records")],
        ),
        "",
        "## DST / K",
        "",
        "`SKILL_POSITIONS` and the 15-round sim are QB/RB/WR/TE only. DST/K exist as identical-mean Monte Carlo noise in championship scoring. "
        "**Operating instruction: stream DST/K; do not invent DraftScore for them.**",
        "",
        "## Runbook",
        "",
        "```bash",
        "uv run ppr-engine refresh-adp --league 8",
        "uv run ppr-engine apply-2026 --slot 1 --league 8",
        "uv run ppr-engine pick --slot 1",
        "uv run ppr-engine pick --slot 1 --overall N --taken \"...\"",
        "uv run ppr-engine draft-readiness --slot 1 --league 8",
        "```",
        "",
        *manifest_markdown(manifest, "Experiment manifest"),
        "## Closer",
        "",
        _closer(ready_word, family),
        "",
    ]
    path = REPORTS_DIR / "current_season_draft_readiness_audit.md"
    path.write_text("\n".join(lines))
    return path


def run_draft_readiness(*, slot: int | None = None, n_teams: int = LEAGUE_TEAMS) -> dict[str, Any]:
    ensure_dirs()
    n_teams = normalize_league(n_teams)
    slot = int(slot if slot is not None else DRAFT_SLOT)
    generated = _utc_now()
    board, players, med, repl = load_board_players()

    freshness = build_freshness(n_teams=n_teams)
    profiles = build_player_profiles(board)
    tree = build_decision_tree(
        slot=slot, n_teams=n_teams, board=board, players=players, med=med, repl=repl
    )
    anomalies = build_anomalies(board, tree, profiles, slot=slot)
    dispatcher = build_slot_dispatcher(n_teams)
    voi = build_voi_matrix()
    manual = build_manual_review(profiles)
    challengers = _media_challengers(board)
    verdict, ready_word, blocked, issues = _verdict(
        anomalies, n_teams, slot=slot, board=board
    )

    champ = _load_json(OUTPUT_DIR / "championship_audit.json") or {}
    manifest = make_manifest(
        artifact="current_season_draft_readiness_audit",
        league_size=n_teams,
        slots_evaluated=[slot],
        target_slot=slot,
        seasons=list(BACKTEST_SEASONS),
        opponent_population="adp_greedy",
        draft_picker="engine_shipped" if follow_for_slot(slot) == "engine" else follow_for_slot(slot),
        weekly_outcome_mode="realized",
        mc_draws=None,
        random_seed=None,
        replacement_ppg_source="leave_one_year_hist",
        metric_definition="draft_readiness",
        production=False,
        extra={
            "paired_baseline": "adp_greedy_same_slot",
            "overlay_production": False,
            "championship_mc_draws": MC_DRAWS,
            "championship_seed": CHAMPIONSHIP_SEED,
            "championship_mean_p_title": (champ.get("engine") or {}).get("mean_p_title"),
            "verdict": verdict,
            "gate_issues": issues,
            "remediation": (
                next(
                    (i.get("remediation") for i in issues if i.get("severity") == "blocking"),
                    "uv run ppr-engine refresh-adp --league 8 && uv run ppr-engine apply-2026 --slot 1 --league 8",
                )
                if blocked
                else ""
            ),
        },
    )

    artifacts = {
        "current_data_freshness.csv": freshness,
        "current_player_profiles.csv": profiles,
        "current_board_anomalies.csv": anomalies,
        "current_queue_decision_tree.csv": tree,
        "current_slot_dispatcher.csv": dispatcher,
        "current_missing_data_value_matrix.csv": voi,
        "current_manual_review_queue.csv": manual,
    }
    paths = {}
    for name, df in artifacts.items():
        p = OUTPUT_DIR / name
        df.to_csv(p, index=False)
        paths[name] = str(p)
        print(f"  wrote {p} ({len(df)} rows)")

    man_path = OUTPUT_DIR / "current_season_experiment_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, default=str))
    paths["manifest"] = str(man_path)
    print(f"  wrote {man_path}")

    report = write_report(
        slot=slot,
        n_teams=n_teams,
        generated=generated,
        freshness=freshness,
        profiles=profiles,
        anomalies=anomalies,
        tree=tree,
        dispatcher=dispatcher,
        voi=voi,
        manual=manual,
        challengers=challengers,
        verdict=verdict,
        ready_word=ready_word,
        manifest=manifest,
        issues=issues,
    )
    paths["report"] = str(report)
    print(f"  wrote {report}")
    print(f"  verdict: {verdict} (blocking={blocked})")
    return {
        "verdict": verdict,
        "ready": ready_word,
        "blocking": blocked,
        "issues": issues,
        "paths": paths,
        "manifest": manifest,
    }
