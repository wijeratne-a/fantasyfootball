"""P5 fail-closed as-of bus. Display labels only unless a source-type backtest passed.

Does not import pick_dispatch. Does not flip overlay production. Does not write
e_ppg / e_games / e_points / DraftScore without a passing overlay-style backtest
attached to that source type.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from ppr_engine.config import APPLY_SEASON, OVERLAY_BACKTEST_SEASONS
from ppr_engine.ingest import load_table
from ppr_engine.live_status import load_overlay_gate, load_overrides, official_rows_from_injuries, parse_ts
from ppr_engine.overlay_backtest import week1_close_asof
from ppr_engine.paths import OUTPUT_DIR, ensure_dirs
from ppr_engine.scoring_spec import assert_locked_scoring, scoring_hash
from ppr_engine.trust_flags import attach_trust_flags, load_trust_inputs, norm_team, roster_team_map

MODEL_VERSION = "asof_bus_2026.08.27"
REQUIRED_HASH = "dae0e05e986e5fe0"

SOURCE_TYPES = ("official_injury_report", "transaction", "depth_chart", "rumor")
EFFECT_TYPES = ("e_games_multiplier_candidate", "role_remap_candidate", "label_only")
SCORE_COLUMNS = frozenset(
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
        "prev_target_share",
        "prev_air_yards_share",
        "prev_route_participation",
        "prev_backfield_touch_share",
        "prev_inside5_carry_share",
    }
)
LABEL_COLUMNS = frozenset(
    {
        "team_change",
        "adp_vs_roster_conflict",
        "n1_team",
        "roster26_team",
        "live_status",
        "live_note",
        "team_change_detected_at",
        "team_change_published_at",
        "asof_source_type",
        "data_completeness",
        "information_confidence",
        "confidence_reasons",
        "overlay_e_games_note",
    }
)
SNAPSHOT_PATH = OUTPUT_DIR / "asof_roster_snapshot.csv"

SOURCE_EFFECT = {
    "official_injury_report": "e_games_multiplier_candidate",
    "transaction": "label_only",
    "depth_chart": "role_remap_candidate",
    "rumor": "label_only",
}


class AsOfRejected(ValueError):
    """Item never enters the bus."""


class AsOfGated(ValueError):
    """Item is in the bus but cannot write a score-bearing column."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _pid(s) -> str:
    v = str(s or "").strip()
    return "" if v.lower() in ("", "nan", "none") else v


def ingest_item(item: dict[str, Any]) -> dict[str, Any]:
    """Hard filter: no published_at → not on the bus. Classify effect type."""
    pub = item.get("published_at") or item.get("as_of") or item.get("source_published_at")
    ts = parse_ts(pub)
    if ts is None:
        raise AsOfRejected("no published_at")
    src = str(item.get("source_type") or "").strip()
    if src not in SOURCE_TYPES:
        raise AsOfRejected(f"unknown source_type={src}")
    effect = str(item.get("effect_type") or SOURCE_EFFECT.get(src) or "")
    if effect not in EFFECT_TYPES:
        raise AsOfRejected(f"unknown effect_type={effect}")
    out = dict(item)
    out["published_at"] = ts.isoformat()
    out["source_type"] = src
    out["effect_type"] = effect
    if not out.get("expires_at"):
        out["expires_rule"] = "until next official report or roster snapshot"
    return out


def _gate_allows_scores(gate: dict | None, source_type: str) -> bool:
    g = gate or {}
    if not bool(g.get("passed")):
        return False
    allowed = g.get("allowed_source_types") or g.get("source_types") or []
    if allowed and source_type not in allowed:
        return False
    return True


def apply_item_to_board(
    board: pd.DataFrame,
    item: dict[str, Any],
    *,
    overlay_gate: dict | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Write labels or, if gated-and-passed, scores. Fail-closed otherwise."""
    accepted = ingest_item(item)
    cols = list(columns or [])
    if not cols:
        cols = [c for c in accepted.get("writes", []) if c]
    if accepted["effect_type"] == "label_only":
        blocked = [c for c in cols if c in SCORE_COLUMNS]
        if blocked:
            raise AsOfGated(f"label_only cannot write score columns {blocked}")
        return _write_labels(board, accepted, cols)
    if not _gate_allows_scores(overlay_gate, accepted["source_type"]):
        raise AsOfGated(
            f"{accepted['effect_type']} cannot write scores without a passing overlay-style backtest"
        )
    return _write_scores(board, accepted, cols)


def _write_labels(board: pd.DataFrame, item: dict, cols: list[str]) -> pd.DataFrame:
    out = board.copy()
    pid = _pid(item.get("player_id"))
    if not pid or "player_id" not in out.columns:
        return out
    hit = out["player_id"].astype(str).eq(pid)
    for c in cols:
        if c in SCORE_COLUMNS:
            raise AsOfGated(f"label path refused score column {c}")
        if c not in out.columns:
            out[c] = pd.NA
        if c in item:
            out.loc[hit, c] = item[c]
    if "asof_source_type" not in out.columns:
        out["asof_source_type"] = ""
    out.loc[hit, "asof_source_type"] = item.get("source_type")
    return out


def _write_scores(board: pd.DataFrame, item: dict, cols: list[str]) -> pd.DataFrame:
    """Only reached when overlay_gate.passed is True for this source type."""
    out = board.copy()
    pid = _pid(item.get("player_id"))
    hit = out["player_id"].astype(str).eq(pid)
    for c in cols:
        if c not in out.columns:
            out[c] = pd.NA
        if c in item:
            out.loc[hit, c] = item[c]
    return out


def classify_curated_overrides() -> list[dict]:
    """CMC/Jacobs/Rice/Olave/Nabers: label_only by construction."""
    ov = load_overrides()
    items = []
    if ov is None or ov.empty:
        return items
    for _, r in ov.iterrows():
        items.append(
            {
                "player_id": r.get("player_id"),
                "published_at": r.get("source_published_at") or r.get("as_of"),
                "source_type": "rumor",
                "effect_type": "label_only",
                "writes": ["live_status", "live_note"],
                "status": r.get("status"),
            }
        )
    return items


def historical_injury_items(injuries: pd.DataFrame | None = None) -> list[dict]:
    """Week-1-close official reports, 2018–2025. Not 2026 (feed empty; do not simulate)."""
    if injuries is None:
        try:
            injuries = load_table("injuries")
        except (OSError, FileNotFoundError):
            return []
    items = []
    for year in OVERLAY_BACKTEST_SEASONS:
        asof = week1_close_asof(injuries, year)
        if asof is None:
            continue
        rows = official_rows_from_injuries(injuries, season=year, as_of=asof, week_max=1)
        if rows is None or rows.empty:
            continue
        for _, r in rows.iterrows():
            pub = r.get("source_published_at") or r.get("as_of") or asof
            items.append(
                {
                    "player_id": r.get("player_id"),
                    "season": year,
                    "published_at": pub,
                    "source_type": "official_injury_report",
                    "effect_type": "e_games_multiplier_candidate",
                    "writes": ["e_games"],
                    "expected_games_mid": r.get("expected_games_mid"),
                }
            )
    return items


def run_transaction_asof(board: pd.DataFrame | None = None) -> dict:
    """Diff current roster/ADP team vs last snapshot. Label-only team_change update."""
    ensure_dirs()
    hist, rosters, overrides = load_trust_inputs()
    if board is None:
        board = pd.read_csv(OUTPUT_DIR / "board_2026_8.csv")
    out = attach_trust_flags(board, hist=hist, rosters=rosters, overrides=overrides)
    rmap = roster_team_map(rosters)
    now = utc_now().isoformat()
    cur = pd.DataFrame(
        {
            "player_id": out["player_id"].astype(str) if "player_id" in out.columns else [],
            "board_team": out["team"].map(norm_team) if "team" in out.columns else "",
            "roster_team": out["player_id"].astype(str).map(rmap).fillna("") if "player_id" in out.columns else "",
        }
    )
    n_new = 0
    if SNAPSHOT_PATH.exists():
        prev = pd.read_csv(SNAPSHOT_PATH)
        prev["player_id"] = prev["player_id"].astype(str)
        merged = cur.merge(prev, on="player_id", how="left", suffixes=("", "_prev"))
        changed = merged["roster_team"].fillna("").ne("") & merged.get("roster_team_prev", pd.Series("", index=merged.index)).fillna("").ne("") & merged["roster_team"].ne(merged.get("roster_team_prev", ""))
        n_new = int(changed.sum())
        if n_new and "player_id" in out.columns:
            pids = set(merged.loc[changed, "player_id"].astype(str))
            hit = out["player_id"].astype(str).isin(pids)
            out.loc[hit, "team_change"] = True
            out["team_change_detected_at"] = out.get("team_change_detected_at", "")
            out.loc[hit, "team_change_detected_at"] = now
            out["team_change_published_at"] = out.get("team_change_published_at", "")
            out.loc[hit, "team_change_published_at"] = now
    cur.to_csv(SNAPSHOT_PATH, index=False)
    out.to_csv(OUTPUT_DIR / "board_2026_8.csv", index=False)
    return {
        "n_board": int(len(out)),
        "n_snapshot_rows": int(len(cur)),
        "n_new_roster_diffs": n_new,
        "effect_type": "label_only",
        "requires_overlay_backtest": False,
        "snapshot": str(SNAPSHOT_PATH),
    }


def validate_injury_path_dormant() -> dict:
    """Historical week-1 items classify and stay gated. 2026 is not backfilled."""
    gate = load_overlay_gate()
    items = historical_injury_items()
    toy = pd.DataFrame(
        {
            "player_id": ["x"],
            "e_games": [14.0],
            "e_ppg": [10.0],
            "e_points": [140.0],
        }
    )
    blocked = 0
    classified = 0
    for it in items[:25]:
        classified += 1
        try:
            apply_item_to_board(toy, it, overlay_gate=gate, columns=["e_games"])
        except AsOfGated:
            blocked += 1
        except AsOfRejected:
            blocked += 1
    return {
        "n_historical_items": len(items),
        "n_checked": classified,
        "n_blocked": blocked,
        "overlay_gate_passed": bool(gate.get("passed")),
        "overlay_production": bool(gate.get("production")),
        "2026_simulated": False,
    }


def run_asof_bus() -> dict:
    assert_locked_scoring()
    if scoring_hash() != REQUIRED_HASH:
        raise SystemExit(f"scoring hash {scoring_hash()} != {REQUIRED_HASH}")
    ensure_dirs()
    print("  transaction as-of (label-only)…", flush=True)
    tx = run_transaction_asof()
    print(f"    snapshot={tx['n_snapshot_rows']} new_diffs={tx['n_new_roster_diffs']}", flush=True)
    print("  curated overrides stay label_only…", flush=True)
    curated = classify_curated_overrides()
    gate = load_overlay_gate()
    toy = pd.DataFrame({"player_id": ["00-0033280"], "e_games": [17.0], "live_status": [""], "live_note": [""]})
    curated_blocked_scores = 0
    for it in curated:
        it = {**it, "writes": ["e_games"]}
        try:
            apply_item_to_board(toy, it, overlay_gate=gate, columns=["e_games"])
        except (AsOfGated, AsOfRejected):
            curated_blocked_scores += 1
    print("  historical injury path (dormant for 2026)…", flush=True)
    inj = validate_injury_path_dormant()
    payload = {
        "generated_utc": utc_now().isoformat(),
        "scoring_hash": scoring_hash(),
        "model_version": MODEL_VERSION,
        "transaction": tx,
        "n_curated_label_only": len(curated),
        "curated_score_writes_blocked": curated_blocked_scores,
        "injury_path": inj,
        "overlay_gate_passed": bool(gate.get("passed")),
        "overlay_production": bool(gate.get("production")),
    }
    print(
        f"  injury historical items={inj['n_historical_items']} blocked={inj['n_blocked']} "
        f"gate.passed={inj['overlay_gate_passed']}",
        flush=True,
    )
    return payload
