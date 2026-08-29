"""Load the media hypothesis library. Research-only; never production."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ppr_engine.names import norm_name
from ppr_engine.paths import DATA_DIR

MEDIA_PATH = DATA_DIR / "media_perfect_drafts.json"
# half-PPR / 12-team hypothesis tags. Not converted. Never a points-training or MAE source.
POINTS_ACCURACY_EXCLUDED = True
POINTS_ACCURACY_EXCLUSION_REASON = (
    "data/media_perfect_drafts.json is labeled half_ppr / 12-team. "
    "No reception-level conversion to 1.0 PPR or 8-team roster restatement exists. "
    "Eligible uses: strategy-tag translation and named-call hit rates on this league's already-scored boards. "
    "Ineligible: points training, PPG MAE, season-PPR accuracy, or promotion.evaluate evidence."
)

STRATEGY_RULES = {
    "hero_rb": {"r1_6_open": "rb_wr"},
    "zero_rb": {"r1_6_open": "wr_wr"},
    "wr_early": {"r1_6_open": "wr_wr"},
    "wait_qb": {"wr3_before_qb": True},
    "elite_te": {"te_early": "prefer"},
}


def load_media_library(path: Path | None = None) -> dict:
    p = path or MEDIA_PATH
    if not p.exists():
        return {"snapshots": []}
    return json.loads(p.read_text())


def snapshots_for_year(year: int, lib: dict | None = None) -> list[dict]:
    lib = lib or load_media_library()
    return [s for s in lib.get("snapshots") or [] if int(s.get("year") or 0) == int(year)]


def match_name(name: str, board: pd.DataFrame) -> dict | None:
    nk = norm_name(name)
    if board is None or board.empty or not nk:
        return None
    names = board["name"] if "name" in board.columns else board.get("player_name")
    if names is None:
        return None
    keys = names.map(norm_name)
    hit = board[keys == nk]
    if hit.empty:
        # last-token fallback only if unique
        last = nk.split()[-1] if nk.split() else ""
        if last:
            cand = board[keys.str.endswith(last)]
            if len(cand) == 1:
                hit = cand
    if hit.empty:
        return None
    row = hit.iloc[0]
    return {
        "player_id": row.get("player_id"),
        "name": row.get("name") or row.get("player_name"),
        "pos": row.get("pos"),
        "adp": row.get("adp"),
        "p_model": row.get("p_model") or row.get("p_elite_a") or row.get("p_elite"),
        "elite": bool(row.get("elite")) if "elite" in row.index and pd.notna(row.get("elite")) else None,
        "ppg": row.get("ppg"),
        "games": row.get("games"),
        "adp_pos_rank": row.get("adp_pos_rank"),
    }


def resolve_calls(snap: dict, board: pd.DataFrame) -> dict:
    targets = []
    fades = []
    unmatched = []
    for t in snap.get("explicit_targets") or []:
        m = match_name(t.get("name"), board)
        rec = dict(t)
        if m is None:
            rec["matched"] = False
            unmatched.append(t.get("name"))
        else:
            rec.update(m)
            rec["matched"] = True
        targets.append(rec)
    for t in snap.get("explicit_fades") or []:
        m = match_name(t.get("name"), board)
        rec = dict(t)
        if m is None:
            rec["matched"] = False
            unmatched.append(t.get("name"))
        else:
            rec.update(m)
            rec["matched"] = True
        fades.append(rec)
    return {"targets": targets, "fades": fades, "unmatched": unmatched}


def target_name_keys(snaps: list[dict], round_num: int | None = None) -> set[str]:
    keys = set()
    for s in snaps:
        for t in s.get("explicit_targets") or []:
            if round_num is not None and t.get("round") not in (None, round_num):
                # still allow unnamed-round targets
                if t.get("round") is not None and int(t.get("round")) != int(round_num):
                    continue
            keys.add(norm_name(t.get("name")))
    return keys
