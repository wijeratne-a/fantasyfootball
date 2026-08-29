"""Media hypothesis library backtest. Research-only; does not change production."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ppr_engine.archetypes import yprr_median_by_pos
from ppr_engine.config import APPLY_SEASON, BACKTEST_SEASONS, LEAGUE_TEAMS
from ppr_engine.experiment_manifest import make_manifest, manifest_markdown
from ppr_engine.draft_backtest import _year_boards
from ppr_engine.draft_sim import board_to_players, simulate_snake
from ppr_engine.ingest import load_table
from ppr_engine.lineup_ev import replacement_ppg, team_bye_table
from ppr_engine.market import eligible_history
from ppr_engine.media_drafts import (
    POINTS_ACCURACY_EXCLUDED,
    POINTS_ACCURACY_EXCLUSION_REASON,
    STRATEGY_RULES,
    load_media_library,
    resolve_calls,
    snapshots_for_year,
    target_name_keys,
)
from ppr_engine.names import norm_name
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.scoring_spec import assert_locked_scoring


def _adp_rank_in_pos(board: pd.DataFrame) -> pd.Series:
    pos = board["pos"].astype(str)
    adp = pd.to_numeric(board["adp"], errors="coerce")
    return adp.groupby(pos).rank(method="min")


def _finish_rank_in_pos(board: pd.DataFrame) -> pd.Series:
    pos = board["pos"].astype(str)
    ppg = pd.to_numeric(board["ppg"], errors="coerce")
    return ppg.groupby(pos).rank(ascending=False, method="min")


def _score_targets(snap: dict, board: pd.DataFrame) -> list[dict]:
    resolved = resolve_calls(snap, board)
    board = board.copy()
    board["_adp_rank"] = _adp_rank_in_pos(board)
    board["_fin_rank"] = _finish_rank_in_pos(board)
    by_id = {str(r.get("player_id")): r for _, r in board.iterrows()}
    rows = []
    for t in resolved["targets"]:
        if not t.get("matched"):
            rows.append({**t, "kind": "target", "source": snap.get("source"), "year": snap.get("year"), "hit": None})
            continue
        pid = str(t.get("player_id"))
        r = by_id.get(pid)
        elite = bool(r.get("elite")) if r is not None else False
        adp_r = float(r["_adp_rank"]) if r is not None and pd.notna(r.get("_adp_rank")) else np.nan
        fin_r = float(r["_fin_rank"]) if r is not None and pd.notna(r.get("_fin_rank")) else np.nan
        beat_adp = bool(np.isfinite(adp_r) and np.isfinite(fin_r) and fin_r + 0.5 < adp_r)
        rec_round = t.get("round")
        available = True
        if rec_round and r is not None and pd.notna(r.get("adp")):
            # 12-team round vs 8-team ADP: compare ADP to 12*round
            available = float(r["adp"]) <= float(rec_round) * 12 + 4
        rows.append(
            {
                "kind": "target",
                "year": snap.get("year"),
                "source": snap.get("source"),
                "published_at": snap.get("published_at"),
                "adp_snapshot_date": snap.get("adp_snapshot_date"),
                "name": t.get("name"),
                "player_id": t.get("player_id"),
                "round": rec_round,
                "adp": t.get("adp"),
                "ppg": t.get("ppg") if t.get("ppg") is not None else (None if r is None else r.get("ppg")),
                "games": t.get("games") if t.get("games") is not None else (None if r is None else r.get("games")),
                "elite": elite,
                "beat_adp_rank": beat_adp,
                "available_in_round": available,
                "hit": bool(elite or beat_adp),
                "matched": True,
            }
        )
    for t in resolved["fades"]:
        if not t.get("matched"):
            rows.append({**t, "kind": "fade", "source": snap.get("source"), "year": snap.get("year"), "hit": None})
            continue
        pid = str(t.get("player_id"))
        r = by_id.get(pid)
        elite = bool(r.get("elite")) if r is not None else False
        games = float(r["games"]) if r is not None and pd.notna(r.get("games")) else np.nan
        ppg = float(r["ppg"]) if r is not None and pd.notna(r.get("ppg")) else np.nan
        collapsed = (np.isfinite(games) and games < 8) or (not elite)
        # Replacement: next ADP at position ~12 spots later
        repl_ppg = np.nan
        if r is not None:
            pos = str(r.get("pos"))
            adp0 = float(r["adp"]) if pd.notna(r.get("adp")) else np.nan
            same = board[board["pos"].astype(str) == pos]
            later = same[pd.to_numeric(same["adp"], errors="coerce") >= adp0 + 8]
            if not later.empty:
                repl_ppg = float(pd.to_numeric(later.iloc[0].get("ppg"), errors="coerce"))
        beat_repl = bool(np.isfinite(ppg) and np.isfinite(repl_ppg) and ppg > repl_ppg + 0.5)
        rows.append(
            {
                "kind": "fade",
                "year": snap.get("year"),
                "source": snap.get("source"),
                "published_at": snap.get("published_at"),
                "name": t.get("name"),
                "player_id": t.get("player_id"),
                "adp": t.get("adp"),
                "ppg": ppg,
                "games": games,
                "elite": elite,
                "collapsed": collapsed,
                "beat_replacement": beat_repl,
                "hit": bool(collapsed and not beat_repl),
                "matched": True,
            }
        )
    return rows


def run_media_backtest(*, n_teams: int = LEAGUE_TEAMS) -> dict:
    ensure_dirs()
    assert_locked_scoring(where="media_draft_backtest")
    assert POINTS_ACCURACY_EXCLUDED, POINTS_ACCURACY_EXCLUSION_REASON
    lib = load_media_library()
    try:
        matrix = load_table("feature_matrix")
        preds = pd.read_csv(OUTPUT_DIR / "backtest_predictions.csv")
        hist = eligible_history(matrix)
        try:
            byes = team_bye_table(load_table("schedules"))
        except FileNotFoundError:
            byes = pd.DataFrame()
        boards = _year_boards(matrix, preds, hist, byes)
    except (FileNotFoundError, OSError):
        boards = {}
        matrix = pd.DataFrame()

    call_rows = []
    unmatched = []
    for snap in lib.get("snapshots") or []:
        year = int(snap.get("year") or 0)
        board = boards.get(year)
        if year >= 2026 or board is None:
            board26 = board
            if year >= APPLY_SEASON or board is None:
                try:
                    board26 = pd.read_csv(OUTPUT_DIR / "board_2026.csv")
                except OSError:
                    board26 = board if board is not None else pd.DataFrame()
            resolved = resolve_calls(snap, board26 if board26 is not None else pd.DataFrame())
            for t in resolved["targets"]:
                call_rows.append(
                    {
                        "kind": "target",
                        "year": year,
                        "source": snap.get("source"),
                        "name": t.get("name"),
                        "round": t.get("round"),
                        "matched": t.get("matched"),
                        "adp": t.get("adp"),
                        "hit": None,
                        "outcome_available": False,
                    }
                )
            for t in resolved["fades"]:
                call_rows.append(
                    {
                        "kind": "fade",
                        "year": year,
                        "source": snap.get("source"),
                        "name": t.get("name"),
                        "matched": t.get("matched"),
                        "adp": t.get("adp"),
                        "hit": None,
                        "outcome_available": False,
                    }
                )
            unmatched.extend([n for n in resolved["unmatched"] if n])
            continue
        call_rows.extend(_score_targets(snap, board))
        unmatched.extend(resolve_calls(snap, board)["unmatched"])

    # Strategy-tag pickers on 2011–2025 (8-team translation). Slot 1 only.
    policy_rows = []
    tag_policies = {
        "engine": {},
        "adp": None,
        **STRATEGY_RULES,
    }
    for year, board in boards.items():
        if year not in BACKTEST_SEASONS:
            continue
        players = board_to_players(board)
        med = yprr_median_by_pos(board)
        hist_s = pd.to_numeric(matrix.get("season"), errors="coerce") if not matrix.empty else None
        train = matrix[hist_s < year] if hist_s is not None else board
        repl = replacement_ppg(train if train is not None and len(train) else board, n_teams)
        for name, rules in tag_policies.items():
            if name == "adp":
                rec = simulate_snake(slot=1, picker="adp", players=players, yprr_medians=med, n_teams=n_teams, repl=repl)
            elif name == "engine":
                rec = simulate_snake(slot=1, picker="engine", players=players, yprr_medians=med, n_teams=n_teams, repl=repl)
            else:
                rec = simulate_snake(
                    slot=1,
                    picker="engine",
                    players=players,
                    yprr_medians=med,
                    n_teams=n_teams,
                    repl=repl,
                    rules=dict(rules),
                )
            policy_rows.append(
                {
                    "season": year,
                    "policy": name,
                    "starter_ev": rec.get("starter_ev"),
                    "title": bool(rec.get("won_title")),
                    "playoff": bool(rec.get("made_playoffs")),
                    "n_elite": rec.get("n_elite"),
                }
            )

    # Research-only media picker for completed article years.
    media_picker_rows = []
    for year in (2024, 2025):
        board = boards.get(year)
        snaps = snapshots_for_year(year, lib)
        if board is None or not snaps:
            continue
        keys = target_name_keys(snaps)
        players = board_to_players(board)
        med = yprr_median_by_pos(board)
        repl = replacement_ppg(board, n_teams)
        rec = simulate_snake(
            slot=1,
            picker="media",
            players=players,
            yprr_medians=med,
            n_teams=n_teams,
            repl=repl,
            rules={"media_targets": list(keys)},
        )
        media_picker_rows.append(
            {
                "season": year,
                "picker": "media",
                "starter_ev": rec.get("starter_ev"),
                "title": bool(rec.get("won_title")),
                "playoff": bool(rec.get("made_playoffs")),
                "n_elite": rec.get("n_elite"),
                "research_only": True,
            }
        )

    def _pool(rows, policy):
        sub = [r for r in rows if r["policy"] == policy]
        if not sub:
            return {}
        return {
            "n": len(sub),
            "mean_starter_ev": float(np.mean([r["starter_ev"] or 0 for r in sub])),
            "title_rate": float(np.mean([1.0 if r["title"] else 0.0 for r in sub])),
            "playoff_rate": float(np.mean([1.0 if r["playoff"] else 0.0 for r in sub])),
            "mean_elite": float(np.mean([r["n_elite"] or 0 for r in sub])),
        }

    pooled = {k: _pool(policy_rows, k) for k in tag_policies}
    scored = [r for r in call_rows if r.get("hit") is not None]
    tgt = [r for r in scored if r.get("kind") == "target"]
    fad = [r for r in scored if r.get("kind") == "fade"]
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "experiment_manifest": make_manifest(
            artifact="media_draft_backtest",
            league_size=n_teams,
            slots_evaluated=[1],
            target_slot=1,
            seasons=list(BACKTEST_SEASONS),
            opponent_population="adp_greedy",
            draft_picker="engine_shipped",
            weekly_outcome_mode="realized",
            replacement_ppg_source="leave_one_year_hist",
            metric_definition="title_rate",
            tested_variable="media_strategy_tag",
            production=False,
        ),
        "note": (
            "Media is a hypothesis library. Two completed years cannot set DraftScore weights. "
            "The media picker is research-only and is not on SLOT_FOLLOW. "
            + POINTS_ACCURACY_EXCLUSION_REASON
        ),
        "points_accuracy_excluded": POINTS_ACCURACY_EXCLUDED,
        "target_hit_rate": float(np.mean([1.0 if r["hit"] else 0.0 for r in tgt])) if tgt else None,
        "fade_hit_rate": float(np.mean([1.0 if r["hit"] else 0.0 for r in fad])) if fad else None,
        "n_targets_scored": len(tgt),
        "n_fades_scored": len(fad),
        "unmatched": sorted(set(unmatched)),
        "policy_pooled_2011_2025_slot1": pooled,
        "media_picker_2024_2025": media_picker_rows,
        "production_media_picker": False,
    }
    (OUTPUT_DIR / "media_draft_backtest.json").write_text(json.dumps(payload, indent=2, default=str))
    pd.DataFrame(call_rows).to_csv(OUTPUT_DIR / "media_target_hits.csv", index=False)
    if policy_rows:
        pd.DataFrame(policy_rows).to_csv(OUTPUT_DIR / "media_policy_sims.csv", index=False)
    _write_report(payload, call_rows)
    print(
        f"  media targets hit {payload['target_hit_rate']} "
        f"({payload['n_targets_scored']}); fades {payload['fade_hit_rate']}"
    )
    return payload


def _n(v, nd=3):
    if v is None:
        return "—"
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "—"


def _write_report(payload: dict, call_rows: list[dict]) -> None:
    pooled = payload.get("policy_pooled_2011_2025_slot1") or {}
    lines = [
        "# Media draft hypothesis library",
        "",
        *manifest_markdown(payload.get("experiment_manifest")),
        payload.get("note") or "",
        "",
        "## Article-faithful calls (completed seasons only)",
        "",
        f"Target hit rate: {_n(payload.get('target_hit_rate'))} (n={payload.get('n_targets_scored')})",
        f"Fade hit rate: {_n(payload.get('fade_hit_rate'))} (n={payload.get('n_fades_scored')})",
        "",
        "Hit for a target = elite finish or beat ADP positional rank. "
        "Hit for a fade = collapsed (<8 GP or not elite) and did not beat a later replacement. "
        "2026 rows are frozen contemporaneous evidence with empty outcomes.",
        "",
        "## Strategy tags translated to 8-team slot-1 policies (2011–2025)",
        "",
        "Do not treat two years of named targets as analyst skill. These are 8-team full-PPR "
        "translations of tags, not 12-team half-PPR published rosters.",
        "",
        "| Policy | Starter EV | Title rate | Playoff rate | Mean elites |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in ("engine", "adp", "hero_rb", "zero_rb", "wait_qb", "elite_te", "wr_early"):
        b = pooled.get(k) or {}
        if not b:
            continue
        lines.append(
            f"| {k} | {_n(b.get('mean_starter_ev'), 1)} | {_n(b.get('title_rate'))} | "
            f"{_n(b.get('playoff_rate'))} | {_n(b.get('mean_elite'), 2)} |"
        )
    lines += [
        "",
        "A tag may enter production DraftScore only if it beats engine **and** ADP on title "
        "and opponent-robustness tests. This run does not change SLOT_FOLLOW.",
        "",
        f"Unmatched names: {', '.join(payload.get('unmatched') or []) or '(none)'}",
        "",
    ]
    path = REPORTS_DIR / "media_draft_backtest.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"  wrote {path}")
