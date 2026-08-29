"""Time-valid as-of overlay backtest. Gates production DraftScore use."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ppr_engine.archetypes import yprr_median_by_pos
from ppr_engine.config import APPLY_SEASON, LEAGUE_TEAMS, OVERLAY_ASOF_MD, OVERLAY_BACKTEST_SEASONS
from ppr_engine.experiment_manifest import make_manifest, manifest_markdown
from ppr_engine.draft_backtest import _year_boards
from ppr_engine.draft_score import rescore_with_health
from ppr_engine.draft_sim import board_to_players, simulate_snake
from ppr_engine.ingest import load_table
from ppr_engine.lineup_ev import replacement_ppg, team_bye_table
from ppr_engine.live_status import (
    apply_live_status,
    official_rows_from_injuries,
    write_overlay_gate,
)
from ppr_engine.market import eligible_history
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.scoring_spec import assert_locked_scoring


POLICIES = ("none", "official", "high_confidence", "full")


def _asof(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, 23, 59, tzinfo=timezone.utc)


def week1_close_asof(injuries: pd.DataFrame, year: int) -> datetime | None:
    """Last published week-1 report date. Time-valid for kickoff-weekend availability."""
    if injuries is None or injuries.empty:
        return None
    df = injuries[pd.to_numeric(injuries.get("season"), errors="coerce") == year]
    if df.empty or "date_modified" not in df.columns:
        return None
    wk = pd.to_numeric(df.get("week"), errors="coerce")
    df = df[wk.eq(1)]
    dt = pd.to_datetime(df.get("date_modified"), utc=True, errors="coerce").dropna()
    if dt.empty:
        return None
    return dt.max().to_pydatetime()


def _pred_games(board: pd.DataFrame) -> pd.Series:
    eg = pd.to_numeric(board.get("e_games"), errors="coerce")
    hist = pd.to_numeric(board.get("health_factor"), errors="coerce").fillna(1.0)
    live = pd.to_numeric(board.get("score_health_factor"), errors="coerce").fillna(hist)
    role = pd.to_numeric(board.get("live_role_mult"), errors="coerce").fillna(1.0)
    return eg.fillna(14.0) * (live / hist.replace(0, np.nan)).fillna(1.0) * role


def _player_metrics(board: pd.DataFrame) -> dict:
    games = pd.to_numeric(board.get("games"), errors="coerce")
    ppg = pd.to_numeric(board.get("ppg"), errors="coerce")
    pred_g = _pred_games(board)
    pred_pts = pred_g * pd.to_numeric(board.get("prev_ppg"), errors="coerce").fillna(ppg)
    actual_pts = games.fillna(0) * ppg.fillna(0)
    mask = games.notna()
    mae_g = float(np.nanmean(np.abs(pred_g[mask] - games[mask]))) if mask.any() else None
    mae_pts = float(np.nanmean(np.abs(pred_pts[mask] - actual_pts[mask]))) if mask.any() else None
    hist = pd.to_numeric(board.get("health_factor"), errors="coerce").fillna(1.0)
    live = pd.to_numeric(board.get("score_health_factor"), errors="coerce").fillna(hist)
    discounted = live < (hist - 0.05)
    elite = board.get("elite", pd.Series(False, index=board.index)).fillna(False).astype(bool)
    n_disc = int(discounted.sum())
    harmful = int((discounted & games.ge(12) & elite).sum())
    useful = int((discounted & games.lt(8)).sum())
    return {
        "n": int(mask.sum()),
        "n_discounted": n_disc,
        "games_mae": mae_g,
        "points_mae": mae_pts,
        "harmful_fades": harmful,
        "useful_fades": useful,
        "harmful_fade_rate": (harmful / n_disc) if n_disc else 0.0,
        "useful_fade_rate": (useful / n_disc) if n_disc else 0.0,
    }


def _apply_policy(board: pd.DataFrame, injuries: pd.DataFrame, year: int, as_of: datetime, policy: str) -> pd.DataFrame:
    b = board.copy()
    if policy == "none":
        b["score_health_factor"] = pd.to_numeric(b.get("health_factor"), errors="coerce").fillna(1.0)
        b["live_availability_mult"] = b["score_health_factor"]
        b["live_role_mult"] = 1.0
        b["live_overlay_production"] = False
        return b
    pol = "official" if policy == "official" else ("high_confidence" if policy == "high_confidence" else "full")
    inj = injuries[pd.to_numeric(injuries.get("season"), errors="coerce") == year] if injuries is not None else pd.DataFrame()
    # Official-only: drop questionable. high_confidence: out/doubtful/pup/ir. full: include questionable.
    out = apply_live_status(
        b,
        overrides=pd.DataFrame(),
        injuries_current=inj,
        season=year,
        as_of=as_of,
        policy=pol,
        production=True,
    )
    if policy == "official" and "live_status" in out.columns:
        weak = out["live_status"].astype(str).str.lower().eq("questionable")
        hist = pd.to_numeric(out["health_factor"], errors="coerce").fillna(1.0)
        out.loc[weak, "score_health_factor"] = hist[weak]
        out.loc[weak, "live_availability_mult"] = hist[weak]
    return rescore_with_health(out, n_teams=LEAGUE_TEAMS, health_col="score_health_factor")


def run_overlay_backtest(*, n_teams: int = LEAGUE_TEAMS, draft_eval: bool = True) -> dict:
    ensure_dirs()
    assert_locked_scoring(where="overlay_backtest")
    try:
        injuries = load_table("injuries")
    except FileNotFoundError:
        injuries = pd.DataFrame()
    try:
        matrix = load_table("feature_matrix")
    except FileNotFoundError:
        matrix = pd.DataFrame()
    preds = None
    try:
        preds = pd.read_csv(OUTPUT_DIR / "backtest_predictions.csv")
    except OSError:
        preds = None
    boards = {}
    if not matrix.empty and preds is not None:
        hist = eligible_history(matrix)
        try:
            byes = team_bye_table(load_table("schedules"))
        except FileNotFoundError:
            byes = pd.DataFrame()
        boards = _year_boards(matrix, preds, hist, byes)

    snapshots = []
    for year in OVERLAY_BACKTEST_SEASONS:
        for m, d in OVERLAY_ASOF_MD:
            snapshots.append((year, f"{year}-{m:02d}-{d:02d}", _asof(year, m, d), "calendar"))
        w1 = week1_close_asof(injuries, year)
        if w1 is not None:
            snapshots.append((year, w1.date().isoformat(), w1, "week1_close"))

    player_rows = []
    for year, label, as_of, kind in snapshots:
        board = boards.get(int(year))
        if board is None or board.empty:
            continue
        n_official = len(
            official_rows_from_injuries(injuries, season=year, as_of=as_of, week_max=1)
        )
        for pol in POLICIES:
            adj = _apply_policy(board, injuries, year, as_of, pol)
            met = _player_metrics(adj)
            met.update({"season": year, "as_of": label, "snapshot_kind": kind, "policy": pol, "n_official_rows": n_official})
            player_rows.append(met)

    # Draft eval: week1_open only, slot-1 engine vs ADP, to keep runtime bounded.
    draft_rows = []
    if draft_eval and boards:
        w1_snaps = [s for s in snapshots if s[3] == "week1_close"]
        for year, label, as_of, kind in w1_snaps:
            board = boards.get(int(year))
            if board is None:
                continue
            for pol in POLICIES:
                adj = _apply_policy(board, injuries, year, as_of, pol)
                players = board_to_players(adj)
                med = yprr_median_by_pos(adj)
                hist_s = pd.to_numeric(matrix.get("season"), errors="coerce") if not matrix.empty else None
                train = matrix[hist_s < year] if hist_s is not None else adj
                repl = replacement_ppg(train if train is not None and len(train) else adj, n_teams)
                eng = simulate_snake(
                    slot=1, picker="engine", players=players, yprr_medians=med, n_teams=n_teams, repl=repl
                )
                adp = simulate_snake(
                    slot=1, picker="adp", players=players, yprr_medians=med, n_teams=n_teams, repl=repl
                )
                draft_rows.append(
                    {
                        "season": year,
                        "as_of": label,
                        "policy": pol,
                        "engine_starter_ev": eng.get("starter_ev"),
                        "adp_starter_ev": adp.get("starter_ev"),
                        "engine_title_rate": 1.0 if eng.get("won_title") else 0.0,
                        "adp_title_rate": 1.0 if adp.get("won_title") else 0.0,
                        "engine_playoff_rate": 1.0 if eng.get("made_playoffs") else 0.0,
                    }
                )

    def _mean(rows, key, pred=None):
        xs = [r[key] for r in rows if r.get(key) is not None and (pred is None or pred(r))]
        return float(np.mean(xs)) if xs else None

    pooled = {}
    for pol in POLICIES:
        sub = [r for r in player_rows if r["policy"] == pol and r["snapshot_kind"] == "week1_close"]
        dsub = [r for r in draft_rows if r["policy"] == pol]
        pooled[pol] = {
            "games_mae": _mean(sub, "games_mae"),
            "points_mae": _mean(sub, "points_mae"),
            "harmful_fade_rate": _mean(sub, "harmful_fade_rate"),
            "useful_fade_rate": _mean(sub, "useful_fade_rate"),
            "n_discounted": int(sum(r.get("n_discounted") or 0 for r in sub)),
            "engine_starter_ev": _mean(dsub, "engine_starter_ev"),
            "engine_title_rate": _mean(dsub, "engine_title_rate"),
        }

    none = pooled.get("none") or {}
    official = pooled.get("official") or {}
    high = pooled.get("high_confidence") or {}
    passed = False
    winner = "off"
    reason = "no-overlay remains default"
    # Gate: official or high_confidence must beat none on games MAE or starter EV/title,
    # without a large harmful-fade rate.
    def _better(a, b, key, lower=True):
        va, vb = (a or {}).get(key), (b or {}).get(key)
        if va is None or vb is None:
            return False
        return va < vb if lower else va > vb

    cand = None
    for name, block in (("official", official), ("high_confidence", high)):
        harm = float(block.get("harmful_fade_rate") or 0)
        if harm > 0.40 and (block.get("n_discounted") or 0) >= 8:
            continue
        beat_mae = _better(block, none, "games_mae", True)
        beat_ev = _better(block, none, "engine_starter_ev", False)
        beat_title = _better(block, none, "engine_title_rate", False)
        if beat_mae or beat_ev or beat_title:
            cand = name
            passed = True
            winner = name
            reason = f"{name} beat no-overlay on MAE/EV/title; harmful_fade_rate={harm:.3f}"
            break
    if not passed:
        reason = (
            f"no overlay policy beat no-overlay without high harmful fades "
            f"(official games_mae={official.get('games_mae')} vs none={none.get('games_mae')})"
        )

    gate = {
        "production": passed,
        "policy": winner if passed else "off",
        "passed": passed,
        "reason": reason,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "apply_season": APPLY_SEASON,
        "pooled": pooled,
    }
    write_overlay_gate(gate)

    payload = {
        "gate": gate,
        "experiment_manifest": make_manifest(
            artifact="overlay_backtest",
            league_size=n_teams,
            slots_evaluated=[1],
            target_slot=1,
            seasons=list(OVERLAY_BACKTEST_SEASONS),
            opponent_population="adp_greedy",
            draft_picker="engine_shipped",
            weekly_outcome_mode="realized",
            replacement_ppg_source="leave_one_year_hist",
            metric_definition="title_rate",
            tested_variable="injury_overlay_policy",
            production=False,
            extra={"snapshot_kind": "week1_close", "calendar_asof": "Aug15/Aug25/Sep1 empty in nflverse"},
        ),
        "player_rows": player_rows,
        "draft_rows": draft_rows,
        "note": (
            "nflverse weekly reports have no August dates; 08-15/08-25/09-01 snapshots are "
            "usually empty. week1_close (last published week-1 report) is the informative time-valid test."
        ),
    }
    (OUTPUT_DIR / "overlay_backtest.json").write_text(json.dumps(payload, indent=2, default=str))
    pd.DataFrame(player_rows).to_csv(OUTPUT_DIR / "overlay_backtest_players.csv", index=False)
    if draft_rows:
        pd.DataFrame(draft_rows).to_csv(OUTPUT_DIR / "overlay_backtest_draft.csv", index=False)
    _write_report(payload)
    print(f"  overlay gate production={passed} policy={gate['policy']} ({reason})")
    return payload


def _n(v, nd=3):
    if v is None:
        return "—"
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "—"


def _write_report(payload: dict) -> None:
    gate = payload.get("gate") or {}
    pooled = gate.get("pooled") or {}
    lines = [
        "# Overlay backtest (as-of availability)",
        "",
        "Time-valid test of live injury overlays. Spec A is frozen. "
        "Production DraftScore uses the overlay only if this gate passes.",
        "",
        *manifest_markdown(payload.get("experiment_manifest")),
        f"**Gate:** production=`{gate.get('production')}` policy=`{gate.get('policy')}`",
        "",
        gate.get("reason") or "",
        "",
        payload.get("note") or "",
        "",
        "## week1_close pooled (2018–2025)",
        "",
        "| Policy | Games MAE | Points MAE | Harmful fade rate | Useful fade rate | Engine starter EV | Engine title |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pol in POLICIES:
        b = pooled.get(pol) or {}
        lines.append(
            f"| {pol} | {_n(b.get('games_mae'))} | {_n(b.get('points_mae'))} | "
            f"{_n(b.get('harmful_fade_rate'))} | {_n(b.get('useful_fade_rate'))} | "
            f"{_n(b.get('engine_starter_ev'), 1)} | {_n(b.get('engine_title_rate'))} |"
        )
    lines += [
        "",
        "Harmful fade = discounted player who still played ≥12 games and finished elite. "
        "Useful fade = discounted player who played <8 games.",
        "",
        "Full curated rumor rows are research-only unless this gate names `full`.",
        "",
    ]
    path = REPORTS_DIR / "overlay_backtest.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"  wrote {path}")
