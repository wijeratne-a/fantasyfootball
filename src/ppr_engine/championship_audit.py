"""Championship-probability audit: MC titles, opponents, ablations, regret, reports."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ppr_engine.archetypes import yprr_median_by_pos
from ppr_engine.experiment_manifest import championship_audit_manifest, manifest_markdown
from ppr_engine.championship import (
    bootstrap_mean_diff,
    evaluate_league_mc,
    evaluate_slot,
    get_playoff_format,
    wilson_interval,
)
from ppr_engine.config import (
    BACKTEST_SEASONS,
    CHAMPIONSHIP_SEED,
    LEAGUE_TEAMS,
    MC_DRAWS,
    MC_DRAWS_FAST,
    MC_OPPONENT_REPLICATES,
    PLAYOFF_FORMAT_NAME,
    profile_for_slot,
)
from ppr_engine.draft_backtest import _year_boards
from ppr_engine.draft_sim import board_to_players, simulate_snake
from ppr_engine.ingest import load_table
from ppr_engine.league import normalize_league, replacement_ranks
from ppr_engine.lineup_ev import replacement_ppg, team_bye_table
from ppr_engine.market import eligible_history
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.points import e_ppg_metrics
from ppr_engine.scoring_spec import assert_locked_scoring

OPPONENT_KINDS = ("adp_value", "human", "market", "adversarial")
KIND_SEED = {"adp": 1, "adp_value": 2, "human": 3, "market": 4, "adversarial": 5}

ABLATIONS = [
    ("wr2_before_rb3_off", {"wr2_before_rb3": ()}),
    ("wr2_before_rb3_r4_5", {"wr2_before_rb3": (4, 5)}),
    ("late_slack_20", {"late_slack_override": 20}),
    ("late_slack_12", {"late_slack_override": 12}),
    ("no_slot_profile", {"use_slot_profile": False}),
    ("rb_stack_off", {"rb_stack_penalty": 1.0}),
    ("wr_flex_off", {"wr_flex_boost": 1.0}),
    ("static_vorp", {"use_dynamic_vorp": False}),
]


def _rmse(pred: pd.Series, y: pd.Series) -> tuple[int, float | None, float | None]:
    m = pred.notna() & y.notna()
    if not m.any():
        return 0, None, None
    err = pred[m] - y[m]
    return int(m.sum()), float(np.sqrt((err ** 2).mean())), float(err.abs().mean())


def _cause(pick: dict) -> str:
    note = str(pick.get("need_note") or "")
    pos = str(pick.get("pos") or "")
    alt_pos = pick.get("greedy_alt_pos")
    rnd = int(pick.get("round") or 0)
    if pick.get("is_reach"):
        return "reach_rule"
    if "window ADP" in note and pick.get("adp") is not None and pick.get("greedy_alt_adp") is not None:
        try:
            if float(pick["adp"]) > float(pick["greedy_alt_adp"]) + 10:
                return "candidate_window"
        except (TypeError, ValueError):
            pass
    if pos == "QB" or (pos == "TE" and rnd <= 4):
        return "qb_te_timing"
    if alt_pos and pos != alt_pos:
        return "positional_allocation"
    if "need" in note or "WR" in note and "RB" in note:
        return "roster_rule"
    games = pick.get("games") or 0
    try:
        if float(games) < 8:
            return "health_event"
    except (TypeError, ValueError):
        pass
    return "irreducible_variance"


def _strip(sim: dict) -> dict:
    out = {k: v for k, v in sim.items() if k not in ("rosters", "picks")}
    return out


def _mc_for_slot(rosters: dict, slot: int, *, n_draws: int, seed: int, include_dst_k: bool = False) -> dict:
    all_mc = evaluate_league_mc(
        rosters,
        n_draws=n_draws,
        seed=seed,
        include_dst_k=include_dst_k,
        playoff_format=PLAYOFF_FORMAT_NAME,
    )
    return all_mc.get(int(slot)) or {}


def run_championship_audit(
    matrix: pd.DataFrame | None = None,
    preds: pd.DataFrame | None = None,
    *,
    n_teams: int = LEAGUE_TEAMS,
    n_draws: int = MC_DRAWS,
    n_draws_fast: int = MC_DRAWS_FAST,
    seed: int = CHAMPIONSHIP_SEED,
) -> dict:
    ensure_dirs()
    assert_locked_scoring(where="championship_audit")
    n_teams = normalize_league(n_teams)
    df = matrix if matrix is not None else load_table("feature_matrix")
    if preds is None:
        path = OUTPUT_DIR / "backtest_predictions.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run: uv run ppr-engine backtest")
        preds = pd.read_csv(path)
    hist = eligible_history(df)
    try:
        sched = load_table("schedules")
        byes = team_bye_table(sched)
    except FileNotFoundError:
        byes = pd.DataFrame()
    print("  building year boards", flush=True)
    boards = _year_boards(df, preds, hist, byes)
    ep_hold = pd.concat(boards.values(), ignore_index=True) if boards else pd.DataFrame()
    ep_metrics = e_ppg_metrics(ep_hold)
    ep_base = _e_ppg_baselines(ep_hold)

    fmt = get_playoff_format(PLAYOFF_FORMAT_NAME, n_teams)
    rng = np.random.default_rng(seed)
    print(
        f"  main engine vs ADP ({n_teams} slots × {len(boards)} years, {n_draws} MC draws, "
        f"format={fmt.get('name')})",
        flush=True,
    )
    main, regret_rows = _run_main(
        boards, hist, n_teams=n_teams, n_draws=n_draws, seed=seed, rng=rng
    )
    print("  DST/K sensitivity on frozen rosters", flush=True)
    dstk = _dstk_sensitivity(main["kept"], n_teams=n_teams, n_draws=n_draws_fast, seed=seed + 7)
    print("  opponent robustness", flush=True)
    opp = _opponent_robustness(
        boards, hist, main, n_teams=n_teams, n_draws=n_draws_fast, seed=seed + 11
    )
    print("  rule ablations", flush=True)
    ablations = _rule_ablations(
        boards, hist, main, n_teams=n_teams, n_draws=n_draws_fast, seed=seed + 19
    )

    slot_rows = _slot_table(main, n_teams=n_teams, rng=rng)
    summary_rows = _summary_table(main, slot_rows, fmt, n_draws, n_teams)
    opp_rows = _flatten_opp(opp)
    ablate_rows = _flatten_ablate(ablations, main)
    decision = _decisions(slot_rows, opp_rows)

    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "window": list(BACKTEST_SEASONS),
        "n_teams": n_teams,
        "n_draws": n_draws,
        "n_draws_fast": n_draws_fast,
        "seed": seed,
        "playoff_format": fmt,
        "replacement_ranks": replacement_ranks(n_teams),
        "method": (
            f"{n_teams}-team snake, 15 rounds, skill positions only. "
            f"Playoff format `{fmt.get('name')}`: {fmt.get('teams')} teams, "
            f"semifinal weeks {list(fmt.get('semifinal_weeks') or [])}, "
            f"championship weeks {list(fmt.get('championship_weeks') or [])}, "
            f"mode={fmt.get('mode')}. "
            f"Monte Carlo {n_draws} weekly draws: X=I*max(0, mu+eps) with position residual "
            "and games/17 play probability; realized season PPG is mu after rosters are fixed. "
            "Opponents default ADP-greedy; robustness uses softmax ADP-distance and an adversarial engine. "
            "Picker uses DraftScore + blended static/dynamic VORP. Spec A is frozen."
        ),
        "engine": main["engine_sum"],
        "adp": main["adp_sum"],
        "experiment_manifest": championship_audit_manifest(n_teams),
        "by_slot": main["by_slot"],
        "e_ppg": ep_metrics,
        "e_ppg_baselines": ep_base,
        "dst_k": dstk,
        "decisions": decision,
        "leakage": {
            "picker_uses_realized_ppg": False,
            "championship_uses_realized_after_roster": True,
            "weekly_injury_timing": False,
            "dst_k_in_lineup": False,
        },
    }

    _write_csvs(summary_rows, slot_rows, ablate_rows, regret_rows, opp_rows)
    json_path = OUTPUT_DIR / "championship_audit.json"
    slim = {k: v for k, v in payload.items() if k != "by_slot"}
    slim["by_slot"] = {
        s: {
            "engine": _jsonable(d["engine"]),
            "adp": _jsonable(d["adp"]),
        }
        for s, d in main["by_slot"].items()
    }
    json_path.write_text(json.dumps(slim, indent=2, default=str))
    write_championship_audit_md(payload, slot_rows, opp_rows, ablate_rows, regret_rows, decision)
    print(f"  wrote {json_path}")
    print(f"  wrote {REPORTS_DIR / 'championship_audit.md'}")
    e_t = main["engine_sum"].get("mean_p_title")
    a_t = main["adp_sum"].get("mean_p_title")
    print(f"  MC title P: engine {e_t} vs ADP {a_t}")
    return payload


def _jsonable(d: dict) -> dict:
    skip = {"picks", "rosters", "year_rows"}
    return {k: v for k, v in d.items() if k not in skip}


def _e_ppg_baselines(df: pd.DataFrame) -> dict:
    if df is None or df.empty or "ppg" not in df.columns:
        return {}
    g = pd.to_numeric(df.get("games"), errors="coerce")
    y = pd.to_numeric(df["ppg"], errors="coerce")
    m = g.ge(8) & y.notna()
    sub = df.loc[m].copy()
    yv = pd.to_numeric(sub["ppg"], errors="coerce")
    out = {}
    if "e_ppg" in sub.columns:
        n, rmse, mae = _rmse(pd.to_numeric(sub["e_ppg"], errors="coerce"), yv)
        out["e_ppg"] = {"n": n, "rmse": rmse, "mae": mae}
    if "prev_ppg" in sub.columns:
        n, rmse, mae = _rmse(pd.to_numeric(sub["prev_ppg"], errors="coerce"), yv)
        out["prev_ppg"] = {"n": n, "rmse": rmse, "mae": mae}
    pos_mean = sub.groupby("pos")["ppg"].transform("mean")
    n, rmse, mae = _rmse(pos_mean, yv)
    out["positional_mean"] = {"n": n, "rmse": rmse, "mae": mae}
    if "adp" in sub.columns:
        # ADP-implied: rank within pos, map to mean ppg of that rank in-sample (leaky, diagnostic only)
        r = sub.groupby("pos")["adp"].rank(method="average")
        # Use prev_ppg already; skip circular in-sample rank map.
        _ = r
    by_pos = {}
    if "e_ppg" in sub.columns:
        for pos, gpos in sub.groupby("pos"):
            n, rmse, mae = _rmse(pd.to_numeric(gpos["e_ppg"], errors="coerce"), pd.to_numeric(gpos["ppg"], errors="coerce"))
            by_pos[str(pos)] = {"n": n, "rmse": rmse, "mae": mae}
    out["by_pos"] = by_pos
    return out


def _run_main(boards, hist, *, n_teams, n_draws, seed, rng) -> tuple[dict, list[dict]]:
    hist_s = pd.to_numeric(hist["season"], errors="coerce") if hist is not None and not hist.empty else None
    eng_rows, adp_rows = [], []
    by_slot = {s: {"engine": [], "adp": []} for s in range(1, n_teams + 1)}
    kept = []
    regret = []
    for year, board in boards.items():
        med = yprr_median_by_pos(board)
        players = board_to_players(board)
        train = hist[hist_s < year] if hist_s is not None else board
        repl = replacement_ppg(train if train is not None and len(train) else board, n_teams)
        for slot in range(1, n_teams + 1):
            eng = simulate_snake(
                slot=slot,
                picker="engine",
                yprr_medians=med,
                players=players,
                n_teams=n_teams,
                repl=repl,
                opponent="adp",
                seed=seed,
            )
            adp = simulate_snake(
                slot=slot,
                picker="adp",
                yprr_medians=med,
                players=players,
                n_teams=n_teams,
                repl=repl,
                opponent="adp",
                seed=seed,
            )
            s_eng = seed + year * 17 + slot
            s_adp = seed + year * 17 + slot + 8000
            mc_e = _mc_for_slot(eng["rosters"], slot, n_draws=n_draws, seed=s_eng)
            mc_a = _mc_for_slot(adp["rosters"], slot, n_draws=n_draws, seed=s_adp)
            det_e = evaluate_slot(eng["rosters"], slot)
            det_a = evaluate_slot(adp["rosters"], slot)
            er = _strip(eng)
            ar = _strip(adp)
            er.update(mc_e)
            ar.update(mc_a)
            er["season"] = year
            ar["season"] = year
            er["det_won_title"] = det_e.get("won_title")
            ar["det_won_title"] = det_a.get("won_title")
            er["det_made_playoffs"] = det_e.get("made_playoffs")
            ar["det_made_playoffs"] = det_a.get("made_playoffs")
            eng_rows.append(er)
            adp_rows.append(ar)
            by_slot[slot]["engine"].append(er)
            by_slot[slot]["adp"].append(ar)
            kept.append({"season": year, "slot": slot, "engine_rosters": eng["rosters"], "adp_rosters": adp["rosters"]})
            lost = float(mc_e.get("p_title") or 0) + 1e-9 < float(mc_a.get("p_title") or 0)
            for p in eng.get("picks") or []:
                if p.get("name") == p.get("greedy_alt_name"):
                    continue
                regret.append(
                    {
                        "season": year,
                        "slot": slot,
                        "round": p.get("round"),
                        "overall_pick": p.get("overall_pick"),
                        "profile": eng.get("profile"),
                        "engine_player": p.get("name"),
                        "engine_pos": p.get("pos"),
                        "engine_adp": p.get("adp"),
                        "adp_player": p.get("greedy_alt_name"),
                        "adp_pos": p.get("greedy_alt_pos"),
                        "adp_adp": p.get("greedy_alt_adp"),
                        "is_reach": p.get("is_reach"),
                        "need_note": p.get("need_note"),
                        "p_market": p.get("p_market"),
                        "p_model": p.get("p_model"),
                        "health_factor": p.get("health_factor"),
                        "mispricing": p.get("mispricing"),
                        "e_ppg": p.get("e_ppg"),
                        "vorp": p.get("vorp"),
                        "vorp_static": p.get("vorp_static"),
                        "vorp_dyn": p.get("vorp_dyn"),
                        "draft_score": p.get("draft_score"),
                        "ppg": p.get("ppg"),
                        "games": p.get("games"),
                        "elite": p.get("elite"),
                        "roster_rb": p.get("roster_rb"),
                        "roster_wr": p.get("roster_wr"),
                        "roster_te": p.get("roster_te"),
                        "engine_p_title": mc_e.get("p_title"),
                        "adp_p_title": mc_a.get("p_title"),
                        "lost_title_ev": lost,
                        "root_cause": _cause(p),
                    }
                )
        print(f"    year {year} done", flush=True)
    slot_out = {}
    for slot, d in by_slot.items():
        slot_out[str(slot)] = {
            "engine": _sum_mc(d["engine"]),
            "adp": _sum_mc(d["adp"]),
            "year_rows": {"engine": d["engine"], "adp": d["adp"]},
        }
    return (
        {
            "engine_sum": _sum_mc(eng_rows),
            "adp_sum": _sum_mc(adp_rows),
            "by_slot": slot_out,
            "kept": kept,
            "eng_rows": eng_rows,
            "adp_rows": adp_rows,
        },
        regret,
    )


def _sum_mc(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    def m(key):
        xs = [r.get(key) for r in rows if r.get(key) is not None]
        return float(np.mean(xs)) if xs else None

    n = len(rows)
    p_title = m("p_title")
    p_po = m("p_playoff")
    lo, hi = wilson_interval((p_title or 0) * n, n) if p_title is not None else (None, None)
    plo, phi = wilson_interval((p_po or 0) * n, n) if p_po is not None else (None, None)
    return {
        "n": n,
        "mean_elite": m("n_elite"),
        "mean_league_winner": m("n_league_winner"),
        "mean_ppg_sum": m("ppg_sum_eligible"),
        "mean_starter_ev": m("starter_ev"),
        "mean_p_title": p_title,
        "mean_p_playoff": p_po,
        "mean_p_semifinal": m("p_semifinal"),
        "mean_p_title_given_playoff": m("p_title_given_playoff"),
        "mean_rs_win_pct": m("rs_win_pct"),
        "mean_median_standing": m("median_standing"),
        "mean_stand_p10": m("stand_p10"),
        "mean_stand_p50": m("stand_p50"),
        "mean_stand_p90": m("stand_p90"),
        "mean_p_top2_playoff_scoring": m("p_top2_playoff_scoring"),
        "p_title_wilson_lo": lo,
        "p_title_wilson_hi": hi,
        "p_playoff_wilson_lo": plo,
        "p_playoff_wilson_hi": phi,
        "det_title_rate": m("det_won_title") if any("det_won_title" in r for r in rows) else None,
        "det_playoff_rate": m("det_made_playoffs") if any("det_made_playoffs" in r for r in rows) else None,
    }


def _dstk_sensitivity(kept, *, n_teams, n_draws, seed):
    eng, adp = [], []
    for row in kept:
        mc_e = _mc_for_slot(
            row["engine_rosters"], row["slot"], n_draws=n_draws, seed=seed + row["season"] + row["slot"], include_dst_k=True
        )
        mc_a = _mc_for_slot(
            row["adp_rosters"], row["slot"], n_draws=n_draws, seed=seed + 900 + row["season"] + row["slot"], include_dst_k=True
        )
        eng.append(mc_e)
        adp.append(mc_a)
    return {"engine": _sum_mc(eng), "adp": _sum_mc(adp), "note": "Identical DST+K mean for every team; independent weekly noise only."}


def _opponent_robustness(boards, hist, main, *, n_teams, n_draws, seed):
    hist_s = pd.to_numeric(hist["season"], errors="coerce") if hist is not None and not hist.empty else None
    out = {
        "adp": {
            **{s: {"engine": d["engine"], "adp": d["adp"]} for s, d in main["by_slot"].items()},
            "overall": {"engine": main["engine_sum"], "adp": main["adp_sum"]},
        }
    }
    for kind in OPPONENT_KINDS:
        reps = 1 if kind in ("adp", "adversarial") else min(2, MC_OPPONENT_REPLICATES)
        print(f"    opponent={kind} reps={reps}", flush=True)
        by_slot = {s: {"engine": [], "adp": []} for s in range(1, n_teams + 1)}
        for year, board in boards.items():
            med = yprr_median_by_pos(board)
            players = board_to_players(board)
            train = hist[hist_s < year] if hist_s is not None else board
            repl = replacement_ppg(train if train is not None and len(train) else board, n_teams)
            for slot in range(1, n_teams + 1):
                for rep in range(reps):
                    s0 = seed + year * 31 + slot * 7 + rep * 13 + KIND_SEED.get(kind, 9) * 100
                    eng = simulate_snake(
                        slot=slot,
                        picker="engine",
                        yprr_medians=med,
                        players=players,
                        n_teams=n_teams,
                        repl=repl,
                        opponent=kind,
                        seed=s0,
                    )
                    adp = simulate_snake(
                        slot=slot,
                        picker="adp",
                        yprr_medians=med,
                        players=players,
                        n_teams=n_teams,
                        repl=repl,
                        opponent=kind,
                        seed=s0 + 1,
                    )
                    mc_e = _mc_for_slot(eng["rosters"], slot, n_draws=n_draws, seed=s0 + 3)
                    mc_a = _mc_for_slot(adp["rosters"], slot, n_draws=n_draws, seed=s0 + 4)
                    er, ar = _strip(eng), _strip(adp)
                    er.update(mc_e)
                    ar.update(mc_a)
                    er["season"] = year
                    ar["season"] = year
                    by_slot[slot]["engine"].append(er)
                    by_slot[slot]["adp"].append(ar)
        out[kind] = {
            str(s): {"engine": _sum_mc(d["engine"]), "adp": _sum_mc(d["adp"])}
            for s, d in by_slot.items()
        }
        e_all = [x for d in by_slot.values() for x in d["engine"]]
        a_all = [x for d in by_slot.values() for x in d["adp"]]
        out[kind]["overall"] = {"engine": _sum_mc(e_all), "adp": _sum_mc(a_all)}
    return out


def _rule_ablations(boards, hist, main, *, n_teams, n_draws, seed):
    hist_s = pd.to_numeric(hist["season"], errors="coerce") if hist is not None and not hist.empty else None
    out = {"shipped": {"engine": main["engine_sum"], "adp": main["adp_sum"]}}
    for name, rules in ABLATIONS:
        print(f"    ablation={name}", flush=True)
        rows = []
        by_slot = {s: [] for s in range(1, n_teams + 1)}
        for year, board in boards.items():
            med = yprr_median_by_pos(board)
            players = board_to_players(board)
            train = hist[hist_s < year] if hist_s is not None else board
            repl = replacement_ppg(train if train is not None and len(train) else board, n_teams)
            for slot in range(1, n_teams + 1):
                eng = simulate_snake(
                    slot=slot,
                    picker="engine",
                    yprr_medians=med,
                    players=players,
                    n_teams=n_teams,
                    repl=repl,
                    opponent="adp",
                    rules=rules,
                    seed=seed,
                )
                mc_e = _mc_for_slot(eng["rosters"], slot, n_draws=n_draws, seed=seed + year + slot)
                er = _strip(eng)
                er.update(mc_e)
                er["season"] = year
                rows.append(er)
                by_slot[slot].append(er)
        out[name] = {
            "engine": _sum_mc(rows),
            "adp": main["adp_sum"],
            "by_slot": {str(s): _sum_mc(v) for s, v in by_slot.items()},
        }
    return out


def _slot_table(main, *, n_teams, rng) -> list[dict]:
    rows = []
    for slot in range(1, n_teams + 1):
        d = main["by_slot"][str(slot)]
        e, a = d["engine"], d["adp"]
        ye = [r.get("p_title") or 0.0 for r in d["year_rows"]["engine"]]
        ya = [r.get("p_title") or 0.0 for r in d["year_rows"]["adp"]]
        diff, lo, hi = bootstrap_mean_diff(np.array(ye), np.array(ya), rng)
        ype = [r.get("p_playoff") or 0.0 for r in d["year_rows"]["engine"]]
        ypa = [r.get("p_playoff") or 0.0 for r in d["year_rows"]["adp"]]
        pdiff, plo, phi = bootstrap_mean_diff(np.array(ype), np.array(ypa), rng)
        prof = profile_for_slot(slot, n_teams)["name"]
        rows.append(
            {
                "slot": slot,
                "profile": prof,
                "n_years": e.get("n"),
                "engine_p_title": e.get("mean_p_title"),
                "adp_p_title": a.get("mean_p_title"),
                "delta_p_title": diff,
                "delta_p_title_lo": lo,
                "delta_p_title_hi": hi,
                "engine_p_title_lo": e.get("p_title_wilson_lo"),
                "engine_p_title_hi": e.get("p_title_wilson_hi"),
                "engine_p_playoff": e.get("mean_p_playoff"),
                "adp_p_playoff": a.get("mean_p_playoff"),
                "delta_p_playoff": pdiff,
                "delta_p_playoff_lo": plo,
                "delta_p_playoff_hi": phi,
                "engine_p_semifinal": e.get("mean_p_semifinal"),
                "adp_p_semifinal": a.get("mean_p_semifinal"),
                "engine_p_title_given_playoff": e.get("mean_p_title_given_playoff"),
                "adp_p_title_given_playoff": a.get("mean_p_title_given_playoff"),
                "engine_rs_win_pct": e.get("mean_rs_win_pct"),
                "adp_rs_win_pct": a.get("mean_rs_win_pct"),
                "engine_median_standing": e.get("mean_median_standing"),
                "adp_median_standing": a.get("mean_median_standing"),
                "engine_stand_p10": e.get("mean_stand_p10"),
                "engine_stand_p50": e.get("mean_stand_p50"),
                "engine_stand_p90": e.get("mean_stand_p90"),
                "engine_p_top2_playoff": e.get("mean_p_top2_playoff_scoring"),
                "adp_p_top2_playoff": a.get("mean_p_top2_playoff_scoring"),
                "engine_starter_ev": e.get("mean_starter_ev"),
                "adp_starter_ev": a.get("mean_starter_ev"),
                "engine_ppg_sum": e.get("mean_ppg_sum"),
                "adp_ppg_sum": a.get("mean_ppg_sum"),
                "engine_elites": e.get("mean_elite"),
                "adp_elites": a.get("mean_elite"),
                "engine_lw": e.get("mean_league_winner"),
                "adp_lw": a.get("mean_league_winner"),
                "engine_det_title": e.get("det_title_rate"),
                "adp_det_title": a.get("det_title_rate"),
            }
        )
    return rows


def _summary_table(main, slot_rows, fmt, n_draws, n_teams) -> list[dict]:
    e, a = main["engine_sum"], main["adp_sum"]
    ye = [r.get("p_title") or 0.0 for r in main["eng_rows"]]
    ya = [r.get("p_title") or 0.0 for r in main["adp_rows"]]
    rng = np.random.default_rng(CHAMPIONSHIP_SEED)
    # Block by year: 15 means of 8 slots.
    by_year_e, by_year_a = {}, {}
    for r in main["eng_rows"]:
        by_year_e.setdefault(r["season"], []).append(r.get("p_title") or 0.0)
    for r in main["adp_rows"]:
        by_year_a.setdefault(r["season"], []).append(r.get("p_title") or 0.0)
    years = sorted(by_year_e)
    me = np.array([np.mean(by_year_e[y]) for y in years])
    ma = np.array([np.mean(by_year_a[y]) for y in years])
    diff, lo, hi = bootstrap_mean_diff(me, ma, rng)
    _ = (ye, ya, slot_rows)
    return [
        {
            "scope": "overall",
            "n_teams": n_teams,
            "n_team_seasons": e.get("n"),
            "n_draws": n_draws,
            "playoff_format": fmt.get("name"),
            "engine_p_title": e.get("mean_p_title"),
            "adp_p_title": a.get("mean_p_title"),
            "delta_p_title": diff,
            "delta_p_title_lo": lo,
            "delta_p_title_hi": hi,
            "engine_p_playoff": e.get("mean_p_playoff"),
            "adp_p_playoff": a.get("mean_p_playoff"),
            "engine_p_semifinal": e.get("mean_p_semifinal"),
            "adp_p_semifinal": a.get("mean_p_semifinal"),
            "engine_rs_win_pct": e.get("mean_rs_win_pct"),
            "adp_rs_win_pct": a.get("mean_rs_win_pct"),
            "engine_starter_ev": e.get("mean_starter_ev"),
            "adp_starter_ev": a.get("mean_starter_ev"),
            "engine_ppg_sum": e.get("mean_ppg_sum"),
            "adp_ppg_sum": a.get("mean_ppg_sum"),
            "engine_elites": e.get("mean_elite"),
            "adp_elites": a.get("mean_elite"),
            "engine_lw": e.get("mean_league_winner"),
            "adp_lw": a.get("mean_league_winner"),
        }
    ]


def _flatten_opp(opp: dict) -> list[dict]:
    rows = []
    for kind, block in opp.items():
        overall = block.get("overall") or {}
        e, a = overall.get("engine") or {}, overall.get("adp") or {}
        rows.append(
            {
                "opponent": kind,
                "slot": 0,
                "engine_p_title": e.get("mean_p_title"),
                "adp_p_title": a.get("mean_p_title"),
                "delta_p_title": (e.get("mean_p_title") or 0) - (a.get("mean_p_title") or 0),
                "engine_p_playoff": e.get("mean_p_playoff"),
                "adp_p_playoff": a.get("mean_p_playoff"),
                "engine_rs_win_pct": e.get("mean_rs_win_pct"),
                "adp_rs_win_pct": a.get("mean_rs_win_pct"),
                "engine_starter_ev": e.get("mean_starter_ev"),
                "adp_starter_ev": a.get("mean_starter_ev"),
                "n": e.get("n"),
            }
        )
        for s, d in block.items():
            if s == "overall":
                continue
            e, a = d["engine"], d["adp"]
            rows.append(
                {
                    "opponent": kind,
                    "slot": int(s),
                    "engine_p_title": e.get("mean_p_title"),
                    "adp_p_title": a.get("mean_p_title"),
                    "delta_p_title": (e.get("mean_p_title") or 0) - (a.get("mean_p_title") or 0),
                    "engine_p_playoff": e.get("mean_p_playoff"),
                    "adp_p_playoff": a.get("mean_p_playoff"),
                    "engine_rs_win_pct": e.get("mean_rs_win_pct"),
                    "adp_rs_win_pct": a.get("mean_rs_win_pct"),
                    "engine_starter_ev": e.get("mean_starter_ev"),
                    "adp_starter_ev": a.get("mean_starter_ev"),
                    "n": e.get("n"),
                }
            )
    return rows


def _flatten_ablate(ablations: dict, main: dict) -> list[dict]:
    rows = []
    adp_t = (main["adp_sum"].get("mean_p_title") or 0)
    shipped_t = (main["engine_sum"].get("mean_p_title") or 0)
    for name, block in ablations.items():
        e = block.get("engine") or {}
        rows.append(
            {
                "rule": name,
                "slot": 0,
                "engine_p_title": e.get("mean_p_title"),
                "adp_p_title": adp_t,
                "delta_vs_adp": (e.get("mean_p_title") or 0) - adp_t,
                "delta_vs_shipped": (e.get("mean_p_title") or 0) - shipped_t,
                "engine_p_playoff": e.get("mean_p_playoff"),
                "engine_rs_win_pct": e.get("mean_rs_win_pct"),
                "engine_starter_ev": e.get("mean_starter_ev"),
                "n": e.get("n"),
            }
        )
        for s, es in (block.get("by_slot") or {}).items():
            rows.append(
                {
                    "rule": name,
                    "slot": int(s),
                    "engine_p_title": es.get("mean_p_title"),
                    "adp_p_title": None,
                    "delta_vs_adp": None,
                    "delta_vs_shipped": None,
                    "engine_p_playoff": es.get("mean_p_playoff"),
                    "engine_rs_win_pct": es.get("mean_rs_win_pct"),
                    "engine_starter_ev": es.get("mean_starter_ev"),
                    "n": es.get("n"),
                }
            )
    return rows


def _decisions(slot_rows: list[dict], opp_rows: list[dict]) -> dict:
    overall_opp = [r for r in opp_rows if r["slot"] == 0]
    only_beats_adp = True
    for r in overall_opp:
        if r["opponent"] == "adp":
            continue
        if (r.get("delta_p_title") or 0) > 0.01:
            only_beats_adp = False
            break
    out = {"label": "baseline-beating only" if only_beats_adp else "check slot table", "by_slot": {}}
    for r in slot_rows:
        slot = r["slot"]
        diff, lo, hi = r["delta_p_title"], r["delta_p_title_lo"], r["delta_p_title_hi"]
        po_d = r.get("delta_p_playoff") or 0
        if lo > 0:
            rec = "engine"
            why = f"year-block bootstrap ΔP(title) 95% CI ({lo:.3f}, {hi:.3f}) excludes 0"
        elif hi < 0:
            rec = "adp"
            why = f"year-block bootstrap ΔP(title) 95% CI ({lo:.3f}, {hi:.3f}) excludes 0 against the engine"
        elif diff >= 0.02 and po_d >= 0:
            rec = "engine"
            why = f"point ΔP(title)={diff:+.3f} and playoff Δ={po_d:+.3f} but CI includes 0; n=15 years"
        elif diff <= -0.02:
            rec = "adp"
            why = f"point ΔP(title)={diff:+.3f}; CI includes 0; n=15 years"
        else:
            rec = "hybrid"
            why = f"ΔP(title)={diff:+.3f} (CI {lo:.3f} to {hi:.3f}); evidence too thin to override ADP"
        out["by_slot"][str(slot)] = {"follow": rec, "reason": why, "uncertainty": "n=15 seasons; title is a tail event"}
    return out


def _write_csvs(summary, slots, ablations, regret, opp):
    pd.DataFrame(summary).to_csv(OUTPUT_DIR / "championship_backtest_summary.csv", index=False)
    pd.DataFrame(slots).to_csv(OUTPUT_DIR / "championship_slot_results.csv", index=False)
    pd.DataFrame(ablations).to_csv(OUTPUT_DIR / "championship_rule_ablations.csv", index=False)
    pd.DataFrame(regret).to_csv(OUTPUT_DIR / "championship_regret_log.csv", index=False)
    pd.DataFrame(opp).to_csv(OUTPUT_DIR / "championship_opponent_robustness.csv", index=False)


def _pct(x, d=1) -> str:
    if x is None:
        return "—"
    return f"{100.0 * float(x):.{d}f}%"


def _n(x, d=2, signed=False) -> str:
    if x is None:
        return "—"
    fmt = f"{{:{'+' if signed else ''}.{d}f}}"
    return fmt.format(float(x))


def write_championship_audit_md(payload, slot_rows, opp_rows, ablate_rows, regret_rows, decision):
    e, a = payload["engine"], payload["adp"]
    fmt = payload["playoff_format"]
    ep = payload.get("e_ppg") or {}
    epb = payload.get("e_ppg_baselines") or {}
    dst = payload.get("dst_k") or {}
    lost = [r for r in regret_rows if r.get("lost_title_ev")]
    turn_lost = [r for r in lost if int(r.get("slot") or 0) >= 6]
    causes = pd.Series([r["root_cause"] for r in lost]).value_counts().to_dict() if lost else {}
    turn_causes = pd.Series([r["root_cause"] for r in turn_lost]).value_counts().to_dict() if turn_lost else {}
    lines = [
        "# Championship-probability draft engine audit",
        "",
        f"*Generated {payload['generated_utc']} · seasons {payload['window'][0]}–{payload['window'][-1]} · "
        f"{payload['n_teams']}-team · {payload['n_draws']} MC draws · seed {payload['seed']}*",
        "",
        *manifest_markdown(payload.get("experiment_manifest")),
        "## Verdict",
        "",
    ]
    overall_delta = (e.get("mean_p_title") or 0) - (a.get("mean_p_title") or 0)
    if overall_delta > 0.01:
        lines.append(
            f"**Not a universal championship maximizer.** Overall MC P(title) is "
            f"{_pct(e.get('mean_p_title'))} vs ADP {_pct(a.get('mean_p_title'))} "
            f"(Δ {overall_delta:+.3f}) against ADP-greedy opponents only."
        )
    else:
        lines.append(
            f"**No — the engine does not raise championship probability overall.** "
            f"MC P(title) {_pct(e.get('mean_p_title'))} vs ADP {_pct(a.get('mean_p_title'))} "
            f"(Δ {overall_delta:+.3f}) vs ADP-greedy opponents. "
            f"A strategy that only (or does not even) beat deterministic ADP is **baseline-beating only**, "
            f"not championship-maximizing."
        )
    lines += [
        "",
        f"Playoff format used: `{fmt.get('name')}` ({fmt.get('mode')}, {fmt.get('teams')} teams, "
        f"SF weeks {list(fmt.get('semifinal_weeks') or [])}, champ weeks {list(fmt.get('championship_weeks') or [])}).",
        "",
        "### Follow recommendation by slot (ADP-greedy field)",
        "",
        "| Slot | Follow | ΔP(title) | 95% bootstrap CI | Reason |",
        "|---:|---|---:|---|---|",
    ]
    for r in slot_rows:
        d = decision["by_slot"][str(r["slot"])]
        lines.append(
            f"| {r['slot']} | **{d['follow']}** | {_n(r['delta_p_title'], 3, True)} | "
            f"[{_n(r['delta_p_title_lo'], 3)}, {_n(r['delta_p_title_hi'], 3)}] | {d['reason']} |"
        )
    lines += [
        "",
        "## Reproducibility",
        "",
        "```bash",
        "uv run ppr-engine championship-audit --league 8",
        "uv run ppr-engine apply-2026 --slot 1 --league 8",
        "```",
        "",
        f"- Seed: `{payload['seed']}` (`CHAMPIONSHIP_SEED`)",
        f"- MC draws (main): `{payload['n_draws']}`; fast (ablations/opponents): `{payload['n_draws_fast']}`",
        f"- Window: {payload['window'][0]}–{payload['window'][-1]} (15 holdout seasons)",
        "- Inputs: cached nflverse + FFC 8-team PPR ADP; `output/backtest_predictions.csv` (walk-forward spec A)",
        "- Artifacts: `output/championship_*.csv`, `output/championship_audit.json`, `reports/championship_audit.md`",
        "- Spec A is frozen and was not refit.",
        "",
        payload["method"],
        "",
        "## Objective alignment",
        "",
        "| Layer | What it maximizes | Championship? |",
        "|---|---|---|",
        "| Spec A `p_model` | Walk-forward P(elite \\| role) | No — frozen diagnostic |",
        "| `e_ppg` | Ridge E[PPG \\| eligible] | Small δ term only |",
        "| DraftScore | αP_market + β mispricing + γ bonus + δ z(e_ppg) | Heuristic |",
        "| `pick_objective` | DraftScore + blended static/dynamic VORP − bye cluster | Proxy |",
        "| This audit | Monte Carlo P(title) under configured playoff format | **Yes (evaluation only)** |",
        "",
        "The picker still does **not** maximize championship probability at pick time. "
        "This file evaluates the shipped heuristic under a title simulator.",
        "",
        "## Championship simulation validation",
        "",
        f"- H2H: circle-method 14 weeks, ties = 0.5, seed = wins then points-for (`championship.py`).",
        f"- Default title: **bracket** week-15 semis (1v4, 2v3; higher seed wins ties), "
        f"weeks 16–17 cumulative championship. Not max 15–17 among qualifiers.",
        "- Lineup: 1 QB / 2 RB / 2 WR / 1 TE / 2 FLEX (RB/WR/TE only). **No DST/K in the draft or base sim.**",
        "- Byes applied; missing bye → available every week.",
        "- Leakage: picker uses walk-forward `p_elite_a`, lagged features, `e_ppg` fit on earlier seasons. "
        "Realized PPG is used only after rosters are fixed, as weekly μ. Injury **week** timing is not modeled; "
        "P(play) = games/17 (ex-post volume).",
        "- Weekly noise: position residual σ in `WEEKLY_SIGMA`; not a fitted copula. Teammate correlation is **off**.",
        f"- n=15 years is small for a tail event. Wilson and year-block bootstrap CIs are wide. State that plainly.",
        "",
        "## Results — engine vs ADP (ADP-greedy opponents)",
        "",
        "| Picker | P(title) | P(playoff) | P(semifinal) | P(title\\|PO) | RS win% | Starter EV | Elites | LW |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Engine | {_pct(e.get('mean_p_title'))} | {_pct(e.get('mean_p_playoff'))} | {_pct(e.get('mean_p_semifinal'))} | "
        f"{_pct(e.get('mean_p_title_given_playoff'))} | {_pct(e.get('mean_rs_win_pct'))} | {_n(e.get('mean_starter_ev'), 1)} | "
        f"{_n(e.get('mean_elite'))} | {_n(e.get('mean_league_winner'))} |",
        f"| ADP | {_pct(a.get('mean_p_title'))} | {_pct(a.get('mean_p_playoff'))} | {_pct(a.get('mean_p_semifinal'))} | "
        f"{_pct(a.get('mean_p_title_given_playoff'))} | {_pct(a.get('mean_rs_win_pct'))} | {_n(a.get('mean_starter_ev'), 1)} | "
        f"{_n(a.get('mean_elite'))} | {_n(a.get('mean_league_winner'))} |",
        "",
        f"Year-block bootstrap ΔP(title) is in `output/championship_backtest_summary.csv`. "
        f"Elites / league-winners / total bench points are **diagnostics**, not the objective.",
        "",
        "### By draft slot",
        "",
        "| Slot | Profile | Eng P(title) | ADP P(title) | Δ | CI lo | CI hi | Eng P(PO) | ADP P(PO) | Eng RS% | ADP RS% | Eng EV | ADP EV |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in slot_rows:
        lines.append(
            f"| {r['slot']} | {r['profile']} | {_pct(r['engine_p_title'])} | {_pct(r['adp_p_title'])} | "
            f"{_n(r['delta_p_title'], 3, True)} | {_n(r['delta_p_title_lo'], 3)} | {_n(r['delta_p_title_hi'], 3)} | "
            f"{_pct(r['engine_p_playoff'])} | {_pct(r['adp_p_playoff'])} | {_pct(r['engine_rs_win_pct'])} | "
            f"{_pct(r['adp_rs_win_pct'])} | {_n(r['engine_starter_ev'], 1)} | {_n(r['adp_starter_ev'], 1)} |"
        )
    lines += [
        "",
        "Standing percentiles (engine, 1 = first): see `stand_p10/p50/p90` on the slot CSV. "
        "P(top-2 playoff-week scoring) is among all eight teams in configured playoff weeks.",
        "",
        "## Opponent robustness",
        "",
        "If the edge exists only vs deterministic ADP-greedy, it is **not** a real-world championship edge.",
        "",
        "| Opponent | Eng P(title) | ADP P(title) | Δ | Eng P(PO) | ADP P(PO) | n |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in opp_rows:
        if r["slot"] != 0:
            continue
        lines.append(
            f"| {r['opponent']} | {_pct(r['engine_p_title'])} | {_pct(r['adp_p_title'])} | "
            f"{_n(r['delta_p_title'], 3, True)} | {_pct(r['engine_p_playoff'])} | {_pct(r['adp_p_playoff'])} | {r.get('n')} |"
        )
    de = dst.get("engine") or {}
    da = dst.get("adp") or {}
    lines += [
        "",
        "## DST/K sensitivity (same mean streamer + independent noise)",
        "",
        dst.get("note") or "",
        "",
        f"With DST+K noise: engine P(title) {_pct(de.get('mean_p_title'))} vs ADP {_pct(da.get('mean_p_title'))}. "
        "DST/K are **not** in DraftScore.",
        "",
        "## Rule ablations (ADP-greedy field)",
        "",
        "| Rule | Eng P(title) | Δ vs shipped | Δ vs ADP | P(PO) | RS win% | Starter EV |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ablate_rows:
        if r["slot"] != 0:
            continue
        lines.append(
            f"| {r['rule']} | {_pct(r['engine_p_title'])} | {_n(r['delta_vs_shipped'], 3, True)} | "
            f"{_n(r['delta_vs_adp'], 3, True)} | {_pct(r['engine_p_playoff'])} | {_pct(r['engine_rs_win_pct'])} | "
            f"{_n(r['engine_starter_ev'], 1)} |"
        )
    lines += [
        "",
        "## Turn-slot regret (slots 6–8, picks that differed from ADP-greedy while that slot lost on P(title))",
        "",
        f"Differing picks logged: {len(regret_rows)}. Among seasons where engine P(title) < ADP: {len(lost)} pick-rows. "
        f"Slots 6–8 subset: {len(turn_lost)}.",
        "",
        "Root-cause counts (title-losing team-seasons, all slots): "
        + (", ".join(f"{k}={v}" for k, v in causes.items()) if causes else "none"),
        "",
        "Slots 6–8: "
        + (", ".join(f"{k}={v}" for k, v in turn_causes.items()) if turn_causes else "none"),
        "",
        "Do not retune global α/β/γ from this table alone. Full pick log: `output/championship_regret_log.csv`.",
        "",
        "## Expected-points audit",
        "",
        f"Holdout e_ppg RMSE {_n(ep.get('rmse'))} / MAE {_n(ep.get('mae'))} (n={ep.get('n')}).",
        "",
    ]
    if epb:
        lines.append("| Predictor | n | RMSE | MAE |")
        lines.append("|---|---:|---:|---:|")
        for name, d in epb.items():
            if name == "by_pos" or not isinstance(d, dict) or "rmse" not in d:
                continue
            lines.append(f"| {name} | {d.get('n')} | {_n(d.get('rmse'))} | {_n(d.get('mae'))} |")
        if epb.get("by_pos"):
            lines += ["", "e_ppg by position:"]
            for pos, d in epb["by_pos"].items():
                lines.append(f"- {pos}: RMSE {_n(d.get('rmse'))} (n={d.get('n')})")
    lines += [
        "",
        "Keep e_ppg as a **small δ** until RMSE and championship P both improve out of sample. "
        "Do not put e_ppg in VORP; a prior experiment cut starter EV. Dynamic VORP uses last-year PPG × health vs next-pick leftover.",
        "",
        "## Top prioritized changes (≤5)",
        "",
        "1. **Slot-4 and turn-slot regret-driven picker fixes** — only after this log, not another global weight grid.",
        "2. **Keep opponent mix in the default eval** — do not ship a strategy that only beats ADP-greedy.",
        "3. **Do not raise δ(e_ppg)** until it beats `prev_ppg` RMSE *and* raises P(title).",
        "4. **Leave spec A frozen** unless regret shows P(elite) misfires as the loss source.",
        "5. **DST/K remain a weekly module** — sensitivity noise did not justify putting them in DraftScore.",
        "",
        "## Do not change",
        "",
        "- Spec A features / 0.75 short-sample haircut / no `prev_ppg` in the logit.",
        "- TradeValue and weekly coverage in primary DraftScore.",
        "- Using same-K top-N vs ADP as the objective.",
        "",
        "## Direct decision",
        "",
    ]
    for r in slot_rows:
        d = decision["by_slot"][str(r["slot"])]
        lines.append(
            f"- **Slot {r['slot']}:** follow **{d['follow']}**. {d['reason']}. {d['uncertainty']}."
        )
    lines += [
        "",
        "Vs non-ADP opponents: see the robustness table. If ΔP(title) is ≤0 except vs `adp`, "
        "do **not** claim the queue is championship-maximizing in a human room.",
        "",
    ]
    path = REPORTS_DIR / "championship_audit.md"
    path.write_text("\n".join(lines) + "\n")
