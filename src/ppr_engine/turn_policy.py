"""Slot 4/6/7/8 Rounds 1–6 policy grid on Monte Carlo P(title) vs ADP."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ppr_engine.archetypes import yprr_median_by_pos
from ppr_engine.championship import bootstrap_mean_diff, evaluate_league_mc
from ppr_engine.config import (
    CHAMPIONSHIP_SEED,
    LEAGUE_TEAMS,
    MC_DRAWS_FAST,
    PLAYOFF_FORMAT_NAME,
    TURN_POLICY_SLOTS,
    profile_for_slot,
)
from ppr_engine.draft_backtest import _year_boards
from ppr_engine.draft_sim import board_to_players, simulate_snake
from ppr_engine.ingest import load_table
from ppr_engine.league import normalize_league
from ppr_engine.lineup_ev import replacement_ppg, team_bye_table
from ppr_engine.market import eligible_history
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.scoring_spec import assert_locked_scoring

POLICIES: list[dict] = [
    {"name": "shipped", "rules": {}},
    {"name": "rb_rb", "rules": {"r1_6_open": "rb_rb"}},
    {"name": "wr_wr", "rules": {"r1_6_open": "wr_wr"}},
    {"name": "rb_wr", "rules": {"r1_6_open": "rb_wr"}},
    {"name": "wr_rb", "rules": {"r1_6_open": "wr_rb"}},
    {"name": "te_block", "rules": {"te_early": "block"}},
    {"name": "te_force", "rules": {"te_early": "force"}},
    {"name": "wr3_before_qb", "rules": {"wr3_before_qb": True}},
    {
        "name": "tight_window",
        "rules": {
            "early_slack_override": 4,
            "mid_slack_override": 8,
            "allow_reaches": False,
        },
    },
    {
        "name": "chalk_window",
        "rules": {
            "early_slack_override": 6,
            "mid_slack_override": 8,
            "allow_reaches": False,
        },
    },
    {
        "name": "rb_rb_te_block_tight",
        "rules": {
            "r1_6_open": "rb_rb",
            "te_early": "block",
            "early_slack_override": 4,
            "mid_slack_override": 8,
            "allow_reaches": False,
        },
    },
    {
        "name": "wr_wr_wr3qb_tight",
        "rules": {
            "r1_6_open": "wr_wr",
            "wr3_before_qb": True,
            "early_slack_override": 4,
            "mid_slack_override": 8,
            "allow_reaches": False,
        },
    },
    {
        "name": "rb_wr_te_block_chalk",
        "rules": {
            "r1_6_open": "rb_wr",
            "te_early": "block",
            "early_slack_override": 6,
            "mid_slack_override": 8,
            "allow_reaches": False,
        },
    },
    {
        "name": "wr_rb_te_force",
        "rules": {"r1_6_open": "wr_rb", "te_early": "force"},
    },
    {
        "name": "hero_rb_wr3",
        "rules": {"r1_6_open": "rb_rb", "wr3_before_qb": True},
    },
]


def run_turn_policy_grid(
    *,
    n_teams: int = LEAGUE_TEAMS,
    n_draws: int = MC_DRAWS_FAST,
    seed: int = CHAMPIONSHIP_SEED,
    slots: tuple[int, ...] = TURN_POLICY_SLOTS,
) -> dict:
    ensure_dirs()
    assert_locked_scoring(where="turn_policy_grid")
    n_teams = normalize_league(n_teams)
    slots = tuple(int(s) for s in slots if 1 <= int(s) <= n_teams)
    df = load_table("feature_matrix")
    preds = pd.read_csv(OUTPUT_DIR / "backtest_predictions.csv")
    hist = eligible_history(df)
    try:
        byes = team_bye_table(load_table("schedules"))
    except FileNotFoundError:
        byes = pd.DataFrame()
    print("  building year boards", flush=True)
    boards = _year_boards(df, preds, hist, byes)
    hist_s = pd.to_numeric(hist["season"], errors="coerce") if hist is not None and not hist.empty else None
    rng = np.random.default_rng(seed)

    adp_by = {s: [] for s in slots}
    print(f"  ADP baseline slots {slots}", flush=True)
    for year, board in boards.items():
        med = yprr_median_by_pos(board)
        players = board_to_players(board)
        train = hist[hist_s < year] if hist_s is not None else board
        repl = replacement_ppg(train if train is not None and len(train) else board, n_teams)
        for slot in slots:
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
            mc = evaluate_league_mc(
                adp["rosters"],
                n_draws=n_draws,
                seed=seed + year * 17 + slot,
                playoff_format=PLAYOFF_FORMAT_NAME,
            ).get(slot) or {}
            adp_by[slot].append(
                {
                    "season": year,
                    "p_title": float(mc.get("p_title") or 0.0),
                    "p_playoff": float(mc.get("p_playoff") or 0.0),
                    "rs_win_pct": float(mc.get("rs_win_pct") or 0.0),
                    "starter_ev": float(adp.get("starter_ev") or 0.0),
                }
            )

    rows = []
    year_p = {}  # (slot, policy) -> list of p_title aligned with years
    for pol in POLICIES:
        print(f"  policy {pol['name']}", flush=True)
        for slot in slots:
            year_p[(slot, pol["name"])] = []
            for year, board in boards.items():
                med = yprr_median_by_pos(board)
                players = board_to_players(board)
                train = hist[hist_s < year] if hist_s is not None else board
                repl = replacement_ppg(train if train is not None and len(train) else board, n_teams)
                # Ignore shipped SLOT_R16_POLICY during the search.
                profile = profile_for_slot(slot, n_teams)
                profile = dict(profile)
                profile["r16"] = {}
                eng = simulate_snake(
                    slot=slot,
                    picker="engine",
                    yprr_medians=med,
                    players=players,
                    n_teams=n_teams,
                    repl=repl,
                    opponent="adp",
                    rules=dict(pol["rules"]),
                    profile=profile,
                    seed=seed,
                )
                mc = evaluate_league_mc(
                    eng["rosters"],
                    n_draws=n_draws,
                    seed=seed + 4000 + year * 17 + slot,
                    playoff_format=PLAYOFF_FORMAT_NAME,
                ).get(slot) or {}
                rec = {
                    "season": year,
                    "p_title": float(mc.get("p_title") or 0.0),
                    "p_playoff": float(mc.get("p_playoff") or 0.0),
                    "rs_win_pct": float(mc.get("rs_win_pct") or 0.0),
                    "starter_ev": float(eng.get("starter_ev") or 0.0),
                }
                year_p[(slot, pol["name"])].append(rec)

    for pol in POLICIES:
        for slot in slots:
            ys = year_p[(slot, pol["name"])]
            ads = adp_by[slot]
            e_t = np.array([r["p_title"] for r in ys], dtype=float)
            a_t = np.array([r["p_title"] for r in ads], dtype=float)
            e_p = np.array([r["p_playoff"] for r in ys], dtype=float)
            a_p = np.array([r["p_playoff"] for r in ads], dtype=float)
            d_t, lo, hi = bootstrap_mean_diff(e_t, a_t, rng)
            d_p, plo, phi = bootstrap_mean_diff(e_p, a_p, rng)
            shipped = year_p[(slot, "shipped")]
            s_t = np.array([r["p_title"] for r in shipped], dtype=float)
            d_s, slo, shi = bootstrap_mean_diff(e_t, s_t, rng)
            rows.append(
                {
                    "slot": slot,
                    "policy": pol["name"],
                    "n_years": len(ys),
                    "n_draws": n_draws,
                    "engine_p_title": float(e_t.mean()),
                    "adp_p_title": float(a_t.mean()),
                    "delta_vs_adp": d_t,
                    "delta_vs_adp_lo": lo,
                    "delta_vs_adp_hi": hi,
                    "delta_vs_shipped": d_s,
                    "delta_vs_shipped_lo": slo,
                    "delta_vs_shipped_hi": shi,
                    "engine_p_playoff": float(e_p.mean()),
                    "adp_p_playoff": float(a_p.mean()),
                    "delta_playoff_vs_adp": d_p,
                    "delta_playoff_lo": plo,
                    "delta_playoff_hi": phi,
                    "engine_rs_win_pct": float(np.mean([r["rs_win_pct"] for r in ys])),
                    "adp_rs_win_pct": float(np.mean([r["rs_win_pct"] for r in ads])),
                    "engine_starter_ev": float(np.mean([r["starter_ev"] for r in ys])),
                    "adp_starter_ev": float(np.mean([r["starter_ev"] for r in ads])),
                    "beats_adp_point": bool(d_t > 0),
                    "beats_shipped_point": bool(d_s > 0),
                    "ci_excludes_zero_vs_adp": bool(lo > 0),
                    "rules": json.dumps(pol["rules"], sort_keys=True),
                }
            )

    df_out = pd.DataFrame(rows)
    shipped_map = {}
    for slot in slots:
        recs = [r for r in rows if r["slot"] == slot]
        shipped = next(r for r in recs if r["policy"] == "shipped")
        shipped_map[slot] = shipped
        # Ship only if it beats ADP on the point estimate AND is at least as
        # good as shipped. CI-excluding-zero is noted but not required (n=15).
        ranked = sorted(recs, key=lambda r: (r["delta_vs_adp"], r["delta_vs_shipped"]), reverse=True)
        best = ranked[0]
        ship = (
            best["policy"] != "shipped"
            and best["delta_vs_adp"] > 0.005
            and best["delta_vs_shipped"] > 0.0
            and best["engine_p_title"] > shipped["adp_p_title"]
        )
        for r in recs:
            r["recommended"] = bool(ship and r["policy"] == best["policy"])
            r["best_on_slot"] = r["policy"] == best["policy"]

    df_out = pd.DataFrame(rows)
    csv_path = OUTPUT_DIR / "turn_policy_grid.csv"
    df_out.to_csv(csv_path, index=False)

    decisions = {}
    ship_payload = {}
    for slot in slots:
        recs = [r for r in rows if r["slot"] == slot]
        rec = next((r for r in recs if r["recommended"]), None)
        best = next(r for r in recs if r["best_on_slot"])
        shipped = shipped_map[slot]
        if rec:
            pol = next(p for p in POLICIES if p["name"] == rec["policy"])
            decisions[slot] = {
                "follow": "engine_with_policy",
                "policy": rec["policy"],
                "rules": pol["rules"],
                "engine_p_title": rec["engine_p_title"],
                "adp_p_title": rec["adp_p_title"],
                "delta_vs_adp": rec["delta_vs_adp"],
                "ci": (rec["delta_vs_adp_lo"], rec["delta_vs_adp_hi"]),
            }
            ship_payload[slot] = pol["rules"]
        else:
            decisions[slot] = {
                "follow": "adp",
                "policy": "shipped",
                "rules": {},
                "best_tried": best["policy"],
                "best_delta_vs_adp": best["delta_vs_adp"],
                "shipped_p_title": shipped["engine_p_title"],
                "adp_p_title": shipped["adp_p_title"],
                "ci": (best["delta_vs_adp_lo"], best["delta_vs_adp_hi"]),
            }

    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "n_draws": n_draws,
        "seed": seed,
        "slots": list(slots),
        "n_policies": len(POLICIES),
        "playoff_format": PLAYOFF_FORMAT_NAME,
        "decisions": {str(k): v for k, v in decisions.items()},
        "ship_slot_r16_policy": {str(k): v for k, v in ship_payload.items()},
    }
    (OUTPUT_DIR / "turn_policy_grid.json").write_text(json.dumps(payload, indent=2, default=str))
    _write_report(payload, df_out)
    print(f"  wrote {csv_path}")
    print(f"  wrote {OUTPUT_DIR / 'turn_policy_grid.json'}")
    for slot, d in decisions.items():
        print(
            f"  slot {slot}: follow {d['follow']} policy={d.get('policy')} "
            f"best_tried={d.get('best_tried', d.get('policy'))} "
            f"ΔvsADP={d.get('delta_vs_adp', d.get('best_delta_vs_adp'))}"
        )
    return payload


def _write_report(payload: dict, df: pd.DataFrame) -> None:
    lines = [
        "# Turn-slot R1–6 policy grid",
        "",
        f"*Generated {payload['generated_utc']} · slots {payload['slots']} · "
        f"{payload['n_policies']} policies · {payload['n_draws']} MC draws · seed {payload['seed']}*",
        "",
        "Search is **positional sequence + TE timing + candidate-window width** in rounds 1–6. "
        "Spec A is frozen. Objective is Monte Carlo P(title) vs ADP-greedy opponents "
        f"under `{payload['playoff_format']}`. n=15 years; CIs are year-block bootstrap.",
        "",
        "A policy is **shipped** only if it beats ADP by >0.5pp **and** beats the current engine on that slot. "
        "If nothing qualifies, keep following ADP at that slot.",
        "",
        "## Decision",
        "",
        "| Slot | Follow | Policy | P(title) | ADP P(title) | Δ vs ADP | 95% CI |",
        "|---:|---|---|---:|---:|---:|---|",
    ]
    for slot in payload["slots"]:
        d = payload["decisions"][str(slot)]
        if d["follow"] == "engine_with_policy":
            lo, hi = d["ci"]
            lines.append(
                f"| {slot} | **engine + {d['policy']}** | `{d['policy']}` | "
                f"{100 * d['engine_p_title']:.1f}% | {100 * d['adp_p_title']:.1f}% | "
                f"{100 * d['delta_vs_adp']:+.1f}pp | [{100 * lo:+.1f}, {100 * hi:+.1f}] |"
            )
        else:
            lo, hi = d["ci"]
            lines.append(
                f"| {slot} | **ADP** | best tried `{d['best_tried']}` | "
                f"{100 * d['shipped_p_title']:.1f}% shipped | {100 * d['adp_p_title']:.1f}% | "
                f"best Δ {100 * d['best_delta_vs_adp']:+.1f}pp | [{100 * lo:+.1f}, {100 * hi:+.1f}] |"
            )
    lines += [
        "",
        "## Full grid",
        "",
        "| Slot | Policy | Eng P(title) | ADP | Δ ADP | CI lo | CI hi | Δ shipped | P(PO) Δ | Starter EV | Ship? |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in df.sort_values(["slot", "delta_vs_adp"], ascending=[True, False]).iterrows():
        lines.append(
            f"| {int(r['slot'])} | {r['policy']} | {100 * r['engine_p_title']:.1f}% | "
            f"{100 * r['adp_p_title']:.1f}% | {100 * r['delta_vs_adp']:+.1f}pp | "
            f"{100 * r['delta_vs_adp_lo']:+.1f} | {100 * r['delta_vs_adp_hi']:+.1f} | "
            f"{100 * r['delta_vs_shipped']:+.1f}pp | {100 * r['delta_playoff_vs_adp']:+.1f}pp | "
            f"{r['engine_starter_ev']:.1f} | {'yes' if r['recommended'] else ''} |"
        )
    lines += [
        "",
        "## Do not change",
        "",
        "- Spec A / P(elite) features.",
        "- Putting e_ppg in VORP.",
        "- Trade value or DST/K in DraftScore.",
        "",
        "Artifacts: `output/turn_policy_grid.csv`, `output/turn_policy_grid.json`.",
        "",
    ]
    path = REPORTS_DIR / "turn_policy_grid.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"  wrote {path}")
