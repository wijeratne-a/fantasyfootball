"""Slot 4/6 elite-TE fall, tier size, and cost-discipline grid."""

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
    TE_TIER_SLOTS,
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

OPPONENTS = ("adp", "human", "adversarial")
ADP_MARGIN = 0.005  # ship only if ADP-greedy ΔP(title) > 0.5pp
HUMAN_FLOOR = -0.01  # do not ship if human-field Δ < −1pp
NO_REACH_POLICIES = {
    "tier_k1_fall0",
    "tier_k2_fall0",
    "tier_k3_fall0",
    "tier_k2_fall2",
    "tier_k2_fall4",
    "tier_k2_fall6",
    "tier_k2_fall0_rbwr",
    "route_hog_k2_fall0",
}


def _te(name: str, **extra) -> dict:
    rules = {
        "te_early": "force",
        "te_use_precomputed_tier": True,
        "te_allow_reach": False,
        "te_tier_k": 2,
        "te_fall_min": 0,
    }
    rules.update(extra)
    return {"name": name, "rules": rules}


POLICIES: list[dict] = [
    {"name": "engine", "rules": {}},
    {
        "name": "legacy_window",
        "rules": {
            "te_early": "force",
            "te_use_precomputed_tier": False,
            "te_allow_reach": True,
        },
    },
    _te("tier_k1_fall0", te_tier_k=1),
    _te("tier_k2_fall0"),
    _te("tier_k3_fall0", te_tier_k=3),
    _te("tier_k2_fall2", te_fall_min=2),
    _te("tier_k2_fall4", te_fall_min=4),
    _te("tier_k2_fall6", te_fall_min=6),
    _te("tier_k2_fall0_rbwr", te_require_rb_wr=True),
    _te("route_hog_k2_fall0", te_route_hog_only=True),
]


def run_te_tier_grid(
    *,
    n_teams: int = LEAGUE_TEAMS,
    n_draws: int = MC_DRAWS_FAST,
    seed: int = CHAMPIONSHIP_SEED,
    slots: tuple[int, ...] = TE_TIER_SLOTS,
) -> dict:
    ensure_dirs()
    assert_locked_scoring(where="te_tier_grid")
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

    adp_by: dict[tuple[int, str], list[dict]] = {(s, opp): [] for s in slots for opp in OPPONENTS}
    print(f"  ADP baseline slots {slots} opponents {OPPONENTS}", flush=True)
    for year, board in boards.items():
        med = yprr_median_by_pos(board)
        players = board_to_players(board)
        train = hist[hist_s < year] if hist_s is not None else board
        repl = replacement_ppg(train if train is not None and len(train) else board, n_teams)
        for slot in slots:
            for opp in OPPONENTS:
                adp = simulate_snake(
                    slot=slot,
                    picker="adp",
                    yprr_medians=med,
                    players=players,
                    n_teams=n_teams,
                    repl=repl,
                    opponent=opp,
                    seed=seed + year * 17 + slot + 100 * OPPONENTS.index(opp),
                )
                mc = evaluate_league_mc(
                    adp["rosters"],
                    n_draws=n_draws,
                    seed=seed + year * 17 + slot + 2000 * OPPONENTS.index(opp),
                    playoff_format=PLAYOFF_FORMAT_NAME,
                ).get(slot) or {}
                adp_by[(slot, opp)].append(
                    {
                        "season": year,
                        "p_title": float(mc.get("p_title") or 0.0),
                        "p_playoff": float(mc.get("p_playoff") or 0.0),
                        "rs_win_pct": float(mc.get("rs_win_pct") or 0.0),
                        "starter_ev": float(adp.get("starter_ev") or 0.0),
                    }
                )

    year_p: dict[tuple[int, str, str], list[dict]] = {}
    for pol in POLICIES:
        print(f"  policy {pol['name']}", flush=True)
        for slot in slots:
            for opp in OPPONENTS:
                year_p[(slot, pol["name"], opp)] = []
                for year, board in boards.items():
                    med = yprr_median_by_pos(board)
                    players = board_to_players(board)
                    train = hist[hist_s < year] if hist_s is not None else board
                    repl = replacement_ppg(
                        train if train is not None and len(train) else board, n_teams
                    )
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
                        opponent=opp,
                        rules=dict(pol["rules"]),
                        profile=profile,
                        seed=seed + year * 17 + slot + 100 * OPPONENTS.index(opp),
                    )
                    mc = evaluate_league_mc(
                        eng["rosters"],
                        n_draws=n_draws,
                        seed=seed + 4000 + year * 17 + slot + 2000 * OPPONENTS.index(opp),
                        playoff_format=PLAYOFF_FORMAT_NAME,
                    ).get(slot) or {}
                    year_p[(slot, pol["name"], opp)].append(
                        {
                            "season": year,
                            "p_title": float(mc.get("p_title") or 0.0),
                            "p_playoff": float(mc.get("p_playoff") or 0.0),
                            "rs_win_pct": float(mc.get("rs_win_pct") or 0.0),
                            "starter_ev": float(eng.get("starter_ev") or 0.0),
                        }
                    )

    rows: list[dict] = []
    for pol in POLICIES:
        for slot in slots:
            for opp in OPPONENTS:
                ys = year_p[(slot, pol["name"], opp)]
                ads = adp_by[(slot, opp)]
                e_t = np.array([r["p_title"] for r in ys], dtype=float)
                a_t = np.array([r["p_title"] for r in ads], dtype=float)
                e_p = np.array([r["p_playoff"] for r in ys], dtype=float)
                a_p = np.array([r["p_playoff"] for r in ads], dtype=float)
                d_t, lo, hi = bootstrap_mean_diff(e_t, a_t, rng)
                d_p, plo, phi = bootstrap_mean_diff(e_p, a_p, rng)
                engine_ys = year_p[(slot, "engine", opp)]
                s_t = np.array([r["p_title"] for r in engine_ys], dtype=float)
                d_s, slo, shi = bootstrap_mean_diff(e_t, s_t, rng)
                rows.append(
                    {
                        "slot": slot,
                        "policy": pol["name"],
                        "opponent": opp,
                        "n_years": len(ys),
                        "n_draws": n_draws,
                        "engine_p_title": float(e_t.mean()),
                        "adp_p_title": float(a_t.mean()),
                        "delta_vs_adp": d_t,
                        "delta_vs_adp_lo": lo,
                        "delta_vs_adp_hi": hi,
                        "delta_vs_engine": d_s,
                        "delta_vs_engine_lo": slo,
                        "delta_vs_engine_hi": shi,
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
                        "ci_excludes_zero_vs_adp": bool(lo > 0),
                        "no_reach": pol["name"] in NO_REACH_POLICIES,
                        "rules": json.dumps(pol["rules"], sort_keys=True),
                    }
                )

    def _row(slot: int, policy: str, opponent: str) -> dict:
        return next(
            r for r in rows if r["slot"] == slot and r["policy"] == policy and r["opponent"] == opponent
        )

    decisions: dict[int, dict] = {}
    ship_payload: dict[int, dict] = {}
    for slot in slots:
        adp_rows = [r for r in rows if r["slot"] == slot and r["opponent"] == "adp"]
        qualifiers = []
        for r in adp_rows:
            if r["policy"] == "engine":
                continue
            human = _row(slot, r["policy"], "human")
            if r["delta_vs_adp"] > ADP_MARGIN and human["delta_vs_adp"] >= HUMAN_FLOOR:
                qualifiers.append(r)
        no_reach_q = [r for r in qualifiers if r["no_reach"]]
        pool = no_reach_q or qualifiers
        ranked = sorted(pool, key=lambda r: (r["delta_vs_adp"], r["delta_vs_engine"]), reverse=True)
        best_adp = max(adp_rows, key=lambda r: (r["delta_vs_adp"], r["delta_vs_engine"]))
        legacy = _row(slot, "legacy_window", "adp")
        proposed = _row(slot, "tier_k2_fall0", "adp")
        if ranked:
            best = ranked[0]
            pol = next(p for p in POLICIES if p["name"] == best["policy"])
            ship_from_no_reach = bool(no_reach_q)
            decisions[slot] = {
                "follow": "engine_with_policy",
                "policy": best["policy"],
                "rules": pol["rules"],
                "engine_p_title": best["engine_p_title"],
                "adp_p_title": best["adp_p_title"],
                "delta_vs_adp": best["delta_vs_adp"],
                "ci": (best["delta_vs_adp_lo"], best["delta_vs_adp_hi"]),
                "human_delta": _row(slot, best["policy"], "human")["delta_vs_adp"],
                "adversarial_delta": _row(slot, best["policy"], "adversarial")["delta_vs_adp"],
                "no_reach": best["no_reach"],
                "ship_from_no_reach": ship_from_no_reach,
                "legacy_delta": legacy["delta_vs_adp"],
                "proposed_delta": proposed["delta_vs_adp"],
            }
            ship_payload[slot] = pol["rules"]
        else:
            decisions[slot] = {
                "follow": "adp",
                "policy": "none",
                "rules": {},
                "best_tried": best_adp["policy"],
                "best_delta_vs_adp": best_adp["delta_vs_adp"],
                "engine_p_title": best_adp["engine_p_title"],
                "adp_p_title": best_adp["adp_p_title"],
                "ci": (best_adp["delta_vs_adp_lo"], best_adp["delta_vs_adp_hi"]),
                "human_delta": _row(slot, best_adp["policy"], "human")["delta_vs_adp"],
                "adversarial_delta": _row(slot, best_adp["policy"], "adversarial")["delta_vs_adp"],
                "no_reach": best_adp["no_reach"],
                "ship_from_no_reach": False,
                "legacy_delta": legacy["delta_vs_adp"],
                "proposed_delta": proposed["delta_vs_adp"],
            }
        for r in [x for x in rows if x["slot"] == slot]:
            r["recommended"] = bool(
                decisions[slot].get("follow") == "engine_with_policy"
                and r["policy"] == decisions[slot]["policy"]
                and r["opponent"] == "adp"
            )
            r["best_on_slot"] = r["policy"] == decisions[slot]["policy"] and r["opponent"] == "adp"

    df_out = pd.DataFrame(rows)
    csv_path = OUTPUT_DIR / "te_tier_grid.csv"
    df_out.to_csv(csv_path, index=False)
    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "n_draws": n_draws,
        "seed": seed,
        "slots": list(slots),
        "n_policies": len(POLICIES),
        "opponents": list(OPPONENTS),
        "playoff_format": PLAYOFF_FORMAT_NAME,
        "adp_margin": ADP_MARGIN,
        "human_floor": HUMAN_FLOOR,
        "decisions": {str(k): v for k, v in decisions.items()},
        "ship_slot_r16_policy": {str(k): v for k, v in ship_payload.items()},
    }
    (OUTPUT_DIR / "te_tier_grid.json").write_text(json.dumps(payload, indent=2, default=str))
    _write_report(payload, df_out)
    print(f"  wrote {csv_path}")
    print(f"  wrote {OUTPUT_DIR / 'te_tier_grid.json'}")
    for slot, d in decisions.items():
        print(
            f"  slot {slot}: follow {d['follow']} policy={d.get('policy')} "
            f"ΔvsADP={d.get('delta_vs_adp', d.get('best_delta_vs_adp'))} "
            f"human={d.get('human_delta')} no_reach={d.get('no_reach')}"
        )
    return payload


def _pp(x: float) -> str:
    return f"{100 * float(x):+.1f}pp"


def _write_report(payload: dict, df: pd.DataFrame) -> None:
    lines = [
        "# Elite-TE tier / fall grid",
        "",
        f"*Generated {payload['generated_utc']} · slots {payload['slots']} · "
        f"{payload['n_policies']} policies · opponents {payload['opponents']} · "
        f"{payload['n_draws']} MC draws · seed {payload['seed']}*",
        "",
        "Question is **not** R1–6 opening ideology. That search already failed. "
        "This grid tests elite-TE **tier capture and cost discipline** at slots 4 and 6: "
        "pre-draft top-K vs raw P(elite), ADP fall of 0/2/4/6, RB+WR prerequisite, "
        "and route-hog archetype vs generic high-P(elite). Spec A is frozen. "
        f"Objective is Monte Carlo P(title) under `{payload['playoff_format']}`. "
        "n=15 years; CIs are year-block bootstrap and typically include 0.",
        "",
        "A no-reach policy is **recommended** only if it beats ADP-greedy by >0.5pp "
        "**and** its human-field Δ is at least −1pp. Legacy in-window `te_force` "
        "(may reach inside slack) is reported but not preferred.",
        "",
        "## Decision",
        "",
        "| Slot | Follow | Policy | P(title) | ADP | Δ ADP | 95% CI | Human Δ | Adv Δ | No-reach? |",
        "|---:|---|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for slot in payload["slots"]:
        d = payload["decisions"][str(slot)]
        lo, hi = d["ci"]
        follow = d["follow"]
        pol = d.get("policy") or d.get("best_tried")
        title = d["engine_p_title"]
        adp = d["adp_p_title"]
        delta = d.get("delta_vs_adp", d.get("best_delta_vs_adp"))
        lines.append(
            f"| {slot} | **{follow}** | `{pol}` | {100 * title:.1f}% | {100 * adp:.1f}% | "
            f"{_pp(delta)} | [{100 * lo:+.1f}, {100 * hi:+.1f}] | "
            f"{_pp(d['human_delta'])} | {_pp(d['adversarial_delta'])} | "
            f"{'yes' if d.get('no_reach') else ''} |"
        )
    lines += [
        "",
        "## ADP-greedy field",
        "",
        "| Slot | Policy | Eng P(title) | ADP | Δ ADP | CI lo | CI hi | Δ engine | P(PO) Δ | Starter EV | Rec? |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    adp_df = df[df["opponent"] == "adp"].sort_values(["slot", "delta_vs_adp"], ascending=[True, False])
    for _, r in adp_df.iterrows():
        lines.append(
            f"| {int(r['slot'])} | {r['policy']} | {100 * r['engine_p_title']:.1f}% | "
            f"{100 * r['adp_p_title']:.1f}% | {_pp(r['delta_vs_adp'])} | "
            f"{100 * r['delta_vs_adp_lo']:+.1f} | {100 * r['delta_vs_adp_hi']:+.1f} | "
            f"{_pp(r['delta_vs_engine'])} | {_pp(r['delta_playoff_vs_adp'])} | "
            f"{r['engine_starter_ev']:.1f} | {'yes' if r['recommended'] else ''} |"
        )
    lines += [
        "",
        "## Human and adversarial fields",
        "",
        "| Slot | Policy | Opp | Eng P(title) | ADP | Δ ADP | CI lo | CI hi |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    other = df[df["opponent"] != "adp"].sort_values(
        ["slot", "opponent", "delta_vs_adp"], ascending=[True, True, False]
    )
    for _, r in other.iterrows():
        lines.append(
            f"| {int(r['slot'])} | {r['policy']} | {r['opponent']} | "
            f"{100 * r['engine_p_title']:.1f}% | {100 * r['adp_p_title']:.1f}% | "
            f"{_pp(r['delta_vs_adp'])} | {100 * r['delta_vs_adp_lo']:+.1f} | "
            f"{100 * r['delta_vs_adp_hi']:+.1f} |"
        )
    lines += [
        "",
        "## How to read this",
        "",
        "- `legacy_window` is the previous `te_force`: p_model ≥ 0.70, in the ADP window, **may reach** inside slack.",
        "- `tier_k2_fall0` is the proposed shipped rule: pre-draft top-2 TE by blended P_market / P_model / weekly value, "
        "then p_model ≥ 0.70, in-window, **no ADP reach**, and not as the first skill pick.",
        "- `fall N` means force only if overall pick ≥ ADP + N (the TE has fallen N picks past market).",
        "- `tier_k2_fall0_rbwr` waits until the roster has one RB and one WR.",
        "- `route_hog_k2_fall0` restricts the elite tier to `archetype == route_hog`.",
        "",
        "## Interpretation",
        "",
        "Slot 4's earlier title bump was the in-window reach. No-reach variants lose to ADP; "
        "legacy reach fails the human floor. Follow ADP at slot 4. "
        "Slot 6 ships no-reach top-2 as a preference (`TE_PREFER_MULT`), not a candidate lock. "
        "If DraftScore still prefers an RB/WR, take that player. Fall-2/4/6 and RB+WR-wait "
        "collapse toward the unforced engine. CIs include 0.",
        "",
        "## Do not change",
        "",
        "- Spec A / P(elite) features.",
        "- Global te_force on slots 1–3, 5, 7–8.",
        "- Forcing a TE at an ADP reach as the default (report legacy if it still wins).",
        "",
        "Artifacts: `output/te_tier_grid.csv`, `output/te_tier_grid.json`.",
        "",
    ]
    path = REPORTS_DIR / "te_tier_grid.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"  wrote {path}")
