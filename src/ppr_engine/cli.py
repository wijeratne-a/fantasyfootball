"""CLI: ingest → analyze → apply-2026 → reports."""

from __future__ import annotations

import argparse
import traceback


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "PPR historical pattern engine. Ingests nflverse + 8-team ADP, "
            "scores which variables predict elite finishes, writes a 2026 draft rubric."
        )
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Download and cache nflverse, ADP, coaches.")
    p_ing.add_argument("--refresh", action="store_true", help="Re-fetch even if cached.")

    sub.add_parser("analyze", help="Build feature matrix, correlations, blueprints.")
    sub.add_parser("backtest", help="Walk-forward blueprint holdout on 2011–2025.")
    p_apply = sub.add_parser("apply-2026", help="Score the current ADP board + slot queue (6/8/10).")
    p_apply.add_argument(
        "--slot",
        type=int,
        default=None,
        help="1-indexed snake draft slot for the recommended queue (default: config DRAFT_SLOT).",
    )
    p_apply.add_argument(
        "--league",
        type=int,
        default=8,
        choices=[6, 8, 10],
        help="League size for the primary board/queue (default 8). Always writes 6/8/10 boards.",
    )
    sub.add_parser("reports", help="Write markdown volumes from the last analysis.")
    sub.add_parser(
        "audit",
        help="Diagnose whether the ADP gap is math, theory, data, or evaluation.",
    )
    p_draft = sub.add_parser(
        "draft-backtest",
        help="Snake-draft sims: DraftScore vs ADP-only on 2011–2025.",
    )
    p_draft.add_argument(
        "--league",
        type=int,
        default=8,
        choices=[6, 8, 10],
        help="League size (default 8).",
    )
    p_draft.add_argument(
        "--grid",
        action="store_true",
        help="Search early-alpha / late-beta / late-gamma on title, playoff, and win rate.",
    )
    p_champ = sub.add_parser(
        "championship-audit",
        help="MC championship P vs ADP, opponent mix, rule ablations, regret log.",
    )
    p_champ.add_argument(
        "--league",
        type=int,
        default=8,
        choices=[6, 8, 10],
        help="League size (default 8).",
    )
    p_turn = sub.add_parser(
        "turn-policy-grid",
        help="Slots 4/6/7/8 R1-6 sequence grid on Monte Carlo title probability vs ADP.",
    )
    p_turn.add_argument(
        "--league",
        type=int,
        default=8,
        choices=[6, 8, 10],
        help="League size (default 8).",
    )
    p_te = sub.add_parser(
        "te-tier-grid",
        help="Slots 4/6 elite-TE fall, tier size, and cost-discipline grid vs ADP/human/adversarial.",
    )
    p_te.add_argument(
        "--league",
        type=int,
        default=8,
        choices=[6, 8, 10],
        help="League size (default 8).",
    )
    p_pick = sub.add_parser(
        "pick",
        help="Live Engine vs ADP dispatcher for one pick, or replay a slot's 2026 cards.",
    )
    p_pick.add_argument(
        "--slot",
        type=int,
        default=None,
        help="1-indexed snake slot (default: config DRAFT_SLOT).",
    )
    p_pick.add_argument(
        "--overall",
        type=int,
        default=None,
        help="1-indexed overall pick. Omit to replay every turn at this slot.",
    )
    p_pick.add_argument(
        "--taken",
        type=str,
        default=None,
        help="Comma-separated names already drafted, in overall-pick order.",
    )
    p_pick.add_argument(
        "--roster",
        type=str,
        default=None,
        dest="roster_raw",
        help="Override roster counts, e.g. RB=2,WR=1,TE=0,QB=0.",
    )
    p_pick.add_argument(
        "--league",
        type=int,
        default=8,
        choices=[6, 8, 10],
        help="League size (default 8).",
    )
    p_pick.add_argument(
        "--allow-stale",
        action="store_true",
        help="Allow pick output when ADP is older than the 72h block threshold.",
    )
    p_adp = sub.add_parser("refresh-adp", help="Force-fetch FFC ADP and write an immutable snapshot.")
    p_adp.add_argument("--league", type=int, default=8, choices=[6, 8, 10])
    p_ready = sub.add_parser(
        "draft-readiness",
        help="Current-season board audit, slot dispatcher, and slot-1 decision tree. Does not change DraftScore.",
    )
    p_ready.add_argument(
        "--slot",
        type=int,
        default=None,
        help="1-indexed snake slot (default: config DRAFT_SLOT).",
    )
    p_ready.add_argument(
        "--league",
        type=int,
        default=8,
        choices=[6, 8, 10],
        help="League size (default 8).",
    )
    sub.add_parser(
        "overlay-backtest",
        help="As-of injury overlay gate (2018–2025). Production DraftScore stays off unless it passes.",
    )
    sub.add_parser(
        "media-backtest",
        help="Research-only media hypothesis library vs 2024–25 calls and 2011–25 strategy tags.",
    )
    sub.add_parser(
        "consistency-audit",
        help="Reconcile title-rate artifacts; compare only when experiment manifests match.",
    )
    sub.add_parser(
        "projection-v2",
        help="Research-only expected-PPR layer. Does not change production DraftScore.",
    )
    sub.add_parser(
        "projection-baseline",
        help="Research board: shrunk prior PPG × e_games, plus V3 residual gates. Not DraftScore.",
    )
    p_pchamp = sub.add_parser(
        "projection-championship",
        help="Research MC titles with swapped e_ppg only. Does not change DraftScore.",
    )
    p_pchamp.add_argument("--league", type=int, default=8, choices=[6, 8, 10])
    p_pchamp.add_argument(
        "--fast",
        action="store_true",
        help="Use MC_DRAWS_FAST and skip opponent robustness (debug only).",
    )
    sub.add_parser(
        "ppr-points-audit",
        help="Research audit of PPR points data/tracking. Does not change DraftScore.",
    )
    sub.add_parser(
        "ppg-v4",
        help="Research PPG component model (v4). Does not change DraftScore or the live queue.",
    )
    p_v4sim = sub.add_parser(
        "ppg-v4-sim",
        help="Score the 2026 board with PPG v4 and run championship MC. Does not change DraftScore.",
    )
    p_v4sim.add_argument("--league", type=int, default=8, choices=[6, 8, 10])
    p_v4sim.add_argument(
        "--fast",
        action="store_true",
        help="Use MC_DRAWS_FAST and skip opponent robustness (debug only).",
    )
    p_v5 = sub.add_parser(
        "ppg-v5",
        help="Research PPG v5 xFP + truth audit + championship gate. Does not change DraftScore.",
    )
    p_v5.add_argument("--league", type=int, default=8, choices=[6, 8, 10])
    p_v5.add_argument(
        "--fast",
        action="store_true",
        help="Use MC_DRAWS_FAST and skip opponent robustness (debug only).",
    )
    p_v6 = sub.add_parser(
        "ppg-v6-rolling",
        help="Research 3-year rolling PPG anchor. Does not change DraftScore.",
    )
    p_v6.add_argument("--league", type=int, default=8, choices=[6, 8, 10])
    p_v6.add_argument(
        "--fast",
        action="store_true",
        help="Use MC_DRAWS_FAST and skip opponent robustness (debug only).",
    )

    p_run = sub.add_parser("run", help="ingest + analyze + backtest + apply-2026 + reports.")
    p_run.add_argument("--refresh", action="store_true")

    args = parser.parse_args()
    try:
        if args.cmd == "ingest":
            from ppr_engine.ingest import run_ingest

            print(run_ingest(refresh=args.refresh))
        elif args.cmd == "analyze":
            from ppr_engine.features import build_feature_matrix
            from ppr_engine.analysis import run_analysis

            matrix = build_feature_matrix()
            run_analysis(matrix)
        elif args.cmd == "backtest":
            from ppr_engine.backtest import run_backtest

            run_backtest()
        elif args.cmd == "apply-2026":
            from ppr_engine.apply_2026 import apply_2026

            apply_2026(slot=args.slot, n_teams=args.league)
        elif args.cmd == "reports":
            from ppr_engine.reports import write_reports

            write_reports()
        elif args.cmd == "audit":
            from ppr_engine.audit import run_audit

            run_audit()
        elif args.cmd == "draft-backtest":
            from ppr_engine.draft_backtest import run_draft_backtest

            run_draft_backtest(n_teams=args.league, run_grid=args.grid)
        elif args.cmd == "championship-audit":
            from ppr_engine.championship_audit import run_championship_audit

            run_championship_audit(n_teams=args.league)
        elif args.cmd == "turn-policy-grid":
            from ppr_engine.turn_policy import run_turn_policy_grid

            run_turn_policy_grid(n_teams=args.league)
        elif args.cmd == "te-tier-grid":
            from ppr_engine.te_tier import run_te_tier_grid

            run_te_tier_grid(n_teams=args.league)
        elif args.cmd == "pick":
            from ppr_engine.pick_dispatch import run_pick

            run_pick(
                slot=args.slot,
                overall=args.overall,
                taken=args.taken,
                roster_raw=args.roster_raw,
                n_teams=args.league,
                allow_stale=args.allow_stale,
            )
        elif args.cmd == "refresh-adp":
            from ppr_engine.adp_snapshots import refresh_adp

            refresh_adp(n_teams=args.league)
        elif args.cmd == "draft-readiness":
            from ppr_engine.draft_readiness import run_draft_readiness

            run_draft_readiness(slot=args.slot, n_teams=args.league)
        elif args.cmd == "overlay-backtest":
            from ppr_engine.overlay_backtest import run_overlay_backtest

            run_overlay_backtest()
        elif args.cmd == "media-backtest":
            from ppr_engine.media_draft_backtest import run_media_backtest

            run_media_backtest()
        elif args.cmd == "consistency-audit":
            from ppr_engine.consistency_audit import run_consistency_audit

            run_consistency_audit()
        elif args.cmd == "projection-v2":
            from ppr_engine.projection_v2 import run_projection_v2

            run_projection_v2()
        elif args.cmd == "projection-baseline":
            from ppr_engine.projection_baseline import run_projection_baseline

            run_projection_baseline()
        elif args.cmd == "projection-championship":
            from ppr_engine.config import MC_DRAWS_FAST
            from ppr_engine.projection_championship import run_projection_championship

            run_projection_championship(
                n_teams=args.league,
                n_draws=MC_DRAWS_FAST if args.fast else None,
                n_draws_fast=MC_DRAWS_FAST,
                skip_opponents=bool(args.fast),
            )
        elif args.cmd == "ppr-points-audit":
            from ppr_engine.ppr_prediction_audit import run_ppr_prediction_audit

            run_ppr_prediction_audit()
        elif args.cmd == "ppg-v4":
            from ppr_engine.ppg_v4 import run_ppg_v4

            run_ppg_v4()
        elif args.cmd == "ppg-v4-sim":
            from ppr_engine.config import MC_DRAWS_FAST
            from ppr_engine.ppg_v4_sim import run_ppg_v4_sims

            run_ppg_v4_sims(
                n_teams=args.league,
                n_draws=MC_DRAWS_FAST if args.fast else None,
                skip_opponents=bool(args.fast),
            )
        elif args.cmd == "ppg-v5":
            from ppr_engine.config import MC_DRAWS_FAST
            from ppr_engine.ppg_v5 import run_ppg_v5

            run_ppg_v5(
                n_teams=args.league,
                n_draws=MC_DRAWS_FAST if args.fast else None,
                skip_opponents=bool(args.fast),
            )
        elif args.cmd == "ppg-v6-rolling":
            from ppr_engine.config import MC_DRAWS_FAST
            from ppr_engine.ppg_v6_rolling import run_ppg_v6_rolling

            run_ppg_v6_rolling(
                n_teams=args.league,
                n_draws=MC_DRAWS_FAST if args.fast else None,
                skip_opponents=bool(args.fast),
            )
        elif args.cmd == "run":
            from ppr_engine.pipeline import run_all

            run_all(refresh=args.refresh)
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()
