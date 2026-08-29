"""CLI: ingest → analyze → apply-2026 → reports."""

from __future__ import annotations

import argparse
import json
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
        help="Rejected: not a freshness or contract bypass. ADP-aware pick requires fresh ADP.",
    )
    p_pick.add_argument(
        "--board",
        type=str,
        default=None,
        help="Board CSV path (default output/board_2026.csv). Requires a sidecar manifest.",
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
    p_expl = sub.add_parser(
        "player-explainability",
        help="Research three-layer why-they-scored reports. Does not change DraftScore or pick.",
    )
    p_expl.add_argument(
        "--skip-markdown",
        action="store_true",
        help="Write only the three known-case markdown files (faster debug).",
    )
    p_expl.add_argument(
        "--refresh-ftn",
        action="store_true",
        help="Re-fetch FTN charting even if cached.",
    )
    sub.add_parser(
        "volume-simplex",
        help="Research team volume simplex + fixed opportunity budgets. Does not change DraftScore.",
    )
    sub.add_parser(
        "definitive-board",
        help="Write display e_points ranges from the current board. Does not change pick.",
    )
    p_lvt = sub.add_parser(
        "linear-vs-tree",
        help="Research identical-input ridge/v4 vs LightGBM diagnostic. Does not change DraftScore or pick.",
    )
    p_lvt.add_argument("--league", type=int, default=8, choices=[6, 8, 10])
    p_haz = sub.add_parser(
        "hazard-championship",
        help="e_games-only championship gate for the injury hazard. Does not change pick or overlay.",
    )
    p_haz.add_argument("--fast", action="store_true", help="Fewer MC draws; skip nothing else in MAE/carve-out.")
    p_haz.add_argument(
        "--skip-championship",
        action="store_true",
        help="MAE/carve-out only (tests). Not a promotion verdict.",
    )
    p_oc = sub.add_parser(
        "oc-profiles",
        help="Research traveling OC tendency profiles as a cohort residual. Does not change DraftScore or pick.",
    )
    p_oc.add_argument("--league", type=int, default=8, choices=[6, 8, 10])
    p_card = sub.add_parser(
        "season-ppr-card",
        help="Standing season-PPR metric card vs prior_ppg × bins. Does not change pick or e_points.",
    )
    p_card.add_argument("--league", type=int, default=8, choices=[6, 8, 10])
    p_tcr = sub.add_parser(
        "team-change-remap",
        help="P3: evaluate vacated-volume / depth-chart remaps vs keep N-1. Does not change pick or e_ppg.",
    )
    p_ci = sub.add_parser(
        "calibrated-intervals",
        help="P4: walk-forward conformal coverage for display P10/P90. Does not change pick.",
    )
    p_fail = sub.add_parser(
        "season-ppr-failure-audit",
        help="Adversarial audit: why ridge×bins loses to prior×bins. Does not change pick or e_points.",
    )
    p_fail.add_argument("--skip-draft", action="store_true", help="Skip snake re-sim (tests).")
    p_fail.add_argument("--skip-ablation", action="store_true", help="Skip walk-forward ablation (tests).")
    p_dda = sub.add_parser(
        "draft-decision-audit",
        help="Pick-level DraftScore vs ADP regret. Does not change pick or DraftScore.",
    )
    p_loop = sub.add_parser(
        "season-ppr-research-loop",
        help="Fail-closed research loop vs prior_ppg × bins. Does not change pick or live e_points.",
    )
    p_loop.add_argument("--league", type=int, default=8, choices=[6, 8, 10])
    p_loop.add_argument("--as-of", type=str, default=None, help="Forecast as-of date YYYY-MM-DD")
    p_loop.add_argument("--skip-pytest", action="store_true", help="Skip Phase A pytest (unit tests only).")
    p_bus = sub.add_parser(
        "asof-bus",
        help="P5: fail-closed as-of bus + transaction snapshot. Does not write overlay scores.",
    )
    p_promo = sub.add_parser(
        "promotion-eval",
        help="Fail-closed 5-bar promotion gate. Never writes pick_dispatch.",
    )
    p_promo.add_argument("--artifact", type=str, default=None, help="JSON artifact to evaluate.")
    p_promo.add_argument(
        "--v6a",
        action="store_true",
        help="Evaluate the saved v6a MAE + championship CSVs.",
    )
    p_baudit = sub.add_parser(
        "board-audit",
        help="Read-only pick-eligibility inspection. Does not write a manifest, board, cache, or pick.",
    )
    p_baudit.add_argument("--board", type=str, required=True, help="Board CSV path.")
    p_baudit.add_argument("--manifest", type=str, default=None, help="Optional sidecar manifest path.")
    p_fse = sub.add_parser(
        "fse-monitor",
        help="21-day (3-week) Fantasy Stock Exchange transcript monitor. Research/label-only; does not change scores or pick.",
    )
    p_fse.add_argument("--as-of", type=str, default=None, help="UTC calendar date YYYY-MM-DD (default: today UTC).")
    p_fse.add_argument("--lookback-days", type=int, default=21, help="Inclusive lookback window in calendar days (default 21).")
    p_fse.add_argument(
        "--skip-caption-retries",
        action="store_true",
        help="Do not retry retrieval_failed captions this run (cached successes still used).",
    )
    p_fse.add_argument(
        "--max-caption-retries",
        type=int,
        default=None,
        help="Cap on failed-caption retries this run (default from config, 3).",
    )
    p_opp = sub.add_parser(
        "opportunity-share-v1",
        help=(
            "Research: one role-share per position × locked PPR × bins e_games. "
            "Does not change pick or live e_points. Not pick-eligible."
        ),
    )
    p_opp.add_argument(
        "--n-boot",
        type=int,
        default=None,
        help="Year-block bootstrap draws (default N_BOOT=400).",
    )
    p_live = sub.add_parser(
        "draft-live",
        help=(
            "6-team 26-round low-latency draft assistant. Separate from frozen 8-team pick. "
            "Authorized identity only; unauthorized boards fail closed unless --display-only."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example: uv run ppr-engine draft-live --league 6 --rounds 26 --slot 1 --board PATH\n"
            "Unauthorized boards fail closed. --display-only is labeled "
            "DISPLAY-ONLY — NOT A VALIDATED PICK.\n"
            "8-team live picks remain: uv run ppr-engine pick"
        ),
    )
    p_live.add_argument("--league", type=int, default=6, help="Must be 6 for this product.")
    p_live.add_argument("--rounds", type=int, default=26, help="Must be 26 for this product.")
    p_live.add_argument("--slot", type=int, default=1, help="1-indexed snake slot (your seat).")
    p_live.add_argument(
        "--board",
        type=str,
        default=None,
        help="Board CSV with sidecar manifest (default output/board_2026.csv).",
    )
    p_live.add_argument(
        "--taken",
        type=str,
        default=None,
        help="Comma-separated names/ids already drafted, in overall-pick order.",
    )
    p_live.add_argument(
        "--display-only",
        action="store_true",
        help="Labeled DISPLAY-ONLY — NOT A VALIDATED PICK. Not a contract bypass.",
    )
    p_live.add_argument(
        "--html",
        action="store_true",
        help="Write a local HTML snapshot to output/six_team_draft_live.html.",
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
                board_path=args.board,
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
        elif args.cmd == "player-explainability":
            from ppr_engine.player_explainability import run_player_explainability

            run_player_explainability(
                write_all_markdown=not bool(args.skip_markdown),
                refresh_ftn=bool(args.refresh_ftn),
            )
        elif args.cmd == "volume-simplex":
            from ppr_engine.volume_simplex import run_volume_simplex

            run_volume_simplex()
        elif args.cmd == "definitive-board":
            from ppr_engine.definitive_board import build_definitive_board
            from ppr_engine.live_refresh_report import write_live_data_refresh_report
            from ppr_engine.trust_flags import patch_draft_prep_board, refresh_trust_surfaces

            counts = refresh_trust_surfaces()
            write_live_data_refresh_report()
            board = build_definitive_board()
            patch_draft_prep_board()
            print(
                f"wrote definitive_player_board.csv ({len(board)} rows); "
                f"team_change/conflict rows={counts.get('movers', 0)}"
            )
        elif args.cmd == "linear-vs-tree":
            from ppr_engine.linear_vs_tree import run_linear_vs_tree

            run_linear_vs_tree(n_teams=args.league)
        elif args.cmd == "availability-hazard":
            from ppr_engine.availability_hazard import run_availability_hazard

            run_availability_hazard()
        elif args.cmd == "hazard-championship":
            from ppr_engine.config import MC_DRAWS_FAST
            from ppr_engine.hazard_championship import run_hazard_championship, write_report

            result = run_hazard_championship(
                n_draws=MC_DRAWS_FAST if args.fast else None,
                skip_championship=bool(args.skip_championship),
            )
            write_report(result)
        elif args.cmd == "oc-profiles":
            from ppr_engine.oc_profiles import run_oc_profiles

            run_oc_profiles(n_teams=args.league)
        elif args.cmd == "season-ppr-card":
            from ppr_engine.season_ppr_card import run_season_ppr_card, write_report

            result = run_season_ppr_card(n_teams=args.league)
            write_report(result)
        elif args.cmd == "team-change-remap":
            from ppr_engine.team_change_remap import run_team_change_remap

            run_team_change_remap()
        elif args.cmd == "calibrated-intervals":
            from ppr_engine.calibrated_intervals import run_calibrated_intervals
            from ppr_engine.definitive_board import build_definitive_board
            from ppr_engine.trust_flags import patch_draft_prep_board

            run_calibrated_intervals()
            build_definitive_board()
            patch_draft_prep_board()
        elif args.cmd == "season-ppr-failure-audit":
            from ppr_engine.season_ppr_failure_audit import run_season_ppr_failure_audit

            run_season_ppr_failure_audit(
                skip_draft=bool(getattr(args, "skip_draft", False)),
                skip_ablation=bool(getattr(args, "skip_ablation", False)),
            )
        elif args.cmd == "draft-decision-audit":
            from ppr_engine.draft_decision_audit import run_draft_decision_audit

            run_draft_decision_audit()
        elif args.cmd == "season-ppr-research-loop":
            from ppr_engine.season_ppr_research_loop import run_season_ppr_research_loop

            run_season_ppr_research_loop(
                n_teams=int(getattr(args, "league", 8) or 8),
                as_of=getattr(args, "as_of", None),
                skip_pytest=bool(getattr(args, "skip_pytest", False)),
            )
        elif args.cmd == "asof-bus":
            from ppr_engine.asof_bus import run_asof_bus

            run_asof_bus()
        elif args.cmd == "promotion-eval":
            from ppr_engine.promotion import run_promotion_eval

            run_promotion_eval(artifact_path=args.artifact, v6a=bool(args.v6a))
        elif args.cmd == "board-audit":
            from pathlib import Path

            from ppr_engine.board_contract import audit_board, format_validation_report

            result = audit_board(Path(args.board), Path(args.manifest) if args.manifest else None)
            print(format_validation_report(result, for_pick=False))
            if not result.ok:
                raise SystemExit(1)
        elif args.cmd == "opportunity-share-v1":
            from ppr_engine.opportunity_share_v1 import run_opportunity_share_v1
            from ppr_engine.ppg_v4 import N_BOOT

            run_opportunity_share_v1(n_boot=int(getattr(args, "n_boot", None) or N_BOOT))
        elif args.cmd == "draft-live":
            from pathlib import Path

            from ppr_engine.paths import OUTPUT_DIR
            from ppr_engine.six_team_draft import CLI_USAGE, run_draft_live

            board = Path(args.board) if args.board else (OUTPUT_DIR / "board_2026.csv")
            try:
                run_draft_live(
                    board_path=board,
                    league=int(args.league),
                    rounds=int(args.rounds),
                    slot=int(args.slot),
                    taken=getattr(args, "taken", None),
                    display_only=bool(getattr(args, "display_only", False)),
                    html=bool(getattr(args, "html", False)),
                )
            except ValueError as exc:
                print(CLI_USAGE)
                raise SystemExit(str(exc)) from exc
        elif args.cmd == "fse-monitor":
            from ppr_engine.fse_transcript_monitor import run_monitor

            result = run_monitor(
                as_of=getattr(args, "as_of", None),
                lookback_days=int(getattr(args, "lookback_days", 21) or 21),
                retry_failed_captions=not bool(getattr(args, "skip_caption_retries", False)),
                max_caption_retries=getattr(args, "max_caption_retries", None),
            )
            print(
                json.dumps(
                    {
                        "as_of": result.get("as_of"),
                        "n_videos": result.get("n_videos"),
                        "n_claims": result.get("n_claims"),
                        "n_unresolved_high": result.get("n_unresolved_high"),
                        "n_cached_transcripts": result.get("n_cached_transcripts"),
                        "n_caption_retries_attempted": result.get("n_caption_retries_attempted"),
                        "n_caption_retries_skipped": result.get("n_caption_retries_skipped"),
                        "n_label_only_annotations": result.get("n_label_only_annotations"),
                        "verification_counts": result.get("verification_counts"),
                        "failed": result.get("failed"),
                        "errors": result.get("errors"),
                        "score_changed_by_fse": False,
                        "pick_changed_by_fse": False,
                    },
                    indent=2,
                )
            )
        elif args.cmd == "run":
            from ppr_engine.pipeline import run_all

            run_all(refresh=args.refresh)
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()
