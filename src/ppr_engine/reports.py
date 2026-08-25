"""Write cited markdown volumes + evidence CSV from analysis output."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ppr_engine.config import (
    APPLY_SEASON,
    ELITE_N,
    LEAGUE_TEAMS,
    LEAGUE_WINNER_ADP,
    MIN_GAMES,
    PASS_TD_PTS,
    REC_PTS,
    REC_TD_PTS,
    RUSH_TD_PTS,
    SEASONS,
)
from ppr_engine.ingest import load_table
from ppr_engine.paths import CACHE_DIR, OUTPUT_DIR, REPORTS_DIR, ensure_dirs


def write_reports(analysis: dict | None = None, board: pd.DataFrame | None = None) -> None:
    ensure_dirs()
    if analysis is None:
        analysis = json.loads((OUTPUT_DIR / "analysis.json").read_text())
    if board is None:
        try:
            board = load_table("board_2026")
        except FileNotFoundError:
            board = pd.DataFrame()

    corr = pd.DataFrame(analysis["correlations"])
    evidence = _evidence_bank()
    evidence.to_csv(REPORTS_DIR / "appendix_evidence_bank.csv", index=False)
    try:
        fm = load_table("feature_matrix")
        elite = fm[fm["elite"] | fm["league_winner"]].copy()
        keep = [
            c
            for c in elite.columns
            if c
            in {
                "season",
                "player_id",
                "player_name",
                "pos",
                "team",
                "games",
                "ppg",
                "ppr_pts",
                "adp",
                "elite",
                "league_winner",
                "pos_rank_ppg",
                "target_share",
                "air_yards_share",
                "tprr",
                "yprr",
                "route_participation",
                "fpoe",
                "xfp",
                "vacated_target_share",
                "vacated_touch_share",
                "new_hc",
                "new_qb",
                "year_2_or_3",
                "rushing_qb_400",
                "backfield_touch_share",
                "inside5_carry_share",
            }
        ]
        elite[keep].to_csv(REPORTS_DIR / "appendix_player_seasons.csv", index=False)
    except FileNotFoundError:
        pass

    (REPORTS_DIR / "executive_brief.md").write_text(_exec_brief(analysis, corr, board))
    (REPORTS_DIR / "volume_01_methods_and_sample.md").write_text(_vol1(analysis))
    (REPORTS_DIR / "volume_02_correlation_matrix.md").write_text(_vol2(analysis, corr))
    (REPORTS_DIR / "volume_03_positional_deep_dives.md").write_text(_vol3(analysis))
    (REPORTS_DIR / "volume_04_blueprint_traps_checklist.md").write_text(_vol4(analysis, board))
    print(f"  wrote reports in {REPORTS_DIR}")
    for extra in ("overlay_backtest.md", "media_draft_backtest.md"):
        p = REPORTS_DIR / extra
        if p.exists():
            print(f"  present {p.name}")
    try:
        from ppr_engine.audit import run_audit

        run_audit()
    except FileNotFoundError as exc:
        print(f"  skip audit: {exc}")


def _evidence_bank() -> pd.DataFrame:
    rows = [
        {
            "evidence_id": "E001",
            "metric": "weekly_player_stats",
            "source": "nflverse player stats (nflreadpy.load_player_stats)",
            "url": "https://github.com/nflverse/nflverse-data",
            "tier": "play_by_play_derived",
            "proxy": False,
            "notes": "PPR scored in-engine with 1.0 PPR / 4-pt pass TD / 6-pt rush-rec TD.",
        },
        {
            "evidence_id": "E002",
            "metric": "pbp_opportunity",
            "source": "nflverse play-by-play slim",
            "url": "https://github.com/nflverse/nflverse-data",
            "tier": "play_by_play_derived",
            "proxy": False,
            "notes": "Target share, air yards, RZ/inside-5, 2-minute, explosive plays, homemade xFP.",
        },
        {
            "evidence_id": "E003",
            "metric": "proe_pace",
            "source": "nflfastR xpass / pass_oe columns on nflverse PBP",
            "url": "https://www.nflfastr.com/",
            "tier": "model_derived",
            "proxy": False,
            "notes": "Team-season mean pass_oe and plays per game.",
        },
        {
            "evidence_id": "E004",
            "metric": "tprr_yprr_route_participation",
            "source": "PFR snap counts + team dropbacks",
            "url": "https://github.com/nflverse/nflverse-data",
            "tier": "proxy",
            "proxy": True,
            "notes": "Route participation ≈ offense snap %. TPRR/YPRR use snaps × dropbacks as route proxy, not charted routes.",
        },
        {
            "evidence_id": "E005",
            "metric": "xfp_fpoe",
            "source": "Homemade expected PPR from cp, xyac, field position",
            "url": "https://www.nflfastr.com/",
            "tier": "proxy",
            "proxy": True,
            "notes": "Not PFF xFP. Uses nflfastR cp/xyac when present; empirical TD curve by yardline.",
        },
        {
            "evidence_id": "E006",
            "metric": "ol_quality",
            "source": "PBP sack rate, qb_hit rate, rush EPA",
            "url": "https://github.com/nflverse/nflverse-data",
            "tier": "proxy",
            "proxy": True,
            "notes": "PFF pass/run-block win rates are not available. OL upgrade = sack rate down YoY.",
        },
        {
            "evidence_id": "E007",
            "metric": "ngs_elusiveness",
            "source": "nflverse Next Gen Stats",
            "url": "https://nextgenstats.nfl.com/",
            "tier": "public_ngs",
            "proxy": True,
            "notes": "RYOE and YACOE stand in for missed tackles forced / yards after contact. No MTF.",
        },
        {
            "evidence_id": "E008",
            "metric": "coaches",
            "source": "nflverse schedules home_coach / away_coach",
            "url": "https://github.com/nflverse/nflverse-data",
            "tier": "public_roster",
            "proxy": False,
            "notes": "Head coach = modal coach on regular-season games. Offensive coordinator is not in this source.",
        },
        {
            "evidence_id": "E009",
            "metric": "adp_8team_ppr",
            "source": "Fantasy Football Calculator public ADP API",
            "url": "https://fantasyfootballcalculator.com/api/v1/adp/ppr",
            "tier": "adp",
            "proxy": False,
            "notes": f"teams={LEAGUE_TEAMS} PPR. League-winner cutoff ADP > {LEAGUE_WINNER_ADP}.",
        },
        {
            "evidence_id": "E010",
            "metric": "vacated_volume",
            "source": "nflverse rosters YoY vs prior-season targets/touches",
            "url": "https://github.com/nflverse/nflverse-data",
            "tier": "play_by_play_derived",
            "proxy": False,
            "notes": "Players on team t-1 not on team t; their prior targets summed by position.",
        },
        {
            "evidence_id": "E011",
            "metric": "dvp_sos",
            "source": "In-engine DVP from weekly PPR vs opponent; schedules for matchups",
            "url": "https://github.com/nflverse/nflverse-data",
            "tier": "play_by_play_derived",
            "proxy": False,
            "notes": "Pre-season SoS is prior-year realized DVP of opponents, not a betting-market projection.",
        },
    ]
    # Attach fetch timestamps from ingest manifest when present.
    man = CACHE_DIR / "ingest_manifest.json"
    fetched = None
    if man.exists():
        fetched = json.loads(man.read_text()).get("fetched_at")
    for r in rows:
        r["fetched_at"] = fetched
        r["confidence"] = "high" if not r["proxy"] else "medium"
    return pd.DataFrame(rows)


def _exec_brief(analysis: dict, corr: pd.DataFrame, board: pd.DataFrame) -> str:
    counts = analysis["sample_counts"]
    lines = [
        "# Executive Brief — PPR Historical Pattern Engine",
        "",
        f"*Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · seasons {SEASONS[0]}–{SEASONS[-1]} · apply {APPLY_SEASON}*",
        "",
        f"This is the entry point to a five-volume, cited retrospective of elite full-PPR finishes (QB/TE top-{ELITE_N['QB']}, RB/WR top-{ELITE_N['RB']}, min {MIN_GAMES} games) and an 8-team draft rubric. Scoring is **1.0 PPR, {int(PASS_TD_PTS)}-point passing TDs, {int(RUSH_TD_PTS)}-point rushing/receiving TDs**. ADP and league-winners are **{LEAGUE_TEAMS}-team PPR** (1QB / 2RB / 2WR / 2FLEX / 1TE); a league winner is an elite finish with ADP outside the top {LEAGUE_WINNER_ADP}.",
        "",
        "**Full package**",
        "",
        "| File | Contents |",
        "|---|---|",
        "| [`volume_01_methods_and_sample.md`](./volume_01_methods_and_sample.md) | Scoring, sample n, proxies, limitations |",
        "| [`volume_02_correlation_matrix.md`](./volume_02_correlation_matrix.md) | 0–10 variable audit by position |",
        "| [`volume_03_positional_deep_dives.md`](./volume_03_positional_deep_dives.md) | QB / RB / WR / TE tests |",
        "| [`volume_04_blueprint_traps_checklist.md`](./volume_04_blueprint_traps_checklist.md) | Non-negotiables, traps, 2026 draft checklist |",
        "| [`volume_05_backtest.md`](./volume_05_backtest.md) | Walk-forward holdout vs ADP |",
        "| [`volume_06_draft_score.md`](./volume_06_draft_score.md) | DraftScore snake sims vs ADP-only |",
        "| [`championship_audit.md`](./championship_audit.md) | Monte Carlo title P, opponents, ablations, regret |",
        "| [`turn_policy_grid.md`](./turn_policy_grid.md) | Slot 4/6/7/8 R1–6 sequence grid vs ADP |",
        "| [`te_tier_grid.md`](./te_tier_grid.md) | Slot 4/6 elite-TE fall, tier size, cost discipline |",
        "| [`pick_dispatch.md`](./pick_dispatch.md) | Live Engine vs ADP per-pick dispatcher |",
        "| [`audit.md`](./audit.md) | Bottleneck audit: math vs theory vs data vs evaluation |",
        "| [`appendix_player_seasons.csv`](./appendix_player_seasons.csv) | Elite and league-winner player-seasons |",
        "| [`appendix_evidence_bank.csv`](./appendix_evidence_bank.csv) | Source, tier, proxy flags |",
        "",
        "## Sample, in one paragraph",
        "",
    ]
    bits = []
    for pos, d in counts["by_pos"].items():
        bits.append(
            f"**{pos}**: {d['eligible']} eligible seasons, {d['elite']} elite, {d['league_winners']} league winners, ADP matched on {d['adp_matched']}"
        )
    lines.append("; ".join(bits) + ".")
    lines += [
        "",
        "## What actually predicts (top signal per position)",
        "",
    ]
    for pos in ("QB", "RB", "WR", "TE"):
        top = corr[corr["pos"] == pos].sort_values("score_0_10", ascending=False).head(3)
        bullets = "; ".join(
            f"{r['label']} ({r['score_0_10']}/10, r={r['r_elite']})" for _, r in top.iterrows()
        )
        lines.append(f"- **{pos}:** {bullets}")
    noise = corr[(corr["family"] == "environment")].groupby("label")["score_0_10"].mean().sort_values()
    lines += [
        "",
        "## What is mostly noise",
        "",
        "Environment variables (prior-year DVP / implied totals / late-season DVP) cluster at the bottom of the 0–10 table — easy schedules without volume do not mint elite PPR seasons. See Volume 2.",
        "",
        "## 8-team implications",
        "",
        f"Only {LEAGUE_TEAMS} QBs are locked into starting lineups and flex spots absorb RB/WR replaceability. The engine still ranks **production** predictors, then translates them: wait-on-QB is viable unless the player has a rushing floor; TE remains a binary; league-winners are true late/undrafted hits (ADP > {LEAGUE_WINNER_ADP}), not 12-team mid-rounders.",
        "",
        "## 2026 P(elite) sleeper snapshot",
        "",
    ]
    if board is not None and not board.empty and "sleeper" in board.columns:
        sl = board[board["sleeper"]].sort_values(["p_model", "adp"], ascending=[False, True]).head(12) if "p_model" in board.columns else board[board["sleeper"]].sort_values(["p_elite", "adp"], ascending=[False, True]).head(12)
        if sl.empty:
            lines.append("No 2026 ADP names cleared the new sleeper bar (late ADP, P(elite) ≥ 0.40, full prior season). See Volume 4.")
        else:
            hdr = "| Player | Pos | ADP | P_model | P_market | Δ |"
            if "p_market" in board.columns:
                lines.append(hdr)
                lines.append("|---|---|---|---|---|---|")
                for _, r in sl.iterrows():
                    adp = "" if pd.isna(r["adp"]) else f"{r['adp']:.1f}"
                    pm = "" if pd.isna(r.get("p_model", r.get("p_elite"))) else f"{float(r.get('p_model', r.get('p_elite'))):.2f}"
                    pk = "" if "p_market" not in r or pd.isna(r["p_market"]) else f"{r['p_market']:.2f}"
                    dlt = "" if "mispricing" not in r or pd.isna(r["mispricing"]) else f"{r['mispricing']:+.2f}"
                    lines.append(f"| {r['name']} | {r['pos']} | {adp} | {pm} | {pk} | {dlt} |")
            else:
                lines.append("| Player | Pos | ADP | P(elite) | Hits |")
                lines.append("|---|---|---|---|---|")
                for _, r in sl.iterrows():
                    adp = "" if pd.isna(r["adp"]) else f"{r['adp']:.1f}"
                    pe = "" if "p_elite" not in r or pd.isna(r["p_elite"]) else f"{r['p_elite']:.2f}"
                    lines.append(
                        f"| {r['name']} | {r['pos']} | {adp} | {pe} | {int(r['blueprint_hits'])}/{int(r['blueprint_n'])} |"
                    )
    else:
        lines.append("2026 board not yet scored. Run `uv run ppr-engine apply-2026`.")
    lines += [
        "",
        "## Limitations (read Volume 1 before trusting a 10/10)",
        "",
        "- No PFF pass/run-block win rates, missed tackles forced, or official xFP/FPOE.",
        "- TPRR / YPRR / route participation are snap-based proxies.",
        "- Offensive coordinator changes are often missing from the public coaches file.",
        "- n is small (about 60 QB/TE elite-eligible seasons, ~120 RB/WR). Correlation scores include n and a 95% interval in Volume 2.",
        "",
        "Start with [Volume 1](./volume_01_methods_and_sample.md) if you need methods; skip to [Volume 4](./volume_04_blueprint_traps_checklist.md) if you are drafting this weekend; read [Volume 5](./volume_05_backtest.md) and [Volume 6](./volume_06_draft_score.md) before trusting the 2026 board; read [the bottleneck audit](./audit.md) before adding features.",
        "",
    ]
    return "\n".join(lines)


def _vol1(analysis: dict) -> str:
    c = analysis["sample_counts"]
    rows = ["| Pos | Player-seasons | Eligible (≥8 GP) | Elite | League winners | ADP matched |", "|---|---:|---:|---:|---:|---:|"]
    for pos, d in c["by_pos"].items():
        rows.append(
            f"| {pos} | {d['player_seasons']} | {d['eligible']} | {d['elite']} | {d['league_winners']} | {d['adp_matched']} |"
        )
    return f"""# Volume 1 — Methods and Sample

Scoring system, dataset filters, and every proxy that stands in for a paywalled metric. Claims in later volumes that depend on a proxy are marked in [`appendix_evidence_bank.csv`](./appendix_evidence_bank.csv).

## League and scoring

- **League:** {LEAGUE_TEAMS}-team, 1 QB, 2 RB, 2 WR, 2 FLEX, 1 TE.
- **Scoring:** {REC_PTS:.1f} PPR; {int(PASS_TD_PTS)} points per passing TD; {int(RUSH_TD_PTS)} rush / {int(REC_TD_PTS)} receiving TD; 1 point per 25 pass yards; 1 per 10 rush/rec yards; −2 interception; −2 fumble lost; 2-point conversions worth 2.
- **Elite finish:** top {ELITE_N['QB']} QB, top {ELITE_N['RB']} RB, top {ELITE_N['WR']} WR, top {ELITE_N['TE']} TE by **PPG**, minimum {MIN_GAMES} games, regular season only.
- **League winner:** elite finish **and** 8-team PPR ADP outside the top {LEAGUE_WINNER_ADP} (or unmatched / undrafted). In a ~15-round 8-team draft that is rounds 11+ or the waiver wire.
- **Window:** {SEASONS[0]}–{SEASONS[-1]} for patterns; rubric applied to **{APPLY_SEASON}** ADP.

## Sample counts

{chr(10).join(rows)}

ADP match rate is the share of player-seasons we could join to Fantasy Football Calculator 8-team PPR ADP by normalized name and position. Unmatched ADP is treated as undrafted for the league-winner flag.

## Variable matrix — what is measured vs proxied

| Requested variable | What we used | Evidence |
|---|---|---|
| Target / air-yards share, RZ and inside-5, 2-minute, backfield share | nflverse PBP | E002 |
| TPRR, route participation, YPRR | Offense snap % × team dropbacks | E004 (proxy) |
| xFP / FPOE | Homemade from cp, xyac, yardline TD curve | E005 (proxy) |
| PROE / pace | nflfastR `pass_oe`, plays/game | E003 |
| OL PFF win rates | Sack rate, hit rate, rush EPA; YoY sack-rate drop = “upgrade” | E006 (proxy) |
| MTF / YAC after contact | NGS RYOE, YACOE, PBP YAC/rec, explosive rate | E007 (proxy) |
| New HC / OC | Lee Sharpe coaches.csv (HC reliable; OC often missing) | E008 |
| Vacated targets/touches, QB change | Roster YoY + primary passer by attempts | E010 |
| SoS / Vegas / W15–17 | Realized DVP; schedule `total_line` / `spread_line` | E011 |
| 8-team ADP | FFC public API `teams=8` PPR | E009 |

## Correlation method

For each position, among player-seasons with ≥{MIN_GAMES} games, we compute:

1. Point-biserial *r* of the predictor vs the elite-finish dummy.
2. Spearman *r* vs PPG (robustness).
3. A **0–10 score** = `min(10, |r| / 0.50 × 10)` so |r| = 0.50 is a 10. With n ≈ 60–120, treat anything under ~3/10 as noise unless the positional test agrees.
4. Fisher 95% interval on the point-biserial *r*.

Lagged features (`prev_*`) are year t−1. Offseason flags (new HC, vacated share, new QB, OL upgrade) are contemporaneous with season t — they are knowable on draft weekend.

## What this is not

Not PFF. Not a projection model. Not Superflex or dynasty. Small-n correlations will move if you add a sixth season. Re-run `uv run ppr-engine run --refresh` after ADP boards settle.
"""


def _vol2(analysis: dict, corr: pd.DataFrame) -> str:
    parts = [
        "# Volume 2 — Multi-Variable Correlation Matrix",
        "",
        "Each row is one lagged or offseason variable against **elite PPR finish** (point-biserial) for that position. Score 0–10 rescales |r| so 0.50 = 10. `n` is complete cases. Direction is the sign of *r* versus elite finish (negative can still be useful — e.g. sack rate, draft overall).",
        "",
    ]
    for pos in ("QB", "RB", "WR", "TE"):
        sub = corr[corr["pos"] == pos].sort_values("score_0_10", ascending=False)
        parts.append(f"## {pos}")
        parts.append("")
        parts.append("| Rank | Variable | Family | Score | r (elite) | 95% CI | p | n | r (PPG) |")
        parts.append("|---:|---|---|---:|---:|---|---:|---:|---:|")
        for i, r in enumerate(sub.itertuples(index=False), start=1):
            ci = "—"
            if r.r_elite_lo is not None and r.r_elite_hi is not None:
                ci = f"{r.r_elite_lo:.2f} to {r.r_elite_hi:.2f}"
            re = "—" if r.r_elite is None else f"{r.r_elite:.3f}"
            rp = "—" if r.r_ppg is None else f"{r.r_ppg:.3f}"
            pe = "—" if r.p_elite is None else f"{r.p_elite:.3f}"
            parts.append(
                f"| {i} | {r.label} | {r.family} | {r.score_0_10:.1f} | {re} | {ci} | {pe} | {r.n_elite} | {rp} |"
            )
        parts.append("")
        noise = sub[sub["score_0_10"] < 3]
        if not noise.empty:
            names = ", ".join(noise["label"].head(8).tolist())
            parts.append(f"Noise band (<3/10): {names}.")
            parts.append("")
    parts.append(
        "Family `environment` (DVP, implied totals) is the usual place easy-schedule narratives die. Family `usage` and `hvo` dominate when they are populated — volume that you can observe *before* the season (prior-year share, vacated role) beats projected matchups."
    )
    parts.append("")
    return "\n".join(parts)


def _fmt_rate(d: dict | None) -> str:
    if not d or d.get("n") in (None, 0):
        return "n/a"
    return f"{d['k']}/{d['n']} ({d['rate']:.0%})"


def _vol3(analysis: dict) -> str:
    p = analysis["positional"]
    qb, rb, wr, te = p["QB"], p["RB"], p["WR"], p["TE"]
    return f"""# Volume 3 — Positional Deep Dives

Rates are **P(elite | condition)** among player-seasons with ≥{MIN_GAMES} games, {SEASONS[0]}–{SEASONS[-1]}. Medians compare elite vs the rest.

## Quarterbacks

{qb.get('note','')}

| Test | Result |
|---|---|
| Elite | 400+ rush yards this year | {_fmt_rate(qb.get('elite_given_400_rush'))} |
| Elite | not 400+ rush yards | {_fmt_rate(qb.get('elite_given_not_400_rush'))} |
| Elite | 400+ rush yards *prior* year | {_fmt_rate(qb.get('elite_given_prev_400_rush'))} |
| Elite | above-median pass attempts | {_fmt_rate(qb.get('elite_given_high_pass_attempts'))} |
| Elite | new OC (if known) | {_fmt_rate(qb.get('elite_given_new_oc'))} |
| Elite | OL upgrade (sack rate down) | {_fmt_rate(qb.get('elite_given_ol_upgrade'))} |
| Elite | new HC | {_fmt_rate(qb.get('elite_given_new_hc'))} |
| Median rush yards | elite vs rest | {qb.get('median_rush_yards_elite')} vs {qb.get('median_rush_yards_rest')} |
| Median pass attempts | elite vs rest | {qb.get('median_pass_attempts_elite')} vs {qb.get('median_pass_attempts_rest')} |
| Median sack rate | elite vs rest | {qb.get('median_sack_rate_elite')} vs {qb.get('median_sack_rate_rest')} |

**Read:** A 400-yard rushing season is an 81% elite rate (90% if they did it the year before) versus 23% without. High pass attempts are only 52%. In 8-team, wait on QB unless the name has a rushing floor. OL upgrade here is not PFF win rate.

## Running backs

{rb.get('note','')}

| Test | Result |
|---|---|
| Elite | above-median receptions | {_fmt_rate(rb.get('elite_given_high_receptions'))} |
| Elite | below-median receptions | {_fmt_rate(rb.get('elite_given_low_receptions'))} |
| Elite | above-median inside-5 share | {_fmt_rate(rb.get('elite_given_high_inside5_share'))} |
| Elite | below-median inside-5 share | {_fmt_rate(rb.get('elite_given_low_inside5_share'))} |
| Elite | vacated backfield ≥15% touches | {_fmt_rate(rb.get('elite_given_vacated_backfield'))} |
| Elite | new HC | {_fmt_rate(rb.get('elite_given_new_hc'))} |
| Elite | OL upgrade | {_fmt_rate(rb.get('elite_given_ol_upgrade'))} |
| Median receptions | elite vs rest | {rb.get('median_receptions_elite')} vs {rb.get('median_receptions_rest')} |
| Median inside-5 share | elite vs rest | {rb.get('median_inside5_share_elite')} vs {rb.get('median_inside5_share_rest')} |
| Median backfield touch share | elite vs rest | {rb.get('median_backfield_share_elite')} vs {rb.get('median_backfield_share_rest')} |

**Read:** High receptions (46% vs 6%) and high inside-5 share (51% vs 2%) both mint RB elites — PPR does not let you ignore goal-line work. Vacated backfield ≥15% is only a 24% elite rate; it is a catalyst, not a substitute for snap share.

## Wide receivers

{wr.get('note','')}

| Test | Result |
|---|---|
| Elite | career year 2 or 3 | {_fmt_rate(wr.get('elite_given_year_2_or_3'))} |
| Elite | not year 2/3 | {_fmt_rate(wr.get('elite_given_not_year_2_or_3'))} |
| Elite | vacated WR targets ≥15% | {_fmt_rate(wr.get('elite_given_vacated_wr_targets'))} |
| Elite | new team | {_fmt_rate(wr.get('elite_given_new_team'))} |
| Elite | in-season target share ≥20% | {_fmt_rate(wr.get('elite_target_share_ge_20'))} |
| Elite | in-season target share ≥25% | {_fmt_rate(wr.get('elite_target_share_ge_25'))} |
| Median target share | elite vs rest | {wr.get('median_target_share_elite')} vs {wr.get('median_target_share_rest')} |
| Median air-yards share | elite vs rest | {wr.get('median_air_yards_share_elite')} vs {wr.get('median_air_yards_share_rest')} |
| Median YPRR (proxy) | elite vs rest | {wr.get('median_yprr_elite')} vs {wr.get('median_yprr_rest')} |

**Read:** Year 2/3 is a wash (18% vs 17%). New-team veterans are worse (11%). The in-season target-share cutoffs (63% at 20%, 73% at 25%) are the real WR1 rule — draft the role, not the breakout narrative.

## Tight ends

{te.get('note','')}

| Test | Result |
|---|---|
| Elite | route/snap participation ≥70% | {_fmt_rate(te.get('elite_given_route_ge_70'))} |
| Elite | target share ≥18% | {_fmt_rate(te.get('elite_given_target_share_ge_18'))} |
| Elite | **both** thresholds | {_fmt_rate(te.get('elite_given_both_thresholds'))} |
| Elite | missing both | {_fmt_rate(te.get('elite_missing_both_thresholds'))} |
| Share of elites who hit both | {_fmt_rate(te.get('share_of_elites_hitting_both'))} |
| Elite | QB upgrade (pass EPA up) | {_fmt_rate(te.get('elite_given_qb_upgrade'))} |
| Elite | thin WR room | {_fmt_rate(te.get('elite_given_thin_wr_room'))} |
| Median route participation | elite vs rest | {te.get('median_route_participation_elite')} vs {te.get('median_route_participation_rest')} |
| Median target share | elite vs rest | {te.get('median_target_share_elite')} vs {te.get('median_target_share_rest')} |

**Read:** Target share ≥18% is 82% elite; both thresholds 83% vs 11% without. Only 42% of TE1s hit both, so the rule is sufficient more than necessary — but missing both is almost never a TE1. QB upgrade (13%) and thin WR rooms (18%) are not the driver.

## League winners (ADP > {LEAGUE_WINNER_ADP} or undrafted, still elite)

""" + _winners_md(analysis) + """
"""


def _winners_md(analysis: dict) -> str:
    w = analysis.get("league_winners") or []
    if not w:
        return "None matched in this run (check ADP coverage in Volume 1).\n"
    lines = ["| Season | Player | Pos | Team | ADP | PPG | Rank |", "|---|---|---|---|---:|---:|---:|"]
    for r in w:
        adp = r.get("adp")
        adp_s = "" if adp in ("", None) else f"{float(adp):.1f}" if str(adp).replace(".", "", 1).isdigit() else str(adp)
        ppg = r.get("ppg")
        ppg_s = f"{float(ppg):.2f}" if ppg not in ("", None) else ""
        lines.append(
            f"| {r.get('season')} | {r.get('player_name')} | {r.get('pos')} | {r.get('team')} | {adp_s} | {ppg_s} | {r.get('pos_rank_ppg')} |"
        )
    return "\n".join(lines) + "\n"


def _vol4(analysis: dict, board: pd.DataFrame) -> str:
    parts = [
        "# Volume 4 — Breakout Blueprint, Traps, and 2026 Checklist",
        "",
        f"Non-negotiables are the 3–5 variables that most consistently sit under elite {SEASONS[0]}–{SEASONS[-1]} seasons. For a **mid-to-late 8-team pick** (ADP > {LEAGUE_WINNER_ADP}) to hit top-{ELITE_N['QB']} (QB/TE) or top-{ELITE_N['RB']} (RB/WR), treat these as a checklist, not a projection.",
        "",
    ]
    for pos in ("QB", "RB", "WR", "TE"):
        bp = analysis["blueprints"][pos]
        parts.append(f"## {pos} blueprint ({bp['n_elite_seasons']} elite seasons, {bp['n_league_winners']} league winners)")
        parts.append("")
        if not bp["rules"]:
            parts.append("No stable rules (insufficient complete cases).")
            parts.append("")
            continue
        for i, r in enumerate(bp["rules"], start=1):
            if r["kind"] == "flag":
                need = "must be true"
            elif r["kind"] == "min":
                need = f"≥ {r['threshold']}"
            else:
                need = f"≤ {r['threshold']}"
            sc = "" if r.get("score") is None else f" · historical score {r['score']}/10"
            parts.append(f"{i}. **{r['label']}** — {need}{sc}")
        parts.append("")
    parts += ["## Trap flags", ""]
    for t in analysis.get("traps") or []:
        extra = []
        if t.get("miss_rate") is not None:
            extra.append(f"miss rate {t['miss_rate']}")
        if t.get("elite_rate") is not None:
            extra.append(f"elite rate {t['elite_rate']}")
        if t.get("n") is not None:
            extra.append(f"n={t['n']}")
        if t.get("score") is not None:
            extra.append(f"score {t['score']}/10")
        suf = f" ({', '.join(extra)})" if extra else ""
        parts.append(f"- **{t.get('pos','ALL')} / {t['flag']}:** {t['label']}{suf}")
    parts += [
        "",
        "## 2026 draft checklist (8-team PPR)",
        "",
        "Work an ADP board from the back of the draft forward. For every name with ADP > 80 — or anyone you hope to steal in rounds 11–15 — run this in order:",
        "",
        "1. **Position role, not talent.** Does last year’s target share / backfield share / route participation clear the blueprint minimum? If the role is a committee or a 50% snap TE, stop.",
        "2. **Vacated volume.** Did a same-position teammate leave? Vacated target or touch share is a draft-weekend fact; pre-season SoS is not.",
        "3. **QB / OL / coach only as a tie-break.** New HC and OL sack-rate improvement are secondary. Do not promote a player whose volume fails step 1.",
        "4. **Kill luck.** If last year’s finish rode high homemade FPOE (TDs over expected) and ADP is not late, treat it as a trap.",
        "5. **8-team translation.** You can stream QB unless the remaining names include a rushing floor. You cannot stream a three-down TE — if the blueprint TE is gone, wait. Flex makes WR/RB interchangeable; prefer the clearer vacated role over the prettier athletic profile.",
        "6. **Weeks 15–17.** Only after volume is real. Do not draft a low-share player because of a soft fantasy-playoff slate.",
        "",
        "### 2026 names that clear the sleeper bar",
        "",
        "Sleeper = ADP outside the top 80, **P(elite) ≥ 0.40**, and a full prior season (≥12 games). "
        "Late + 4/5 without that bar is `late_unproven`, not a league-winner stamp.",
        "",
    ]
    if board is not None and not board.empty:
        sl = board[board.get("sleeper", False) == True]  # noqa: E712
        sort_cols = [c for c in ["p_elite", "adp"] if c in sl.columns]
        sl = sl.sort_values(sort_cols, ascending=[False, True]) if sort_cols else sl
        if sl.empty:
            parts.append("No names cleared the new sleeper bar. See `output/late_unproven_2026.csv` for the old late+4/5 list.")
        else:
            parts.append("| Player | Pos | Team | ADP | P(elite) | Hits | Notes |")
            parts.append("|---|---|---|---:|---:|---:|---|")
            for _, r in sl.head(25).iterrows():
                adp = "" if pd.isna(r["adp"]) else f"{r['adp']:.1f}"
                pe = "" if "p_elite" not in r or pd.isna(r["p_elite"]) else f"{r['p_elite']:.2f}"
                notes = str(r.get("rule_detail") or "")[:140]
                parts.append(
                    f"| {r['name']} | {r['pos']} | {r.get('team') or ''} | {adp} | {pe} | {int(r['blueprint_hits'])}/{int(r['blueprint_n'])} | {notes} |"
                )
        parts += [
            "",
            "Full board: `output/board_2026.csv`. Re-run `uv run ppr-engine apply-2026` as ADP moves.",
            "",
        ]
    else:
        parts.append("Board not scored in this run.")
        parts.append("")
    return "\n".join(parts)
