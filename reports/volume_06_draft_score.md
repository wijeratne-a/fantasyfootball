# Volume 6 — DraftScore snake-draft backtest

*Generated 2026-08-22 00:23 UTC · window 2011–2025 · 8-team snake · shipped weights: `heuristic`*

## Experiment manifest

| Field | Value |
|---|---|
| `artifact` | draft_backtest |
| `league_size` | 8 |
| `slots_evaluated` | [1, 2, 3, 4, 5, 6, 7, 8] |
| `target_slot` | None |
| `seasons` | 2011–2025 (n=15) |
| `opponent_population` | adp_greedy |
| `draft_picker` | engine_shipped |
| `candidate_window_config` | r1-3:+8; r4-7:+12 mis>=0.15 p>=0.4; r8:+16; turn late slack from SLOT_PROFILES |
| `playoff_format` | bracket_w15_sf_w16_17 |
| `weekly_outcome_mode` | realized |
| `mc_draws` | None |
| `random_seed` | None |
| `replacement_ppg_source` | leave_one_year_hist |
| `metric_definition` | title_rate |
| `tested_variable` | None |
| `production` | True |


Per season, 8-team 15-round snake. Opponents always take lowest remaining ADP. Engine slot uses DraftScore + remaining-slot VORP (bye-cluster penalty) in a round-capped ADP window (r1–3: pick+8, no deep reaches; r4–7: pick+12 and mispricing≥0.15 with P_model≥0.40; r8+: pick+16 with the same reach bar; turn slots 6–8 use pick+12 late slack and mispricing≥0.20). Rounds 4–6 hard-skip a 3rd RB until 2 WR are on the roster. Second QB/TE locked until 2RB/2WR/1TE/2FLEX are filled; QB backup haircut stays ×0.15 through round 15 (SUPERFLEX=False). P_model is walk-forward spec A (frozen); P_market is leave-one-year-out smooth elite rate vs positional ADP rank; P_plays / E[games] is a separate availability model (injury weeks when present). health_factor is a ≤1 discount vs ADP-rank typical availability. e_ppg is a walk-forward ridge on lagged role + prev_ppg (not inside spec A); DraftScore adds δ × z(e_ppg). VORP is last-year PPG × health (not e_ppg). Late reaches beyond the free window also need e_ppg ≥ replacement when present. Championship: 14-week H2H (circle method), top 4 by wins then PF, week-15 bracket semis and weeks 16–17 championship (configurable PLAYOFF_FORMAT_NAME).

## What changed in this upgrade

Spec A (P(elite | role / sample)) is frozen. All of the following live in DraftScore / sim / market:

1. **Reaches.** Early rounds only consider ADP ≤ pick+8 (no deep mispricing snipes). Mid (4–7) caps ADP at pick+12; late (8+) at pick+16 (turn slots 6–8: pick+12). Mid/late reaches still need mispricing ≥ 0.15 (turn: 0.20) **and** P_model ≥ 0.40. Late names beyond the free window also need e_ppg ≥ replacement when e_ppg is present.
2. **Starve extra QB/TE; force WR/FLEX.** ×0.15 QB penalty through round 15 (`SUPERFLEX=False`). Second QB and second TE are locked until 2 RB / 2 WR / 1 TE / 2 FLEX are filled (dual-threat bonus cannot override). Rounds 4–6 **hard-skip** a 3rd RB until 2 WR are rostered. Zero-WR hunger is stronger than zero-RB; extra RBs 4–6 deep are penalized in rounds 7–8 while WR is thin. Early QB unless generational dual-threat **and** value; early TE only in the McBride/Kelce P_model tier.
3. **Weekly starting-lineup EV (bye-aware).** Backtest team score is the mean of weeks 1–17 best 1QB/2RB/2WR/1TE/2FLEX among non-bye players (realized PPG). Missing bye → treated as no-bye. Sim pick objective is DraftScore + round-weighted VORP × slot-need (0.03 r1–6, 0.025 r7+), minus a bye-cluster haircut when 2+ drafted players at that position share a bye. VORP uses last-year PPG × health, not e_ppg. Full 17-week lineup search is the post-draft team metric; championship EV is 14-week H2H then weeks 15–17 among the top half.
4. **Smooth P_market.** Leave-one-year-out local elite rate vs positional ADP rank, shrunk toward the position mean, then isotonic-decreasing. WR1 and WR12 no longer share a 0.89 step; late WRs are not +0.5 mispriced by construction.
5. **P_plays + E[games].** Separate P(games ≥ 8) and E[games] from prior games × experience × position, with a lagged Out/IR-week multiplier when injuries are ingested. DraftScore uses `p_model * health_factor` vs unadjusted P_market, with `health_factor ≤ 1` vs ADP-rank typical availability (penalize injury-prone, do not invent breakouts). `p_plays`, `e_games`, and `e_points` are on the board.
6. **e_ppg (value layer).** Walk-forward ridge on lagged role + prev_ppg + career year. Not inside spec A. DraftScore adds δ × within-position z(e_ppg). VORP / lineup EV use last-year PPG × health; VORP mix is 0.03 in rounds 1–6 and 0.025 later.
7. **WR breakout + QB tiers.** Year-2/3 WR gate is unchanged (share ≥18% or YPRR ≥ median). `breakout_score_wr` (vacated targets, thin room, TPRR/YPRR, next-man) applies in rounds 4–8 only. `qb_tier` 1 = dual-threat, 2 = high-volume pocket (take from round 5 if not overpriced), 3 = rest.
8. **Slot profiles + championship EV.** Early slots (1–5) keep shipped bands (r1–3 α=0.7, r7+ β=0.5 γ=0.3). Turn slots (6–8) are chalkier (r1–3 α=0.85, r7+ β=0.35 γ=0.15). Primary backtest metric is title rate + 0.5×playoff rate + 0.01×RS win% (elites ≥ ADP−0.5 and league-winners ≥ ADP−0.05 as floors). H2H is 14 games; playoff field is n_teams//2; title is weeks 15–17 among qualifiers.

League size (6/8/10) changes replacement ranks, PosWeight scarcity, and hunger timing. This volume is the 8-team run. Replacement ranks: `{'QB': 8, 'RB': 20, 'WR': 27, 'TE': 9}`.

## Engine vs ADP-only (same slot, ADP-greedy opponents)

| Picker | Mean elites / team | Mean league-winners / team | Mean PPG sum (≥8 GP) | Mean weekly starter EV |
|---|---:|---:|---:|---:|
| DraftScore | 7.14 | 1.50 | 180.7 | 116.0 |
| ADP-only | 7.02 | 1.23 | 176.7 | 116.6 |
| Δ | +0.12 | +0.27 | +3.9 | -0.6 |

Totals across 120 team-seasons (15 years × 8 slots): engine 857 elites / 180 league-winners; ADP 842 elites / 148 league-winners.

| Picker | Title rate | Playoff rate | RS win% | Mean weekly starter EV |
|---|---:|---:|---:|---:|
| DraftScore | 0.09 | 0.50 | 0.46 | 116.0 |
| ADP-only | 0.12 | 0.50 | 0.50 | 116.6 |
| Δ | -0.03 | +0.00 | -0.04 | -0.6 |

Titles / playoffs across 120 team-seasons: engine 11 titles / 60 playoffs; ADP 15 titles / 60 playoffs.

e_ppg holdout RMSE 4.09 / MAE 3.18 (n=2254 eligible). Judge e_ppg on RMSE/MAE and snake starter EV, not top-N vs ADP.

## Vs previous engine (pre-upgrade, 8-team)

| Metric | Previous engine | Previous ADP | New engine | New ADP |
|---|---:|---:|---:|---:|
| Elites / team | 7.18 | 7.02 | 7.14 | 7.02 |
| League-winners / team | 1.70 | 1.23 | 1.50 | 1.23 |
| PPG sum | 181.0 | 177.0 | 180.7 | 176.7 |

Success is **championship EV vs ADP** (title / playoff / RS win%) with elite and league-winner floors, and a 2026 queue that looks like a real PPR team (WR2 before a 3rd RB in rounds 4–6). Spec A is not retuned to chase elites. Starter EV / elites / LW / PPG stay as diagnostics.

## By draft slot

| Slot | Engine elites | ADP elites | Δ elites | Engine LW | ADP LW | Engine starter EV | ADP starter EV |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7.47 | 7.80 | -0.33 | 1.73 | 1.47 | 120.4 | 118.3 |
| 2 | 7.20 | 6.73 | +0.47 | 1.60 | 1.00 | 116.6 | 114.3 |
| 3 | 7.07 | 6.27 | +0.80 | 1.47 | 0.73 | 116.7 | 112.3 |
| 4 | 7.40 | 7.60 | -0.20 | 1.47 | 1.33 | 116.3 | 117.3 |
| 5 | 7.47 | 6.40 | +1.07 | 1.73 | 1.13 | 116.5 | 113.6 |
| 6 | 7.07 | 6.93 | +0.13 | 1.53 | 1.13 | 114.0 | 118.8 |
| 7 | 6.87 | 7.13 | -0.27 | 1.20 | 1.40 | 113.4 | 118.1 |
| 8 | 6.60 | 7.27 | -0.67 | 1.27 | 1.67 | 113.9 | 120.2 |

## Championship EV by draft slot

Regular season: 14 H2H games (circle method, each opponent twice in 8-team). Playoffs: top 4 by wins then points-for; title = highest weeks 15–17 starter points among qualifiers.

| Slot | Profile | Engine title% | ADP title% | Δ title | Engine playoff% | ADP playoff% | Engine RS win% | ADP RS win% | Engine starter EV | ADP starter EV |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | early | 0.27 | 0.20 | +0.07 | 0.60 | 0.60 | 0.56 | 0.54 | 120.4 | 118.3 |
| 2 | early | 0.13 | 0.07 | +0.07 | 0.53 | 0.40 | 0.50 | 0.42 | 116.6 | 114.3 |
| 3 | early | 0.07 | 0.07 | +0.00 | 0.53 | 0.33 | 0.49 | 0.40 | 116.7 | 112.3 |
| 4 | early | 0.00 | 0.27 | -0.27 | 0.60 | 0.40 | 0.47 | 0.50 | 116.3 | 117.3 |
| 5 | early | 0.07 | 0.00 | +0.07 | 0.60 | 0.47 | 0.50 | 0.43 | 116.5 | 113.6 |
| 6 | turn | 0.13 | 0.07 | +0.07 | 0.40 | 0.67 | 0.42 | 0.56 | 114.0 | 118.8 |
| 7 | turn | 0.07 | 0.13 | -0.07 | 0.33 | 0.53 | 0.38 | 0.56 | 113.4 | 118.1 |
| 8 | turn | 0.00 | 0.20 | -0.20 | 0.40 | 0.60 | 0.39 | 0.59 | 113.9 | 120.2 |

For this slot, engine vs ADP title rate: slot 1 engine 0.27 vs ADP 0.20; slot 2 engine 0.13 vs ADP 0.07; slot 3 engine 0.07 vs ADP 0.07; slot 4 engine 0.00 vs ADP 0.27; slot 5 engine 0.07 vs ADP 0.00; slot 6 engine 0.13 vs ADP 0.07; slot 7 engine 0.07 vs ADP 0.13; slot 8 engine 0.00 vs ADP 0.20.

## By holdout year

| Year | Engine elites | ADP elites | Δ | Engine starter EV | ADP starter EV |
|---|---:|---:|---:|---:|---:|
| 2011 | 7.12 | 7.50 | -0.38 | 117.9 | 116.7 |
| 2012 | 5.38 | 6.12 | -0.75 | 101.8 | 111.1 |
| 2013 | 6.25 | 6.75 | -0.50 | 121.1 | 118.2 |
| 2014 | 6.38 | 6.75 | -0.38 | 113.4 | 116.0 |
| 2015 | 7.25 | 6.50 | +0.75 | 120.7 | 117.5 |
| 2016 | 8.12 | 6.88 | +1.25 | 118.1 | 115.9 |
| 2017 | 7.88 | 6.75 | +1.12 | 113.8 | 103.5 |
| 2018 | 6.00 | 7.00 | -1.00 | 127.9 | 127.2 |
| 2019 | 8.88 | 7.50 | +1.38 | 117.4 | 116.4 |
| 2020 | 6.00 | 7.00 | -1.00 | 130.8 | 118.6 |
| 2021 | 7.62 | 7.38 | +0.25 | 116.9 | 118.2 |
| 2022 | 7.00 | 7.75 | -0.75 | 124.6 | 119.6 |
| 2023 | 9.75 | 7.25 | +2.50 | 108.2 | 112.2 |
| 2024 | 7.50 | 7.25 | +0.25 | 108.3 | 123.9 |
| 2025 | 6.00 | 6.88 | -0.88 | 98.8 | 114.2 |

## Weight grid

Skipped (slot profiles shipped; no 27-cell grid unless `--grid`). Re-run with `uv run ppr-engine draft-backtest --grid` to search early-α / late-β / late-γ on title_rate + 0.5×playoff_rate + 0.01×RS win% (elites / league-winners as floors vs ADP).


## 2026 slot-1 queue (8-team)

| Rd | Pick | Player | Pos | ADP |
|---:|---:|---|---|---:|
| 1 | 1 | Bijan Robinson | RB | 1.7 |
| 2 | 16 | Ashton Jeanty | RB | 14.4 |
| 3 | 17 | Chris Olave | WR | 21.4 |
| 4 | 32 | Trey McBride | TE | 33.4 |
| 5 | 33 | Tetairoa McMillan | WR | 33.9 |
| 6 | 48 | Jaylen Waddle | WR | 46.6 |
| 7 | 49 | Drake Maye | QB | 50.0 |
| 8 | 64 | Wan'Dale Robinson | WR | 77.9 |
| 9 | 65 | Rico Dowdle | RB | 70.5 |
| 10 | 80 | Kenny Gainwell | RB | 88.5 |
| 11 | 81 | Michael Wilson | WR | 83.8 |
| 12 | 96 | Deebo Samuel Sr. | WR | 104.8 |
| 13 | 97 | Jordan Addison | WR | 101.8 |
| 14 | 112 | Romeo Doubs | WR | 113.3 |
| 15 | 113 | Dallas Goedert | TE | 113.1 |


## 2026 usage

Boards: `output/board_2026.csv` (8-team default) and `output/board_2026_{6,8,10}.csv`. Queues: `output/queue_2026.csv` and `output/queue_2026_{6,8,10}.csv`. Columns include `p_model`, `p_market`, `mispricing`, `p_plays`, `e_ppg`, `e_games`, `e_points`, `archetype`, `qb_tier`, `breakout_score_wr`, band DraftScores. Re-run `uv run ppr-engine apply-2026 --slot N --league 6|8|10` (uses the slot profile: early 1–5, turn 6–8).

Interactive board (6/8/10 toggle): open the Cursor Canvas `ppr-draft-board.canvas.tsx` beside chat.

Spec A P(elite) calibration is unchanged; see Volume 5 and `reports/audit.md`.

