# Media draft hypothesis library

## Experiment manifest

| Field | Value |
|---|---|
| `artifact` | media_draft_backtest |
| `league_size` | 8 |
| `slots_evaluated` | [1] |
| `target_slot` | 1 |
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
| `tested_variable` | media_strategy_tag |
| `production` | False |

Media is a hypothesis library. Two completed years cannot set DraftScore weights. The media picker is research-only and is not on SLOT_FOLLOW.

## Article-faithful calls (completed seasons only)

Target hit rate: 0.800 (n=25)
Fade hit rate: — (n=0)

Hit for a target = elite finish or beat ADP positional rank. Hit for a fade = collapsed (<8 GP or not elite) and did not beat a later replacement. 2026 rows are frozen contemporaneous evidence with empty outcomes.

## Strategy tags translated to 8-team slot-1 policies (2011–2025)

Do not treat two years of named targets as analyst skill. These are 8-team full-PPR translations of tags, not 12-team half-PPR published rosters.

| Policy | Starter EV | Title rate | Playoff rate | Mean elites |
|---|---:|---:|---:|---:|
| engine | 119.8 | 0.267 | 0.600 | 7.27 |
| adp | 118.3 | 0.200 | 0.600 | 7.80 |
| hero_rb | 118.9 | 0.200 | 0.600 | 7.20 |
| zero_rb | 116.3 | 0.000 | 0.467 | 7.13 |
| wait_qb | 119.4 | 0.267 | 0.600 | 7.20 |
| elite_te | 119.8 | 0.267 | 0.600 | 7.27 |
| wr_early | 116.3 | 0.000 | 0.467 | 7.13 |

A tag may enter production DraftScore only if it beats engine **and** ADP on title and opponent-robustness tests. This run does not change SLOT_FOLLOW.

Unmatched names: (none)

