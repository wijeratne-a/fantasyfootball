# Backtest consistency audit

Compare title rates only when league_size, slots, seasons, opponent, picker, window, playoff format, weekly outcome mode, MC draws/seed, replacement source, and metric definition match. The tested variable may differ.

## Title-rate artifacts (do not pool these numbers)

| Artifact | Engine title | ADP title | n | Comparable to shipped global? |
|---|---:|---:|---:|---|
| Draft backtest · all slots | 9.2% | 12.5% | 120 | yes |
| Draft backtest · slot 1 | 26.7% | 20.0% | 15 | no |
| Championship audit · MC | 11.3% | 12.5% | 120 | no |
| Championship audit · deterministic | 9.2% | — | 120 | yes |
| Overlay none · slot 1 · 2018–2025 | 14.3% | — | 7 | no |
| Media runner · engine · slot 1 | 26.7% | 20.0% | 15 | no |

## Why the headline numbers disagree

### 9.2% engine vs 12.5% ADP

**same experiment** — draft_backtest_global + championship_audit det_title_rate

Realized title rate on 120 team-seasons (2011–2025 × 8 slots). Championship audit stores this as det_title_rate=0.0917.

### 11.3% engine vs 12.5% ADP

**not comparable to 9.2% without noting weekly_outcome_mode** — championship_audit mean_p_title

Monte Carlo weekly outcomes, 400 draws, seed 2026. Same drafts and slots as the 9.2% realized rate. MC adds week noise; ADP stays near 12.5% because greedy rosters are more stable week-to-week.

### 27% engine vs 20% ADP

**not comparable to the 8-slot pool** — draft_backtest_slot1

Slot 1 only, 15 years. 4 engine titles / 15 vs 3 ADP titles / 15. Pooling slots 4/7/8 (where engine loses) pulls the global rate to 9.2%.

### 6.7% engine vs 20% ADP on the first media table

**resolved — runner mismatch, not a real engine collapse** — media_draft_backtest (superseded run)

The first media run used same-year replacement PPG. After standardizing on leave-one-year hist, media engine slot-1 is 26.7% vs ADP 20.0% — the same as draft_backtest_slot1. Do not cite 6.7%.

### 14.3% overlay slot-1 title

**not comparable — season filter** — overlay_backtest none policy

2018–2025 only (7 years), slot 1. One title in seven years. August as-of dates are empty in nflverse; this is week-1-close, not draft-day.

## Pairwise comparability

| A | B | Comparable | Blocking diffs |
|---|---|---|---|
| Draft backtest · all slots | Draft backtest · slot 1 | no | slots_evaluated: [1, 2, 3, 4, 5, 6, 7, 8] ≠ [1] |
| Draft backtest · all slots | Championship audit · MC | no | weekly_outcome_mode: 'realized' ≠ 'monte_carlo'; mc_draws: None ≠ 400; random_seed: None ≠ 2026; metric_definition: 'title_rate' ≠ 'title_probability' |
| Draft backtest · all slots | Championship audit · deterministic | yes | — |
| Draft backtest · all slots | Overlay none · slot 1 · 2018–2025 | no | slots_evaluated: [1, 2, 3, 4, 5, 6, 7, 8] ≠ [1]; seasons: [2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025] ≠ [2018,… |
| Draft backtest · all slots | Media runner · engine · slot 1 | no | slots_evaluated: [1, 2, 3, 4, 5, 6, 7, 8] ≠ [1] |
| Draft backtest · slot 1 | Championship audit · MC | no | slots_evaluated: [1] ≠ [1, 2, 3, 4, 5, 6, 7, 8]; weekly_outcome_mode: 'realized' ≠ 'monte_carlo'; mc_draws: None ≠ 400; random_seed: None ≠ 2026; metric_defi… |
| Draft backtest · slot 1 | Championship audit · deterministic | no | slots_evaluated: [1] ≠ [1, 2, 3, 4, 5, 6, 7, 8] |
| Draft backtest · slot 1 | Overlay none · slot 1 · 2018–2025 | no | seasons: [2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025] ≠ [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025] |
| Draft backtest · slot 1 | Media runner · engine · slot 1 | yes | — |
| Championship audit · MC | Championship audit · deterministic | no | weekly_outcome_mode: 'monte_carlo' ≠ 'realized'; mc_draws: 400 ≠ None; metric_definition: 'title_probability' ≠ 'title_rate' |
| Championship audit · MC | Overlay none · slot 1 · 2018–2025 | no | slots_evaluated: [1, 2, 3, 4, 5, 6, 7, 8] ≠ [1]; seasons: [2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025] ≠ [2018,… |
| Championship audit · MC | Media runner · engine · slot 1 | no | slots_evaluated: [1, 2, 3, 4, 5, 6, 7, 8] ≠ [1]; weekly_outcome_mode: 'monte_carlo' ≠ 'realized'; mc_draws: 400 ≠ None; random_seed: 2026 ≠ None; metric_defi… |
| Championship audit · deterministic | Overlay none · slot 1 · 2018–2025 | no | slots_evaluated: [1, 2, 3, 4, 5, 6, 7, 8] ≠ [1]; seasons: [2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025] ≠ [2018,… |
| Championship audit · deterministic | Media runner · engine · slot 1 | no | slots_evaluated: [1, 2, 3, 4, 5, 6, 7, 8] ≠ [1] |
| Overlay none · slot 1 · 2018–2025 | Media runner · engine · slot 1 | no | seasons: [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025] ≠ [2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025] |

Production DraftScore, health, queue, and SLOT_FOLLOW are unchanged. Overlay and media remain research artifacts.

## Shipped global manifest (reference)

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

