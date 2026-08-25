# P(elite) bottleneck audit

*Generated 2026-08-16 19:44 UTC · walk-forward 2011–2025 · n=4,944 eligible, 1,080 elites · spec A*

**Verdict:** Spec A is a better probability model than ADP-as-0/1 (Brier 0.128 vs 0.152) but loses ranking at the same K (54.8% vs 65.2%). Convert ADP to empirical P(elite) and it also wins Brier (0.109). Stop spending features on that gap.

Dominant bucket: **evaluation / objective mismatch**.

## Root cause by position

- **QB** (evaluation + theory): Dominant problem is evaluation/objective mismatch plus a theory hole on pocket passers. Rushing volume is the sticky football signal; ADP embeds starter job, health, and last-year points the logit is not allowed to use.
- **RB** (evaluation (chalk)): Largely the right features (snaps, backfield, HVO). ADP's remaining edge is mostly safe bell-cows — last-year elites the market re-picks.
- **WR** (theory + data (routes)): Main issue is theory around Year-2/committee rooms, plus snap-proxy routes. Target/air-yards already carry veterans; remixing usage (WOPR/YPRR in the logit) does not mint breakouts.
- **TE** (evaluation + small n): Closest to a solved role model. Target share is the sport; next-man is noisy. ADP's edge is small and mostly chalk. 5/5 can look perfect because it flags few names.

## 1. Problem framing

- **Target:** elite = top-12 QB/TE or top-24 RB/WR by PPG, min 8 games. No separate injury-shortened elite label.
- **Objective:** Primary holdout metrics have been Brier/log-loss plus top-N precision at ADP-sized K. Draft advantage is mispricing (late + high P(elite)), not beating ADP at the same K.

### ADP top-N misses among eligible (≥8 GP)

| | n |
|---|---:|
| ADP flags | 1076 |
| Hits (elite) | 702 |
| Misses | 374 |
| Misses with 8–11 GP (injury-tinged) | 87 (23.3%) |
| Misses with 12+ GP (structural) | 287 (76.7%) |

Eligible-only (already ≥8 GP). Short 8–11 GP misses are injury-tinged; 12+ GP misses are structural (played enough, wasn't top-N by PPG).

### ADP misses on the full board (including <8 GP)

| Bucket | n | share of misses |
|---|---:|---:|
| Injury, under 8 GP (never eligible) | 100 | 23.8% |
| Short 8–11 GP | 69 | 16.4% |
| Structural 12+ GP | 252 | 59.9% |

Includes players who never cleared the 8-game elite gate. Those ADP chalk injuries cannot be 'correct' under the current label.

A separate “elite but injury-shortened” label would change the job: ADP prices expected games; the current label requires eight games of PPG. Do not treat those injury-outs as model failures.

## 2. Data

- Matrix seasons: **2010–2025** (9,434 player-seasons, 5,265 eligible).
- Outcome years scored: **2011–2025**.
- Snaps: [2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]. NGS: [2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025].
- YPRR/TPRR/route participation = offense snap % × team dropbacks, not charted routes (E004).
- nflverse PBP exists to 1999; engine window starts 2010 (lag) / 2011 (labels).

Expanding from 3 years to 15 did **not** close the ADP ranking gap. History is not the binding constraint.

### Eligible sample

| Pos | Eligible | Elite | ADP matched |
|---|---:|---:|---:|
| QB | 560 | 192 | 345 |
| RB | 1513 | 384 | 816 |
| WR | 2134 | 384 | 981 |
| TE | 1058 | 192 | 277 |

### Label noise (borderline cutoffs)

Definition: eligible PPG within ±5% of that season's last-elite PPG cutoff.

- Borderline eligible: **388** (7.8% of eligible).
- Borderline elites: **213** (19.7% of elites). High label noise here caps discrimination no matter the model.

| Pos | Borderline | Of which elite | Share of elites near cutoff | Median cutoff PPG |
|---|---:|---:|---:|---:|
| QB | 90 | 55 | 30.6% | 17.01 |
| RB | 93 | 55 | 15.3% | 12.03 |
| WR | 135 | 66 | 18.3% | 13.62 |
| TE | 70 | 37 | 20.6% | 9.90 |

### Leakage

Checked 75 spec A/D/E features. Illegal (not draft-weekend legal): **0**.

Homemade xFP is built on contemporaneous PBP then lagged; prev_xfp_per_game is prior-season only. Not PFF xFP. Scoring weights match league (1 PPR, 0.1/yd, 6-pt rec/rush TD).

Known leaky unused: ol_upgrade_proxy uses same-season sack rate; not in spec A.

### Missingness (eligible, ≥25% NA called out)

Logit _design fills train-median. Deltas need two prior seasons.

- **QB** (n=526): prev_ngs_avg_sep 100.0%, prev_ngs_ryoe_per_att 100.0%, delta_wopr 97.9%, prev_tprr 87.5%, prev_wopr 84.6%, adp 39.2%, delta_backfield_touch_share 34.0%, delta_xfp_per_game 33.5%. Selected: prev_route_participation 31.7%, prev_yprr 32.3%, prev_ngs_avg_sep 100.0%, delta_wopr 97.9%, delta_xfp_per_game 33.5%, next_man_target 0.0%, adp 39.2%.
- **RB** (n=1413): prev_ngs_avg_sep 99.9%, prev_ngs_ryoe_per_att 78.9%, adp 45.9%, delta_wopr 43.8%, delta_backfield_touch_share 42.0%, delta_xfp_per_game 42.0%, delta_weighted_opp_per_game 41.3%, prev_tprr 39.3%. Selected: prev_route_participation 37.5%, prev_yprr 38.1%, prev_ngs_avg_sep 99.9%, delta_wopr 43.8%, delta_xfp_per_game 42.0%, next_man_target 0.0%, adp 45.9%.
- **WR** (n=2008): prev_ngs_ryoe_per_att 100.0%, prev_ngs_avg_sep 64.5%, adp 54.6%, delta_wopr 42.7%, delta_xfp_per_game 42.6%, delta_backfield_touch_share 42.6%, prev_yprr 36.9%, prev_tprr 36.9%. Selected: prev_route_participation 36.0%, prev_yprr 36.9%, prev_ngs_avg_sep 64.5%, delta_wopr 42.7%, delta_xfp_per_game 42.6%, next_man_target 0.0%, adp 54.6%.
- **TE** (n=997): prev_ngs_ryoe_per_att 100.0%, prev_ngs_avg_sep 74.8%, adp 74.1%, delta_wopr 35.6%, delta_xfp_per_game 35.5%, delta_backfield_touch_share 35.5%, prev_yprr 32.1%, prev_tprr 32.1%. Selected: prev_route_participation 31.8%, prev_yprr 32.1%, prev_ngs_avg_sep 74.8%, delta_wopr 35.6%, delta_xfp_per_game 35.5%, next_man_target 0.0%, adp 74.1%.

## 3. Model and math

- Form: L2 logistic, scipy L-BFGS-B; l2 * ||w||^2 / (2n) with l2=1.0 on z-scored features; per position; spec A short-sample haircut 0.75.
- In-sample AIC rank (lower better, *not* OOS): **D > A > E** (best listed first).

In-sample AIC rewards extra features. Walk-forward 2023–2025 already showed D and E losing to A on top-N and Brier; do not ship a spec because AIC is lower.

| Spec | AIC sum | BIC sum | k |
|---|---:|---:|---:|
| A | 3903.1 | 4053.8 | 30 |
| D | 3873.8 | 4009.8 | 27 |
| E | 3913.9 | 4066.0 | 30 |

### Collinearity (spec A)

Pairs with |r| ≥ 0.7; VIF ≥ 5.0.

- **QB:** high pairs: prev_rush_yards–prev_sum_carries r=0.95; prev_rush_yards–prev_rushing_qb_400 r=0.82; prev_rushing_qb_400–prev_sum_carries r=0.78. VIF≥5: prev_sum_carries=15.3, prev_rush_yards=13.6.
- **RB:** high pairs: prev_backfield_touch_share–prev_sum_carries r=0.97; prev_sum_carries–prev_inside5_carry_share r=0.84; prev_backfield_touch_share–prev_inside5_carry_share r=0.83; prev_offense_snap_pct–prev_backfield_touch_share r=0.72. VIF≥5: prev_backfield_touch_share=41.0, prev_sum_carries=32.0.
- **WR:** high pairs: prev_target_share–prev_air_yards_share r=0.92; prev_target_share–prev_games r=0.74; prev_target_share–prev_route_participation r=0.70. VIF≥5: prev_target_share=8.4, prev_air_yards_share=6.8.
- **TE:** high pairs: prev_target_share–prev_sum_targets r=0.98; prev_target_share–prev_games r=0.73; prev_sum_targets–prev_games r=0.73; prev_games–short_sample r=-0.71; prev_target_share–prev_route_participation r=0.71. VIF≥5: prev_target_share=24.4, prev_sum_targets=23.5.

### Calibration vs discrimination (spec A, walk-forward)

- Brier **0.1284**. ECE **0.0125**. Base rate 21.8%.
- Decomposition: reliability 0.0002 · resolution 0.0416 · uncertainty 0.1707 (Brier ≈ REL − RES + UNC).

Low reliability + real resolution means the probabilities are not just the intercept. The ADP gap is ranking / information, not a broken logit.

| Pos | Brier | ECE | Reliability | Resolution |
|---|---:|---:|---:|---:|
| Overall | 0.1284 | 0.0125 | 0.0002 | 0.0416 |
| QB | 0.1943 | 0.0571 | 0.0045 | 0.0323 |
| RB | 0.1432 | 0.0293 | 0.0014 | 0.0467 |
| WR | 0.1097 | 0.0220 | 0.0007 | 0.0379 |
| TE | 0.1106 | 0.0183 | 0.0006 | 0.0352 |

Reliability bins (overall): mean predicted vs observed elite rate.

| Bin n | Mean P(elite) | Observed elite rate | Gap |
|---:|---:|---:|---:|
| 495 | 0.017 | 0.028 | -0.011 |
| 494 | 0.041 | 0.024 | 0.017 |
| 494 | 0.068 | 0.081 | -0.013 |
| 495 | 0.090 | 0.083 | 0.007 |
| 504 | 0.122 | 0.123 | -0.001 |
| 494 | 0.153 | 0.152 | 0.001 |
| 485 | 0.209 | 0.237 | -0.029 |
| 494 | 0.302 | 0.314 | -0.012 |
| 494 | 0.453 | 0.447 | 0.005 |
| 495 | 0.727 | 0.697 | 0.030 |

### Standardized coefficients (in-sample spec A, |w| rank)

- **QB:** prev_xfp_per_game (+0.84), prev_sum_carries (+0.39), prev_games (-0.34), prev_rush_yards (-0.25), prev_rushing_qb_400 (+0.23), short_sample (-0.22)
- **RB:** prev_sum_carries (+1.29), prev_sum_receptions (+0.76), prev_games (-0.56), prev_backfield_touch_share (-0.31), prev_offense_snap_pct (+0.27), short_sample (+0.23)
- **WR:** prev_target_share (+1.27), prev_games (-0.78), prev_route_participation (+0.57), prev_air_yards_share (+0.32), short_sample (-0.06), next_man_target (+0.01)
- **TE:** prev_target_share (+0.81), prev_sum_targets (+0.63), prev_games (-0.36), prev_route_participation (+0.24), short_sample (-0.04), next_man_target (-0.01)

### Variance across years (spec A vs ADP top-N)

| Year | A top-N | ADP top-N | Brier A |
|---|---:|---:|---:|
| 2011 | 34.7% (25/72) | 68.1% (49/72) | 0.166 |
| 2012 | 55.6% (40/72) | 63.2% (43/68) | 0.133 |
| 2013 | 55.6% (40/72) | 65.3% (47/72) | 0.141 |
| 2014 | 55.6% (40/72) | 56.9% (41/72) | 0.131 |
| 2015 | 50.0% (36/72) | 61.1% (44/72) | 0.139 |
| 2016 | 56.9% (41/72) | 58.3% (42/72) | 0.126 |
| 2017 | 59.7% (43/72) | 65.3% (47/72) | 0.119 |
| 2018 | 52.8% (38/72) | 65.3% (47/72) | 0.140 |
| 2019 | 51.4% (37/72) | 68.1% (49/72) | 0.130 |
| 2020 | 58.3% (42/72) | 66.7% (48/72) | 0.123 |
| 2021 | 58.3% (42/72) | 72.2% (52/72) | 0.123 |
| 2022 | 62.5% (45/72) | 70.8% (51/72) | 0.106 |
| 2023 | 65.3% (47/72) | 69.4% (50/72) | 0.106 |
| 2024 | 55.6% (40/72) | 65.3% (47/72) | 0.122 |
| 2025 | 50.0% (36/72) | 62.5% (45/72) | 0.124 |

## 4. Theory / features

prev_ppg is the strongest unused correlate at QB and is deliberately excluded ('not a why'). ADP embeds last-year points. year_2_or_3 is near zero as a main effect.

| Pos | Feature | In spec A? | r vs next-year elite |
|---|---|---|---:|
| QB | `prev_ppg` | no | 0.377 |
| QB | `year_2_or_3` | no | 0.003 |
| QB | `draft_overall` | no | -0.045 |
| QB | `career_year` | no | 0.078 |
| RB | `prev_ppg` | no | 0.578 |
| RB | `year_2_or_3` | no | -0.008 |
| RB | `draft_overall` | no | -0.326 |
| RB | `career_year` | no | 0.019 |
| WR | `prev_ppg` | no | 0.551 |
| WR | `year_2_or_3` | no | -0.021 |
| WR | `draft_overall` | no | -0.211 |
| WR | `draft_round` | no | -0.210 |
| WR | `prev_yprr` | no | 0.399 |
| TE | `prev_ppg` | no | 0.550 |
| TE | `year_2_or_3` | no | 0.001 |
| TE | `draft_overall` | no | -0.199 |
| TE | `career_year` | no | 0.118 |

### Archetype errors (elite recall of A top-N vs ADP top-N)

| Pos | Archetype | n | Elites | Elite rate | A recall | ADP recall | A missed |
|---|---|---:|---:|---:|---:|---:|---:|
| QB | pocket | 469 | 141 | 30.1% | 49.6% | 58.9% | 71 |
| QB | dual_threat | 57 | 39 | 68.4% | 76.9% | 79.5% | 9 |
| RB | committee | 1300 | 277 | 21.3% | 44.8% | 58.5% | 153 |
| RB | bell_cow | 113 | 83 | 73.5% | 96.4% | 97.6% | 3 |
| WR | veteran_earner | 424 | 181 | 42.7% | 82.3% | 76.8% | 32 |
| WR | year_2_or_3 | 605 | 101 | 16.7% | 41.6% | 59.4% | 59 |
| WR | committee | 693 | 58 | 8.4% | 6.9% | 53.4% | 54 |
| WR | other | 286 | 20 | 7.0% | 0.0% | 10.0% | 20 |
| TE | other | 799 | 92 | 11.5% | 25.0% | 50.0% | 69 |
| TE | route_hog | 198 | 88 | 44.4% | 79.5% | 76.1% | 18 |

Spec A can tell dual-threat vs pocket (rush yards). It cannot tell a pocket QB about to get 600 attempts, or a WR2 about to inherit 28% targets except via next-man (vacated × *this* player's prior share). Committee WRs with similar ~18% shares look alike.

## 5. Evaluation

Walk-forward baselines on the same holdout rows. Last-year-elite uses prior-year elite flag + prev PPG as a ranker, and empirical P(elite | last-year elite) as a probability. ADP-bin P(elite) is the leave-one-year-out elite rate in positional ADP rank bins.

| Model | Top-N precision | Brier |
|---|---:|---:|
| Spec A (shipped) | 54.8% (592/1080) | 0.1284 |
| ADP top-12/24 | 65.2% (702/1076) | 0.1521 (hard 0/1) |
| ADP-bin empirical P(elite) | 65.0% (702/1080) | 0.1086 |
| Last-year elite | 59.8% (646/1080) | 0.1349 |
| Base rate | — | 0.1707 |
| 5/5 checklist | 69.9% (320/458) | 0.1816 |

### By position

| Pos | A top-N | ADP top-N | Last-year elite | Brier A | Brier ADP-bin | Brier last-year |
|---|---:|---:|---:|---:|---:|---:|
| QB | 55.6% (100/180) | 63.3% (114/180) | 58.9% (106/180) | 0.194 | 0.171 | 0.204 |
| RB | 56.7% (204/360) | 67.5% (243/360) | 60.8% (219/360) | 0.143 | 0.116 | 0.151 |
| WR | 54.2% (195/360) | 64.4% (232/360) | 60.3% (217/360) | 0.110 | 0.094 | 0.114 |
| TE | 51.7% (93/180) | 64.2% (113/176) | 57.8% (104/180) | 0.111 | 0.094 | 0.117 |

### Chalk vs true edge

- ADP elite hits: **702**. Of those, last-year elite (chalk): **530** (75.5%). Breakouts ADP found: **172**.
- Elites A hit that ADP missed: **94**. Elites ADP hit that A missed: **204** (of which last-year elite: **81**).

Chalk = ADP top-N elite who were also elite last year. ADP's ranking edge is mostly re-picking last year's elites, which spec A refuses to do via prev_ppg.

If the goal is draft advantage, the metric is **mispriced league winners** (ADP > 80 and high P(elite)), not same-K precision vs ADP.

## 6. Decision / usage

P(elite) should complement ADP for value detection, not replace it as a ranker. 5/5 is a high-precision badge, not a board order.

- Sleeper rule on spec A (ADP > 80, P(elite) ≥ 0.4, prior games ≥ 12): 30.9% (75/243).
- A top-N names that fail 5/5: **634**. 5/5 names not in A top-N: **12**. Elites A likes that the checklist drops: **277**.
- QB: dual-threat / high-volume pocket / late upside is more realistic than re-ranking ADP's top 12.

Failing one checklist rule should de-prioritize, not zero, a name the logit likes. The checklist is already conservative (high precision, low recall).

## 7. Classification

| Flag | Value |
|---|---|
| Poor calibration (ECE ≥ 0.06) | False |
| Brier better, ranking worse | True |
| Limited history (3-year only) | False |
| WR year-2 recall hole | True |
| QB pocket recall hole | True |
| Top-N gap vs ADP | 10.4 pp |
| Share of ADP hits that are chalk | 75.5% |
| Share of ADP misses under 8 GP | 23.8% |
| Share of elites near PPG cutoff | 19.7% |

**Do not**

- Do not add more context flags, WOPR-for-usage, FP/dropback, era dummies, or extra years expecting top-N to beat ADP.
- Do not replace ADP with P(elite) as the board order.
- Do not add year_2_or_3 as a linear main effect (r ≈ 0).

**Do**

- Treat P(elite) as a calibration / value layer on top of ADP.
- Score sleepers (ADP > 80 & P(elite) ≥ 0.40) and league-winner hit rate, not same-K ranking.
- If touching WR, use a year-2 × usage/YPRR *cohort*, not another usage remix in the main logit.
- QB: ship tiers (dual-threat / high-volume pocket / late upside), not a 1–12 reorder.

---

Re-run: `uv run ppr-engine audit` (needs `output/backtest_predictions.csv` and `data/cache/feature_matrix.parquet`).

