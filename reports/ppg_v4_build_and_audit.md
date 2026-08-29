# PPG v4 build and audit

Research-only `ppg_v4_2026.08.25_research`. Scoring hash `dae0e05e986e5fe0`. Production Spec A, DraftScore, slot policy, overlay gate, and `ppr-engine pick` were **not** modified.

## 1. Isolated PPG-only baseline (the number to beat)

Target is next-season PPG when active. Predictor is prior-season PPG. Same player-seasons as the rest of the veteran table (walk-forward 2011–2025).

| Position | n | MAE | RMSE | Spearman | R² |
|---|---:|---:|---:|---:|---:|
| ALL | 6534 | 3.064 | 4.109 | 0.691 | 0.457 |
| QB | 863 | 4.400 | 5.911 | 0.651 | 0.280 |
| RB | 1843 | 3.172 | 4.189 | 0.675 | 0.409 |
| WR | 2448 | 3.023 | 3.867 | 0.703 | 0.470 |
| TE | 1380 | 2.158 | 2.848 | 0.676 | 0.465 |

Season-total `prior_ppg × e_games` MAE 45.05 is a different metric (games mixed in). Do not compare PPG MAE to that number.

## 2. Is Tier 2 route data available and was it unused?

nflverse `load_participation()` **was already ingested** for league coverage rates and **discarded** at the player-play level. Player-season dropback-on-field rates are now cached (`participation_dropbacks`): available=True n=5247 seasons=[2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025].

**This is not blocker-excluded true routes.** Participation has no pass-block assignment. `route` is the targeted receiver only. Cached `pbp_slim` cannot fill that gap. See `output/route_tier_feasibility.md`.

Tier 1 charted routes: **unavailable**. NGS sep/YACOE/RYOE are tracking residuals on a small subset, not `is_true_route`.

## 3. Tier 3 → Tier 2 isolated PPG MAE (everything else held fixed)

Controlled ablation: same shrinkage, same team budgets, same blend machinery. Only `projected_route_share` / TPRR denominator changes (snap%×dropbacks vs dropback-on-field).

| Position | n | Tier 3 MAE | Tier 2 MAE | Δ (t2−t3) | 95% year-block CI |
|---|---:|---:|---:|---:|---|
| RB | 1843 | 3.016 | 3.004 | -0.013 | [-0.033, 0.000] CI includes 0 — directionally suggestive, not proven |
| WR | 2448 | 3.119 | 3.080 | -0.038 | [-0.112, 0.063] CI includes 0 — directionally suggestive, not proven |
| TE | 1380 | 2.396 | 2.351 | -0.045 | [-0.136, 0.059] CI includes 0 — directionally suggestive, not proven |

## 4. Full component + blend vs prior PPG

| Position | prior MAE | blend t3 MAE | blend t2 MAE | prod e_ppg MAE | median w (t3) | median w (t2) |
|---|---:|---:|---:|---:|---:|---:|
| ALL | 3.064 | 2.849 | 2.846 | 3.263 | 0.47 | 0.47 |
| QB | 4.400 | 4.144 | 4.140 | 5.035 | 0.40 | 0.40 |
| RB | 3.172 | 2.886 | 2.885 | 3.291 | 0.60 | 0.60 |
| WR | 3.023 | 2.813 | 2.809 | 3.128 | 0.50 | 0.50 |
| TE | 2.158 | 2.054 | 2.051 | 2.360 | 0.40 | 0.40 |

If optimal `w` is 0 or ~0.1, the component model adds nothing on that position: keep prior PPG.

## 5. Cohorts where the component model can beat prior PPG

Rookies have no prior PPG. Fallback is train positional-mean PPG vs component volume from draft-round history × position-mean efficiency.

| Cohort | Position | prior/fallback MAE | blend t3 | blend t2 | n |
|---|---|---:|---:|---:|---:|
| veteran_role_change | ALL | 3.036 | 2.827 | 2.821 | 2345 |
| veteran_role_change | QB | 4.832 | 4.491 | 4.484 | 410 |
| veteran_role_change | WR | 3.038 | 2.776 | 2.762 | 1159 |
| veteran_role_change | TE | 2.087 | 2.028 | 2.033 | 773 |
| veteran_stable | ALL | 2.798 | 2.613 | 2.597 | 673 |
| veteran_stable | QB | 3.128 | 3.050 | 3.051 | 205 |
| veteran_stable | WR | 2.928 | 2.693 | 2.677 | 223 |
| veteran_stable | TE | 2.407 | 2.183 | 2.150 | 244 |
| veteran_injury_return | ALL | 3.465 | 3.054 | 3.053 | 120 |
| veteran_injury_return | QB | 4.021 | 3.921 | 3.950 | 27 |
| veteran_injury_return | WR | 3.774 | 3.155 | 3.156 | 60 |
| veteran_injury_return | TE | 2.450 | 2.162 | 2.134 | 33 |
| year2_3_wr | ALL | 2.927 | 2.835 | 2.844 | 877 |
| year2_3_wr | WR | 2.927 | 2.835 | 2.844 | 877 |
| rb_committee | ALL | 3.172 | 2.886 | 2.885 | 1843 |
| rb_committee | RB | 3.172 | 2.886 | 2.885 | 1843 |
| te_hierarchy | ALL | 2.113 | 2.012 | 2.019 | 329 |
| te_hierarchy | TE | 2.113 | 2.012 | 2.019 | 329 |
| qb_component | ALL | 4.826 | 4.544 | 4.536 | 221 |
| qb_component | QB | 4.826 | 4.544 | 4.536 | 221 |

## 6. TE blocking exclusion and receiving-RB tests

| group | n | tier3_mae | tier2_mae | delta_vs_tier3 | ci_low | ci_high | snap_gt_70_and_tprr_below_median | te_pass_block_excluded_in_tier2 |
|---|---|---|---|---|---|---|---|---|
| te_all | 1380 | 2.3959 | 2.3506 | -0.0448 | -0.1362 | 0.0591 | False | False |
| blocking_te_high_snap_low_tprr | 32 | 3.0448 | 2.8170 | -0.2302 | -0.4026 | -0.0885 | True | False |

Tier 2 still does **not** exclude pass-block snaps. If the blocking-TE subgroup does not improve more than TE overall, the mechanism (blocking contamination) is unproven with this proxy.

| group | n | tier3_mae | tier2_mae | delta_vs_tier3 | ci_low | ci_high |
|---|---|---|---|---|---|---|
| rb_all | 1843 | 3.0161 | 3.0039 | -0.0125 | -0.0329 | 0.0000 |
| receiving_rb | 950 | 3.0973 | 3.0905 | -0.0070 | -0.0187 | 0.0000 |

## NGS residual subset

Covered n=1268, MAE=3.007. Coverage is lagged sep/YACOE ~12% and RYOE ~4% of player-seasons — too small to re-rate a full draft board. Missing NGS is left null, never imputed.

## 7. Verdict

| Position | Best model | PPG MAE | Improvement vs prior_ppg_only | Route tier used | Ship decision |
|---|---|---:|---:|---|---|
| QB | component_blend_tier2 | 4.140 | 0.260 | n/a (volume-driven) | research-only; not wired to production |
| RB | component_blend_tier2 | 2.885 | 0.287 | pbp_participation_on_field | research-only; not wired to production |
| WR | component_blend_tier2 | 2.809 | 0.214 | pbp_participation_on_field | research-only; not wired to production |
| TE | component_blend_tier2 | 2.051 | 0.106 | pbp_participation_on_field | research-only; not wired to production |

No production board swap. Current `board_2026.csv` `exp_ppg` / `ppg_prior` stay as they are. If a later gate promotes v4 for a named cohort only, re-score that cohort's `e_ppg` in a research board — not in `ppr-engine pick`.

ppg_v4 is **not** mixed into DraftScore. Keep `E[SeasonPPR] = E[PPG|active] × E[GamesActive]` with the existing `e_games` workstream. If nothing here beats prior PPG with a CI excluding zero, the engine should keep using **prior PPG × e_games** for veterans.

Artifacts: `output/ppg_v4_model_comparison.csv`, `output/ppg_v4_cohort_results.csv`, `output/route_tier_ablation.csv`, `output/te_blocking_exclusion_test.csv`, `output/receiving_rb_route_tier_test.csv`, `output/ppg_v4_blend_weight_curves.csv`, `output/route_field_relabel_map.csv`, `output/route_tier_feasibility.md`.

