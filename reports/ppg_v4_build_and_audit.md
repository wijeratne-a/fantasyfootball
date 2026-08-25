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

Rookies have no prior PPG. The `assign_cohort` "rookie" slice still contains a handful of rows with a lagged PPG (n=13); those are not the test. The real rookie set is `cohort=rookie` in the OOS file: **n=2,351** player-seasons with no usable prior NFL PPG.

| Position | n | Pos-mean fallback MAE | Component t2 MAE | Improvement |
|---|---:|---:|---:|---:|
| ALL | 2351 | 4.009 | 2.953 | 1.056 |
| QB | 270 | 6.472 | 5.051 | 1.421 |
| RB | 670 | 3.826 | 3.004 | 0.821 |
| WR | 917 | 4.223 | 2.835 | 1.388 |
| TE | 494 | 2.511 | 1.956 | 0.555 |

This is the only place the component model is *required*: prior PPG does not exist. Draft-round × team-budget volume plus shrunk position-mean efficiency beats a positional PPG mean by a wide margin. Route tier 2 vs 3 is a rounding error on rookies (they have no prior NFL routes).

Veteran cohorts (prior PPG defined):

| Cohort | Position | prior MAE | blend t3 | blend t2 | n |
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
| year2_3_wr | WR | 2.927 | 2.835 | 2.844 | 877 |
| te_hierarchy | TE | 2.113 | 2.012 | 2.019 | 329 |
| qb_component | QB | 4.826 | 4.544 | 4.536 | 221 |

Role-change and injury-return are the next-best component use cases after rookies. Year-2/3 WR blend still beats prior PPG, but the margin is smaller (~0.08–0.09).

Year-block bootstrap on **blend_t2 − prior_ppg** (negative = blend better), veterans:

| Position | Δ MAE | 95% CI |
|---|---:|---|
| ALL | −0.219 | [−0.268, −0.167] |
| QB | −0.260 | [−0.358, −0.178] |
| RB | −0.290 | [−0.385, −0.181] |
| WR | −0.213 | [−0.285, −0.141] |
| TE | −0.107 | [−0.150, −0.065] |

All four CIs exclude 0. The blend (not the raw component, not the route-tier swap) is the thing that beats prior PPG.

## 6. TE blocking exclusion and receiving-RB tests

| group | n | tier3_mae | tier2_mae | delta_vs_tier3 | ci_low | ci_high | snap_gt_70_and_tprr_below_median | te_pass_block_excluded_in_tier2 |
|---|---|---|---|---|---|---|---|---|
| te_all | 1380 | 2.3959 | 2.3506 | -0.0448 | -0.1362 | 0.0591 | False | False |
| blocking_te_high_snap_low_tprr | 32 | 3.0448 | 2.8170 | -0.2302 | -0.4026 | -0.0885 | True | False |

Tier 2 still does **not** exclude pass-block snaps. The blocking-TE subgroup (snap-proxy participation >70% and TPRR below the TE median, n=32) shows a **larger** error cut than TE overall (−0.230 vs −0.045), and that subgroup CI excludes 0. That is evidence for the blocking-contamination mechanism, on a small sample. Receiving RBs (n=950) do **not** improve more than RB overall; CI includes 0.

## NGS residual subset

Covered n=1,268 OOS rows (WR/TE sep+YACOE or RB RYOE). On the 1,238 of those with prior PPG: NGS residual MAE 2.97 vs prior 3.19 (CI on Δ excludes 0) but **vs the v4 blend 2.96** — NGS adds nothing once the component blend is present. Coverage is ~12% sep/YACOE and ~4% RYOE. Too small to re-rate a draft board. Missing NGS is left null, never imputed.

## 7. Verdict

Walk-forward `k` (last train year): volume rates typically **k=4**, TD rates **k=12–60** (heavier, as required). Blend weights from nested walk-forward: QB ~0.4, RB ~0.6, WR ~0.5, TE ~0.4. The component model is worth 40–60% of the blend, not ~0.

| Position | Best model | PPG MAE | Improvement vs prior_ppg_only | Route tier used | Ship decision |
|---|---|---:|---:|---|---|
| QB | component_blend_tier2 | 4.140 | 0.260 (CI excludes 0) | n/a (volume-driven) | PPG-MAE gate passed; **not** wired to production |
| RB | component_blend_tier2 | 2.885 | 0.287 (CI excludes 0) | pbp_on_field (≈ snap_proxy) | PPG-MAE gate passed; **not** wired to production |
| WR | component_blend_tier2 | 2.809 | 0.214 (CI excludes 0) | pbp_on_field (≈ snap_proxy) | PPG-MAE gate passed; **not** wired to production |
| TE | component_blend_tier2 | 2.051 | 0.106 (CI excludes 0) | pbp_on_field (≈ snap_proxy) | PPG-MAE gate passed; **not** wired to production |

Rookies (no prior PPG): ship the **component** (draft-round volume + shrunk efficiency) instead of positional-mean fallback. That would change every `no_prior_ppg` / rookie row on a research board; it is still **not** in `ppr-engine pick`.

ppg_v4 is **not** mixed into DraftScore, Spec A, slot policy, or the live queue. V2 already lost a championship MC at slot 1 after winning a prettier ranking metric. A PPG-MAE win is necessary, not sufficient. Next gate if anyone wants promotion: swap only `e_ppg` in the existing championship protocol.

Keep `E[SeasonPPR] = E[PPG|active] × E[GamesActive]` with the existing `e_games` workstream. Veterans in production should keep **prior PPG × e_games** until that title test passes.

Artifacts: `output/ppg_v4_model_comparison.csv`, `output/ppg_v4_cohort_results.csv`, `output/ppg_v4_rookie_results.csv`, `output/route_tier_ablation.csv`, `output/te_blocking_exclusion_test.csv`, `output/receiving_rb_route_tier_test.csv`, `output/ppg_v4_blend_weight_curves.csv`, `output/route_field_relabel_map.csv`, `output/route_tier_feasibility.md`.

