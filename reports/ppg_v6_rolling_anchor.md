# PPG v6a — 3-year rolling PPG anchor + ensemble gap

Research-only `ppg_v6a_rolling3_2026.08.25_research`. Scoring hash `dae0e05e986e5fe0`.
Production Spec A, DraftScore, slot policy, overlay gate, and `ppr-engine pick` were **not** modified.

## 0. What is not a projection method

**ADP is not a projection.** It is the average pick position across mock/real drafts (crowd behavior). Walter Football and similar expert lists are one person's ranking, not a statistical model. There is nothing there to reverse-engineer.
Real closed-source competition is systems that output **points**: PFF (game script → volume → matchup-split efficiency → distribution), FantasyPros consensus *grading* (3-year rolling production as the accuracy yardstick), independent ML builders.
Open method not tried before this thread: recency-and-context-weighted ensemble of **public point projections**. That experiment is **blocked** on data — see `output/ppg_v6_ensemble_data_gap.md`. This run does **not** substitute ADP or ECR.

## 1. Isolated PPG MAE (same veteran population as v4)

Target = next-season PPG when active. `prior_1y` is last season only (v4's Stage 4 anchor). Rolling uses up to three prior seasons, skip-missing. Δ = MAE(model) − MAE(ref); negative means the model is better. CI including 0 = **not proven**.

| Model | ALL MAE | n | Δ vs 1y prior | CI |
|---|---:|---:|---:|---|
| prior_1y | 3.064 | 6534 | — | — |
| roll_equal | 2.993 | 6534 | -0.072 [-0.109, -0.035] excludes_zero |
| roll_games | 3.004 | 6534 | -0.062 [-0.109, -0.017] excludes_zero |
| roll_recency | 2.928 | 6534 | -0.137 [-0.174, -0.103] excludes_zero |
| ppg_v4_blend | 2.846 | 6534 | -0.219 [-0.268, -0.167] excludes_zero |

Best isolated anchor on ALL veterans: **roll_recency**.
Isolated 3-year rolling **beats 1-year prior** (CI excludes 0). Isolated rolling still **loses to the v4 blend** on ALL MAE — replacing the prior *term inside* the frozen-w v4 blend is the Stage 1 swap that goes to championship.

### Cohorts the 3-year average is supposed to help

| Cohort | prior_1y MAE | roll_equal | roll_games | roll_recency | n (equal) |
|---|---:|---:|---:|---:|---:|
| veteran_stable | 2.798 | 2.836 | 2.756 | 2.701 | 673 |
| veteran_injury_return | 3.465 | 3.157 | 3.324 | 3.154 | 120 |
| has_3_prior_seasons | 3.147 | 3.043 | 3.075 | 2.948 | 3473 |
| veteran_all | 3.064 | 2.993 | 3.004 | 2.928 | 6534 |

Caveat: equal-weight 3-year is **proven worse** than 1-year on veteran_stable TE (Δ 0.173, n=244). Recency is the isolated default for a reason.

Injury-return isolated rolling looks better (recency MAE 3.154 vs prior 3.465) but the year-block CI includes 0 (n=120). The hybrid vs v4 on that slice is reported below.


FantasyPros draft-relevant cutoffs (top-18 QB / top-72 RB / top-36 WR / top-12 TE on **prior-season PPG rank**). Δ is recency-weighted 3-year vs 1-year prior:

| Slice | prior_1y | roll_recency | Δ vs 1y | CI |
|---|---:|---:|---:|---|
| fp_cutoff_QB18 | 3.917 | 3.411 | -0.505 [-0.713, -0.300] excludes_zero |
| fp_cutoff_RB72 | 3.790 | 3.659 | -0.132 [-0.222, -0.045] excludes_zero |
| fp_cutoff_WR36 | 3.494 | 3.219 | -0.275 [-0.444, -0.103] excludes_zero |
| fp_cutoff_TE12 | 3.021 | 2.803 | -0.222 [-0.416, -0.040] excludes_zero |

8-team draft-relevant cutoffs (top-8 QB / top-24 RB / top-24 WR / top-8 TE):

| Slice | prior_1y | roll_recency | Δ vs 1y | CI |
|---|---:|---:|---:|---|
| eight_team_cutoff_QB8 | 4.345 | 3.501 | -0.844 [-1.164, -0.521] excludes_zero |
| eight_team_cutoff_RB24 | 4.366 | 3.959 | -0.409 [-0.652, -0.123] excludes_zero |
| eight_team_cutoff_WR24 | 3.554 | 3.238 | -0.316 [-0.512, -0.107] excludes_zero |
| eight_team_cutoff_TE8 | 3.208 | 2.921 | -0.289 [-0.570, -0.030] excludes_zero |

### v4 component + rolling anchor (frozen v4 `w`, only the prior term changes)

v4 blend ALL MAE = 2.846 (reference). Championship arm = lowest hybrid MAE (`v4_blend_with_roll_games`).

| Model | ALL MAE | Δ vs v4 blend | CI |
|---|---:|---:|---|
| v4_blend_with_roll_equal | 2.783 | -0.064 [-0.085, -0.043] excludes_zero |
| v4_blend_with_roll_games | 2.776 | -0.071 [-0.098, -0.048] excludes_zero |
| v4_blend_with_roll_recency | 2.776 | -0.071 [-0.089, -0.053] excludes_zero |

## 2. Championship Monte Carlo

Same protocol as v4/v5: 8-team snake, 400 draws, seed 2026, e_ppg swap only. Variants: production, v4 blend, **v4 frozen-w blend with the prior term replaced by games-weighted 3-year rolling**. Isolated rolling-only is reported above; it is not the championship arm because it still loses isolated MAE to v4. Opponent robustness was not re-run this pass. **PPG-MAE CI is not a title result.**

| Variant | P(title) | Δ vs production | Δ vs v4 | slot-1 P(title) |
|---|---:|---|---|---:|
| production | 0.1194 | n/a | n/a | 0.1957 |
| v4 | 0.1309 | 0.0115 [-0.0128, 0.0488] | n/a | 0.1945 |
| roll3 | 0.1276 | 0.0082 [-0.0288, 0.0560] | -0.0033 [-0.0302, 0.0319] | 0.2123 |
| adp | 0.1246 | n/a | n/a | n/a |

Championship Δ vs production CI **includes 0 or is not strictly positive** — not proven as a title improvement.
Championship Δ vs v4 CI **includes 0**.

## 3. Ensemble of public projections

**Not run.** No historical CBS/ESPN/NumberFire/etc. point-projection snapshots in cache. See `output/ppg_v6_ensemble_data_gap.md`.

## 4. PFF-style player vs context efficiency

Not run in this pass. PFF models YBC from team run-blocking × opponent run-D, and YAC mostly as player skill, then builds an outcome distribution (PFF+ grades, expected snaps, SOS, teammate quality). That is a smarter *split* of efficiency, not more play-level fields. This repo has `ol_upgrade_proxy` only — not PFF OL/DL grades. Do not fake the split.

## 5. Verdict: `mae_pass_keep_production`

Ship requires beating 1-year prior on isolated PPG MAE (CI excludes 0) **and** championship Δ vs production CI entirely above 0. Isolated rolling beating prior without the hybrid beating v4 would still be a lateral move. A proven MAE win that fails the title CI keeps production e_ppg.

To unblock the ensemble: ingest dated preseason **point** projections from ≥3 sources across 2011–2025, then weight by rolling MAE (softmax over negative error, recency boost, floor so no source zeros out). Context buckets (dome/weather, spread/total) are a later split, not a prerequisite for the first MAE/championship gate.
