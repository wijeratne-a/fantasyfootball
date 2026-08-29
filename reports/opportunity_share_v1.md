# opportunity_share_v1 (research only)

Generated 2026-08-29 04:15 UTC. `opportunity_share_v1_2026.08.28`. Scoring lock `ppr_8team_v1` / `dae0e05e986e5fe0`.

**Disposition: not promoted. Registry status `blocked`.** Pick-eligible: **no**. `weekly_asof_pit_incomplete; lagged_eval_is_research_only; ci_upper_not_lt_0_vs_prior_ppg_x_bins`.

This candidate is **research only**. It must not be used as a production board, pick, or approved forecast identity. `opportunity_share_v1` cannot become pick-eligible without a later registry flip, PIT source, walk-forward CI win, and `promotion.evaluate()`.

## Candidate

Opportunity / role first, then convert to PPR via locked scoring. **One role variable per position** (not a combined volume block, not stacked onto `prev_ppg`):

| Position | Role variable | Notes |
|---|---|---|
| QB | `prev_rush_share` | Prior rushing-attempt share. Passing sits in the OLS intercept. |
| RB | `prev_target_share` | Collinearity vs the unused share: VIF target-vs-carry=1.74. lower_or_tied_vif_vs_prev_ppg target=2.38 carry=3.23 |
| WR | `prev_target_share` | Charted routes remain **blocked** (`BLK-charted-routes-replace-snap-proxy`). |
| TE | `prev_target_share` | Same. Snap-proxy routes are not used. |

Conversion: expanding-window OLS of locked-scoring PPG on intercept + the one share, then × **production bins** `e_games`. No calibrated P10/P90. No FSE/YouTube numerics.

This is not `REJ-volume-on-prior-ppg` (that stacked shares onto `prev_ppg` under L2 and lost, MAE 47.84).

## Data

Weekly historic snap / carry / target share / team pass-rush / RZ tables exist in cache as **season+week rows** but **lack row-level availability_date and source_timestamp**. Same-season weeks are leakage. File mtime is not freshness.

Weekly as-of complete: **False**. Reason: `snap_counts:no_asof; snap_counts:not_pit; player_weeks:no_asof; player_weeks:not_pit; pbp_slim:no_asof; pbp_slim:not_pit`.

Lagged `feature_matrix` `prev_*` columns **are** PIT for forecasting season T from T-1. Evaluation uses those columns with that caveat. Empty 2026 injuries ≠ healthy. Depth charts max 2024 ≠ 2026 truth.

See `output/opportunity_share_v1_source_manifest.json` and `output/opportunity_share_v1_source_audit.csv`.

## Pre-registered failure slices

1. `wr_te_matched_prior_ppg_divergent_target_share` — WR/TE in the same prior-PPG quintile with different prior target shares.
2. `mobile_qb_high_prior_rush_share` — QBs at/above median prior rush share.
3. `missed_games_stable_opportunity` — actual games ≤ 14 with prior role share ≥ median.

## Walk-forward vs incumbent `prior_ppg_x_bins`

Incumbent published veteran MAE **45.05** (n=6534). e_games held at production bins.

| Metric | opportunity_share_v1 | incumbent |
|---|---:|---:|
| n (veterans with a role prediction) | 6148 | 6534 |
| Season-PPR MAE | 54.70 | 46.44 |
| Median AE | 42.83 | — |
| Bias (pred − actual) | 1.22 | — |
| Spearman | 0.598 | — |
| Top-12 precision | 0.083 | — |
| Top-24 precision | 0.208 | — |
| Δ MAE vs incumbent (year-block bootstrap) | 8.21 | 0 |
| Δ CI | [6.24, 11.16] | — |
| CI hi < 0 (eligible-for-promotion bar) | **False** | — |

### Per position

| Pos | n | MAE | Incumbent MAE |
|---|---:|---:|---:|
| QB | 729 | 84.44 | 69.24 |
| RB | 1726 | 56.89 | 46.81 |
| WR | 2359 | 53.37 | 46.60 |
| TE | 1334 | 37.94 | 33.22 |

### Failure slices

| Slice | n | MAE | Incumbent MAE | Definition |
|---|---:|---:|---:|---|
| wr_te_matched_prior_ppg_divergent_target_share | 3693 | 47.80 | 41.77 | same prior-PPG quintile, split by prior target share vs within-quintile median |
| mobile_qb_high_prior_rush_share | 365 | 90.34 | 77.35 | QB prev_rush_share >= median (0.0162) |
| missed_games_stable_opportunity | 1546 | 55.44 | 51.64 | actual games<=14 and prior role share >= population median |

### VIF (role features vs prev_ppg; not stacked)

| Feature | VIF | n |
|---|---:|---:|
| prev_target_share | 1.88 | 3028 |
| prev_rush_share | 1.43 | 3028 |
| prev_ppg | 2.26 | 3028 |

## Eligibility / promotion

Must beat incumbent with **CI upper < 0** to even be *eligible* for promotion. This run: **False**.

Even a CI win would **not** auto-promote. Registry remains honest. No production board or pick was written from this candidate.

## Residual risks

- Weekly as-of opportunity store still missing.
- QB arm cannot see passing-attempt share by design (one variable: rush share).
- RB unused share is not in the arm; collinearity with `prev_ppg` is high either way.
- Uncalibrated intervals were not attached and are not confidence.
