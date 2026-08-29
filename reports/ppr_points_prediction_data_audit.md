# PPR points prediction: data, tracking, and measurement audit

*Generated 2026-08-25 17:22 UTC · `ppr_points_prediction_audit_2026.08.25` · scoring `dae0e05e986e5fe0`*

**Production stays unchanged.** Spec A, DraftScore, slot policy, overlay gate, and the live queue are not modified.

## Executive verdict

The engine does **not** forecast full-PPR as football components. It fits an opaque `E[PPG|eligible]` ridge and a separate `E[games]` cell model, then DraftScore uses only a small z(`e_ppg`) δ. The honest veteran points model is still **prior PPG × expected games**.

Largest recurring error source is **conditional PPG / role-volume**, not games: the PPG term is 50% of absolute two-way error. Oracle-perfect games only cuts season MAE from 45.1 to 29.4; oracle-perfect PPG with current e_games would be 26.3.

Inside PPG, **receptions and yards** dominate PPR for WR/TE; those rest on **snap-proxy routes** (mislabeled `route_participation`) rather than charted routes. Touchdowns are noisy. Turnovers should not be a preseason target. V2/V3 already failed the right baselines.

Scoring verified: rec 1.0, rec/rush yd 0.1/0.1, pass yd 0.04, pass TD 4.0, rush/rec TD 6.0/6.0, INT/fum -2.0/-2.0, two-pt 2.0. Hash `dae0e05e986e5fe0`.

## Current pipeline (what forecasts points)

| Output | Formula | Layer | Draft use |
|---|---|---|---|
| Actual PPR | `scoring.ppr_points` on weekly nflverse stats | label | walk-forward only |
| Games | weeks with attempts+carries+targets>0 (else snaps) | label | e_games target |
| `e_ppg` | position ridge on lagged role + prev_ppg | opaque PPG | DraftScore δ z |
| `e_games` | pos × prior-games × exp cells × injury factor | availability | × e_ppg for e_points; VORP uses last-year PPG × health |
| Spec A `p_model` | logit P(elite) | not points | DraftScore α/β |
| ADP | FFC snapshots | market cost | windows, opponents, hybrid slots |
| V2 / baseline / V3 | research | not production | championship-tested, not promoted |

Lineage (points path): `player_weeks` → `ppr_points` / `aggregate_seasons` → lag `prev_*` → `e_ppg_leave_one_year` + `e_games_leave_one_year` → `e_ppg_z` → `draft_score` δ. P(elite) is a parallel logit. Overlay does not write `health_factor` while the gate is off.

## Best honest baseline

| Model | n | Season PPR MAE | RMSE | Spearman | R² |
|---|---:|---:|---:|---:|---:|
| prior_ppg_x_egames | 6534 | 45.05 | 63.01 | 0.70 | 0.50 |
| prior_season_points | 6926 | 45.57 | 65.57 | 0.70 | 0.45 |
| shrunk_prior_x_egames | 6534 | 49.07 | 65.45 | 0.66 | 0.46 |
| component_persist_x_egames | 8872 | 44.09 | 65.49 | 0.58 | 0.40 |
| prod_e_ppg_x_egames | 8872 | 49.71 | 64.61 | 0.57 | 0.42 |
| oracle_games_prior_ppg | 6534 | 29.40 | 43.68 | 0.88 | 0.76 |
| oracle_ppg_e_games | 8872 | 26.34 | 41.57 | 0.92 | 0.76 |
| pos_mean | 8872 | 66.58 | 83.13 | 0.12 | 0.04 |
| adp_bin_empirical | 2500 | 64.42 | 81.63 | 0.45 | 0.17 |

By position, prior PPG × e_games remains the veteran default. Component-rate persistence (last year's rec/yards/TD/turnover mix × e_games) is **tied** with prior PPG on the same n=6534 (MAE ~44.97 vs 45.05) — a useful diagnostic that the mix is already inside last year's PPG, not a new model. The 44.09 on n=8872 includes zero-filled rookies and is not a win.

## Where PPR errors come from

| Slice | n | Season MAE | \|PPG term\| | \|games term\| | Rec MAE | Yards MAE | TD MAE | TO MAE | Oracle games MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ALL / ALL | 6534 | 45.05 | 29.40 | 29.19 | 11.59 | 24.10 | 14.15 | 1.96 | 29.40 |
| ALL / contingent_rb | 1753 | 43.51 | 29.99 | 26.66 | 10.24 | 24.82 | 13.24 | 1.15 | 29.99 |
| ALL / other | 125 | 37.01 | 20.42 | 27.58 | 13.03 | 17.50 | 8.80 | 0.45 | 20.42 |
| ALL / qb_component | 221 | 39.38 | 22.37 | 24.43 | 0.16 | 28.54 | 17.64 | 7.20 | 22.37 |
| ALL / rb_committee | 78 | 84.45 | 57.95 | 69.92 | 14.75 | 47.94 | 29.36 | 2.15 | 57.95 |
| ALL / te_hierarchy | 329 | 26.31 | 16.95 | 16.05 | 9.71 | 11.22 | 7.38 | 0.31 | 16.95 |
| ALL / veteran_injury_return | 120 | 59.98 | 37.37 | 42.90 | 13.77 | 31.33 | 20.02 | 3.35 | 37.37 |
| ALL / veteran_role_change | 2345 | 45.38 | 28.71 | 29.46 | 12.15 | 23.82 | 14.15 | 2.24 | 28.71 |
| ALL / veteran_stable | 673 | 55.40 | 35.31 | 43.50 | 12.34 | 29.54 | 20.88 | 3.95 | 35.31 |
| ALL / year2_3_wr | 877 | 43.62 | 29.83 | 23.49 | 15.09 | 20.92 | 11.13 | 0.63 | 29.83 |
| QB / ALL | 863 | 63.74 | 33.96 | 46.98 | 0.19 | 43.77 | 29.38 | 9.65 | 33.96 |
| RB / ALL | 1843 | 45.14 | 31.06 | 28.43 | 10.42 | 25.71 | 13.89 | 1.20 | 31.06 |
| TE / ALL | 1380 | 32.44 | 21.47 | 20.22 | 12.31 | 13.80 | 9.33 | 0.51 | 21.47 |
| WR / ALL | 2448 | 45.50 | 31.01 | 28.54 | 16.09 | 21.75 | 11.68 | 0.64 | 31.01 |

Reconstruction of scored components from `sum_*` vs stored `ppr_pts` is in `reconstruction_mae` (should be near zero). The model does **not** predict those components.

## Core bottleneck

Ordered: **(1) player role / volume (routes, targets, touches)** mismeasured with snap proxies; **(2) opaque target** (direct PPG ridge instead of components + prior-PPG residual); **(3) cohort heterogeneity** (V3 proved pooled residual features fail); **(4) games/availability** real but secondary; **(5) TD volatility**; **(6) turnovers** not worth preseason features.

## Route/role truth

`route_participation` = offense snap %. `tprr`/`yprr` divide by snap% × team dropbacks. TE pass-blocking is not excluded. True routes, alignment, route tree, first-read, and pass-block rate are **absent**.

## Tracking already in cache but not in the points model

- **ff_opportunity** weekly `receptions_exp`, `rec_yards_gained_exp`, `rec_touchdown_exp` (2010–2025): used only to overwrite seasonal xFP.
- **NGS** separation / YACOE / RYOE / time-to-throw (2016+): lagged into the matrix, **not** in `e_ppg`. Coverage is thin (~12% sep, ~4% RYOE).
- **depth_charts**: ingested, unused in e_ppg.
- **pfr_advstats**: ingest cache is **empty** (0 rows).

## Top five investments

1. **True charted routes** (paid, PIT-gated) for WR/TE/blocking TE — only if as-of history exists.
2. **Component model** from ff_opportunity + PBP budgets vs persist-component and prior PPG (data already here).
3. **Availability PIT snapshots** — do not revive untested overlay haircuts.
4. **Cohort residual ΔPPG** after better role data; keep the three-way V3 gate.
5. **NGS efficiency residual** on the covered 2016+ subset only; never impute missing as zero.

## Do not add

- More binary coach/schedule/OL flags into a pooled ridge.
- Current CB/coverage as preseason points boosts.
- ADP as a raw points target.
- Untested injury haircuts.
- Media takes.
- Scraping NGS.com or PFF without a license.

## Promotion

A dataset/model may change the live board only if it has lineage, authorized use, PIT snapshots, coverage, **OOS win vs prior PPG × e_games**, calibration, **neutral/better championship MC** (swap only `e_ppg`), a version hash, and an explainable failure mode. Otherwise: research_only / weekly_only / rejected.

Draft-day tool remains `ppr-engine pick`.

