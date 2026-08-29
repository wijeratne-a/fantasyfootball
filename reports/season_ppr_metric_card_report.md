# Season-PPR metric card

Generated 2026-08-27T19:23:23.806121+00:00 · scoring `dae0e05e986e5fe0` · season_ppr_card_2026.08.27.

## Constraint

This is a **measurement tool**, not a live `e_points` swap. Spec A, DraftScore, slot policy, `ppr-engine pick`, overlay `production=false`, and `apply_2026.py` were not modified. `promotion.evaluate()` remains the only path onto those surfaces. P3–P6 and DraftScore availability-weighting were not started.

Every arm holds `e_games` at **walk-forward production bins**. P1 already closed the games-model question. No fifth arm, no hazard, no new feature.

## The incumbent

**Incumbent = `prior_ppg_x_bins` (prior-year PPG × production bins).** Published veteran MAE **45.05** (n=6,534). Fresh card veteran MAE **45.05** (n=6534).

Current production reconstruction (`ridge_x_bins`) published **49.71**. Fresh card veteran MAE **49.33**. **Production has never beaten the correct naive baseline.** Comparing a new candidate to 49.71 is forbidden in this module; deltas are vs prior × bins.

Full-population incumbent n=6534 MAE 45.05. Full-population ridge n=8872 MAE 49.71 (ridge can score rookies that prior_ppg cannot; those are different populations — labeled). Do not read full-pop v4/v6a MAE ~42 as beating 45.05: that n includes rookies the incumbent cannot score. The veteran-only table is the verdict against 45.05.

## Part 1–2 — Metric card (ALL / ALL)

### Veteran-only (the 45.05 population: `prior_ppg` defined)

| Arm | n | MAE | RMSE | Spearman | R² | Δ vs incumbent | CI | oracle-games MAE | oracle-PPG MAE | beats incumbent? |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| `prior_ppg_x_bins` | 6534 | 45.05 | 63.01 | 0.70 | 0.50 | 0.000 | [+0.000, +0.000] | 29.40 | 27.55 | incumbent |
| `v4_blend_x_bins` | 6534 | 45.04 | 63.59 | 0.69 | 0.49 | -0.016 | [-0.303, +0.289] | 27.99 | 27.55 | no |
| `v6a_hybrid_x_bins` | 6534 | 45.00 | 63.18 | 0.70 | 0.49 | -0.063 | [-0.446, +0.362] | 27.01 | 27.55 | no |
| `ridge_x_bins` | 6534 | 49.33 | 65.22 | 0.66 | 0.46 | 4.250 | [+2.754, +6.657] | 28.30 | 27.55 | no |

### Full walk-forward population (arm-defined rows)

| Arm | n | MAE | RMSE | Spearman | R² | Δ vs incumbent | CI | oracle-games MAE | oracle-PPG MAE | beats incumbent? |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| `prior_ppg_x_bins` | 6534 | 45.05 | 63.01 | 0.70 | 0.50 | 0.000 | [+0.000, +0.000] | 29.40 | 27.55 | incumbent |
| `v4_blend_x_bins` | 8872 | 42.43 | 61.79 | 0.66 | 0.47 | -0.016 | [-0.303, +0.289] | 26.13 | 26.34 | no |
| `v6a_hybrid_x_bins` | 8872 | 42.40 | 61.48 | 0.66 | 0.47 | -0.063 | [-0.446, +0.362] | 25.41 | 26.34 | no |
| `ridge_x_bins` | 8872 | 49.71 | 64.61 | 0.57 | 0.42 | 4.250 | [+2.754, +6.657] | 27.74 | 26.34 | no |

Oracle-perfect-games MAE = rate error with games at truth (`arm_ppg × actual_games`). Oracle-perfect-PPG MAE = games error with rate at truth (`actual_ppg × bins`). The second is shared across arms because games source is always bins. No arm is expected to approach the veteran ceilings (oracle-games 29.40 / oracle-PPG 27.55). The published 26.34 oracle-PPG figure is the full-population number (n=8,872), not the veteran ceiling. Beating 45.05 is not near-perfect accuracy.

### By position (veteran-only)

| Arm | Pos | n | MAE | Δ | CI | beats? |
|---|---|---:|---:|---:|---|---|
| `prior_ppg_x_bins` | QB | 863 | 63.74 | 0.000 | [+0.000, +0.000] | incumbent |
| `prior_ppg_x_bins` | RB | 1843 | 45.14 | 0.000 | [+0.000, +0.000] | incumbent |
| `prior_ppg_x_bins` | WR | 2448 | 45.50 | 0.000 | [+0.000, +0.000] | incumbent |
| `prior_ppg_x_bins` | TE | 1380 | 32.44 | 0.000 | [+0.000, +0.000] | incumbent |
| `v4_blend_x_bins` | QB | 863 | 63.73 | -0.005 | [-0.391, +0.458] | no |
| `v4_blend_x_bins` | RB | 1843 | 45.10 | -0.059 | [-0.564, +0.559] | no |
| `v4_blend_x_bins` | WR | 2448 | 45.50 | 0.000 | [-0.596, +0.565] | no |
| `v4_blend_x_bins` | TE | 1380 | 32.46 | 0.010 | [-0.439, +0.412] | no |
| `v6a_hybrid_x_bins` | QB | 863 | 64.17 | 0.417 | [-0.477, +1.254] | no |
| `v6a_hybrid_x_bins` | RB | 1843 | 44.88 | -0.277 | [-1.021, +0.549] | no |
| `v6a_hybrid_x_bins` | WR | 2448 | 45.59 | 0.075 | [-0.502, +0.740] | no |
| `v6a_hybrid_x_bins` | TE | 1380 | 32.15 | -0.311 | [-0.943, +0.354] | no |
| `ridge_x_bins` | QB | 863 | 72.93 | 9.158 | [+6.586, +12.097] | reverses |
| `ridge_x_bins` | RB | 1843 | 49.05 | 3.865 | [+2.061, +6.841] | reverses |
| `ridge_x_bins` | WR | 2448 | 49.04 | 3.514 | [+1.939, +5.808] | reverses |
| `ridge_x_bins` | TE | 1380 | 35.46 | 3.005 | [+1.539, +4.971] | reverses |

### By cohort (veteran-only, position=ALL)

| Arm | Cohort | n | MAE | Δ | CI | beats? |
|---|---|---:|---:|---:|---|---|
| `prior_ppg_x_bins` | rookie | 13 | 27.76 | 0.000 | [+0.000, +0.000] | incumbent |
| `prior_ppg_x_bins` | year2_3_wr | 877 | 43.62 | 0.000 | [+0.000, +0.000] | incumbent |
| `prior_ppg_x_bins` | contingent_rb | 1753 | 43.51 | 0.000 | [+0.000, +0.000] | incumbent |
| `prior_ppg_x_bins` | rb_committee | 78 | 84.45 | 0.000 | [+0.000, +0.000] | incumbent |
| `prior_ppg_x_bins` | veteran_injury_return | 120 | 59.98 | 0.000 | [+0.000, +0.000] | incumbent |
| `prior_ppg_x_bins` | veteran_role_change | 2345 | 45.38 | 0.000 | [+0.000, +0.000] | incumbent |
| `prior_ppg_x_bins` | veteran_stable | 673 | 55.40 | 0.000 | [+0.000, +0.000] | incumbent |
| `prior_ppg_x_bins` | te_hierarchy | 329 | 26.31 | 0.000 | [+0.000, +0.000] | incumbent |
| `prior_ppg_x_bins` | qb_component | 221 | 39.38 | 0.000 | [+0.000, +0.000] | incumbent |
| `v4_blend_x_bins` | rookie | 13 | 23.72 | — | — | no |
| `v4_blend_x_bins` | year2_3_wr | 877 | 43.93 | 0.293 | [-0.459, +1.085] | no |
| `v4_blend_x_bins` | contingent_rb | 1753 | 43.52 | 0.001 | [-0.469, +0.549] | no |
| `v4_blend_x_bins` | rb_committee | 78 | 84.51 | -0.115 | [-4.533, +4.204] | no |
| `v4_blend_x_bins` | veteran_injury_return | 120 | 61.51 | 1.410 | [-3.298, +4.999] | no |
| `v4_blend_x_bins` | veteran_role_change | 2345 | 45.10 | -0.292 | [-0.746, +0.190] | no |
| `v4_blend_x_bins` | veteran_stable | 673 | 55.84 | 0.435 | [-0.343, +1.254] | no |
| `v4_blend_x_bins` | te_hierarchy | 329 | 26.23 | -0.088 | [-0.959, +0.745] | no |
| `v4_blend_x_bins` | qb_component | 221 | 38.57 | -0.796 | [-2.054, +0.307] | no |
| `v6a_hybrid_x_bins` | rookie | 13 | 33.74 | — | — | no |
| `v6a_hybrid_x_bins` | year2_3_wr | 877 | 44.18 | 0.528 | [-0.285, +1.401] | no |
| `v6a_hybrid_x_bins` | contingent_rb | 1753 | 43.24 | -0.270 | [-0.935, +0.533] | no |
| `v6a_hybrid_x_bins` | rb_committee | 78 | 84.56 | -0.152 | [-6.199, +5.482] | no |
| `v6a_hybrid_x_bins` | veteran_injury_return | 120 | 59.25 | -0.814 | [-5.462, +2.469] | no |
| `v6a_hybrid_x_bins` | veteran_role_change | 2345 | 44.83 | -0.559 | [-1.205, +0.176] | no |
| `v6a_hybrid_x_bins` | veteran_stable | 673 | 56.52 | 1.082 | [-0.408, +2.450] | no |
| `v6a_hybrid_x_bins` | te_hierarchy | 329 | 25.94 | -0.398 | [-1.534, +0.652] | no |
| `v6a_hybrid_x_bins` | qb_component | 221 | 40.64 | 1.246 | [-0.986, +3.042] | no |
| `ridge_x_bins` | rookie | 13 | 36.95 | — | — | no |
| `ridge_x_bins` | year2_3_wr | 877 | 46.92 | 3.274 | [+1.200, +5.994] | reverses |
| `ridge_x_bins` | contingent_rb | 1753 | 47.08 | 3.547 | [+2.118, +5.731] | reverses |
| `ridge_x_bins` | rb_committee | 78 | 94.99 | 9.760 | [-4.366, +27.483] | no |
| `ridge_x_bins` | veteran_injury_return | 120 | 61.84 | 1.795 | [-1.131, +3.799] | no |
| `ridge_x_bins` | veteran_role_change | 2345 | 48.77 | 3.347 | [+1.745, +5.411] | reverses |
| `ridge_x_bins` | veteran_stable | 673 | 60.25 | 4.826 | [+2.809, +7.038] | reverses |
| `ridge_x_bins` | te_hierarchy | 329 | 31.50 | 5.186 | [+2.646, +8.377] | reverses |
| `ridge_x_bins` | qb_component | 221 | 57.49 | 18.174 | [+11.809, +26.013] | reverses |

CSV: `output/season_ppr_metric_card.csv`.

## Part 2.2 — Who beats the incumbent

Veteran-only, overall, CI excludes zero in the candidate's favor: **none**.

Full population, overall: **none**.

Positional/cohort reversals (Δ CI favors the incumbent): **ridge_x_bins / QB, ridge_x_bins / RB, ridge_x_bins / WR, ridge_x_bins / TE, ridge_x_bins / year2_3_wr, ridge_x_bins / contingent_rb, ridge_x_bins / veteran_role_change, ridge_x_bins / veteran_stable, ridge_x_bins / te_hierarchy, ridge_x_bins / qb_component**.

A CI that includes zero is a **no**, not a reversal. Reversal requires the Δ CI lower bound > 0. A pooled win that hides a positional loss is not a real win. Same scrutiny as P1's WR regression.

Cohort concentration (veteran_only, CI includes 0 unless listed as a reversal): v4's closest unproven edge is `qb_component` (Δ −0.80); it is point-worse on `year2_3_wr` / `veteran_injury_return` / `veteran_stable`. v6a's point-better slices (`contingent_rb`, `veteran_role_change`, `te_hierarchy`) are not a pooled win, and the arm is point-worse on `veteran_stable` (Δ +1.08), `year2_3_wr` (Δ +0.53), `qb_component` (Δ +1.25), and the n=13 `rookie` slice (33.74 vs 27.76). v6a's advantage is not "entirely from veteran_stable" — that cohort is where it loses on the point estimate.

## Part 2.3 — Isolated PPG win × real games uncertainty

v4 (2.846) and v6a (2.776) win isolated PPG MAE vs prior (3.064). That does not imply a season-PPR win after multiplying by bins. Table: PPG Δ vs prior, then season-PPR Δ vs prior × bins, overall and by actual-games bucket (P1 WR mechanism analogue).

```
              arm       slice    n  ppg_mae_arm  ppg_mae_incumbent  ppg_delta  season_ppr_mae_arm  season_ppr_mae_incumbent  season_ppr_delta  mean_games  mean_prior_ppg
  v4_blend_x_bins         ALL 6534     2.846206           3.064097  -0.217891           45.043317                 45.050141         -0.006824    9.658861        7.451288
  v4_blend_x_bins   games_0-4 1555     2.954694           3.237414  -0.282720           29.982119                 32.773103         -2.790984    2.261736        4.174575
  v4_blend_x_bins   games_5-8 1182     2.546297           2.987010  -0.440713           29.762661                 35.326288         -5.563627    6.458545        5.595725
  v4_blend_x_bins  games_9-12 1200     2.507776           2.859329  -0.351553           33.005381                 36.539825         -3.534443   10.547500        7.291316
  v4_blend_x_bins games_13-15 1363     2.922303           3.054906  -0.132603           51.359775                 48.112063          3.247712   14.148202        9.206424
  v4_blend_x_bins games_16-17 1234     3.241822           3.128810   0.113012           83.388609                 74.728720          8.659889   16.222853       11.574694
v6a_hybrid_x_bins         ALL 6534     2.775517           3.064097  -0.288580           45.003892                 45.050141         -0.046248    9.658861        7.451288
v6a_hybrid_x_bins   games_0-4 1555     3.022828           3.237414  -0.214586           31.768838                 32.773103         -1.004265    2.261736        4.174575
v6a_hybrid_x_bins   games_5-8 1182     2.445075           2.987010  -0.541934           29.356043                 35.326288         -5.970245    6.458545        5.595725
v6a_hybrid_x_bins  games_9-12 1200     2.354773           2.859329  -0.504556           31.521776                 36.539825         -5.018049   10.547500        7.291316
v6a_hybrid_x_bins games_13-15 1363     2.799785           3.054906  -0.255121           50.696389                 48.112063          2.584326   14.148202        9.206424
v6a_hybrid_x_bins games_16-17 1234     3.162735           3.128810   0.033925           83.493304                 74.728720          8.764584   16.222853       11.574694
     ridge_x_bins         ALL 6534     3.263490           3.064097   0.199393           49.330685                 45.050141          4.280544    9.658861        7.451288
     ridge_x_bins   games_0-4 1555     4.470324           3.237414   1.232911           47.038951                 32.773103         14.265848    2.261736        4.174575
     ridge_x_bins   games_5-8 1182     3.243999           2.987010   0.256989           38.327940                 35.326288          3.001652    6.458545        5.595725
     ridge_x_bins  games_9-12 1200     2.648811           2.859329  -0.210518           33.148061                 36.539825         -3.391764   10.547500        7.291316
     ridge_x_bins games_13-15 1363     2.680314           3.054906  -0.374592           46.999558                 48.112063         -1.112505   14.148202        9.206424
     ridge_x_bins games_16-17 1234     3.003273           3.128810  -0.125538           81.069230                 74.728720          6.340510   16.222853       11.574694
```

Mechanism: v4 and v6a **do** keep a PPG MAE edge overall (−0.22 / −0.29). After × bins, season-PPR Δ collapses to about **0** (CI includes 0). The PPG win is concentrated on players who actually played **0–12 games**; on **13–17** (healthy, high prior-PPG) both hybrids **lose** season-PPR to prior × bins (v4 +3.2 / +8.7; v6a +2.6 / +8.8). Isolated rate wins on the low-games tail do not survive contact with the games that dominate season totals. Same shape as P1's WR finding, on the rate side instead of the games side.

CSV: `output/season_ppr_ppg_survival.csv`.

## Part 3 — Verification

### 3.1 Isolated PPG MAE on current codebase

Feature-matrix vs OOS: n=8872, games max|Δ|=0.0, ppg max|Δ|=3.552713678800501e-15, stable=True. P0/P1 did not shift these labels.

```
    model    n  ppg_mae  published_ppg_mae  abs_drift  stable
prior_ppg 6534 3.064097              3.064   0.000097    True
    ridge 6534 3.263490              3.263   0.000490    True
       v4 6534 2.846206              2.846   0.000206    True
      v6a 6534 2.775517              2.776   0.000483    True
```

Published: prior 3.064, ridge 3.263, v4 2.846, v6a 2.776. Drift > 0.05 would have been investigated before scoring the card.

### 3.2 Oracle ceilings

Veteran n=6534: oracle-games MAE 29.40 (published 29.40 on veterans, stable=True). Veteran oracle-PPG MAE 27.55. Full-pop n=8872 oracle-PPG MAE 26.34 (published 26.34 was this full-pop figure labeled n=6,534 in the original audit — the CSV recomputes 26.34 on n=8,872, not on veterans). Published-as-full-pop match=True.

### 3.3 Jefferson 2026 spot-check

Live board `e_games` is the post-never-listed-fill cell (**14.233**), not the stale `ppg_v4_board_2026.csv` e_games (11.57) that still reflects the pre-fix 11.57 / 143-point identity. Ridge × current bins must reproduce **176.4**.

| Arm | PPG | × e_games 14.233 | Season PPR |
|---|---:|---:|---:|
| ridge × bins (live) | 12.391 | 176.36 | match 176.4 = **True** |
| prior_ppg × bins (incumbent) | 11.853 | 168.70 | |
| v4_blend × bins | 11.284 | 160.61 | |
| v6a_hybrid × bins | 13.081 | 186.18 | |

### 3.4 Test suite

Required: `uv run pytest tests/ -v` must be green before this report is treated as final. Isolation tests in `tests/test_season_ppr_card.py` lock the incumbent to prior_ppg × bins, forbid a fifth/hazard arm, require oracle columns on every scored row, and assert `season_ppr_card.py` does not import `pick_dispatch`.

**Result (2026-08-27):** `uv run pytest tests/ -q` → **136 passed**, 144 warnings (`ConstantInputWarning` on Spearman of constant toy slices) in 42.80s. Green.

## Part 4 — What promotion would mean

This card is about the **display** identity `e_points = e_ppg × e_games`. DraftScore δ is `e_ppg_z`. P1 proved a column the picker does not read cannot move titles (structural zero). Two different promotions exist and must not be conflated:

1. **Pick-priority promotion** of a rate model (swap live `e_ppg` and therefore `e_ppg_z`). v4 and v6a already ran that championship protocol and **failed** `championship_title_ci`. This card does not reopen that gate and does not grant a backdoor skip.

2. **Display-only promotion** (write a different `e_ppg` into `e_points` while **freezing** `e_ppg_z`, `p_model`, health_factor — the P1 e_games-swap pattern). That would change the headline board without changing picks. It still requires `promotion.evaluate()`: oos_mae vs **this incumbent (45.05)**, cohorts, year-block CI, a championship run (expected structural zero, still reported as not-a-pick-win), and display-rank disruption. Championship is not skipped on a technicality. A pass on display bars without a pick-impact claim is the only honest display promotion. A fail on championship remains 'not proven' as a pick change.

No arm beat `prior_ppg × bins` on veteran season-PPR with a CI excluding zero. Do not open a promotion task. Bins stay; ridge stays; v4/v6a remain research.

## What was not done

P3 (team-change remap), P4 (calibrated uncertainty), P5 (as-of bus), P6 (new features), and the DraftScore availability-weighting candidate were not started, touched, or silently advanced. Hazard was not reintroduced. `apply_2026.py` was not edited.

Scoring lock `ppr_8team_v1` / `dae0e05e986e5fe0`. Overlay remains `production=false`.

Re-run: `uv run ppr-engine season-ppr-card --league 8`.