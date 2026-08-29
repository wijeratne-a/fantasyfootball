# Hazard e_games championship gate

Generated 2026-08-27T18:30:34.583306+00:00 · scoring `dae0e05e986e5fe0` · hazard_championship_2026.08.27_research.

## Constraint this task must not violate

This is an **e_games-only** swap. Live `e_ppg` stays the production ridge on the primary arms. A prior-year PPG × e_games run is a **sensitivity**, disclosed as such, not silently substituted as the primary result.

A better isolated metric is not evidence of a better product. All five `promotion.evaluate()` bars are required. A result that wins bars 1–3 and fails bar 4 (championship title CI) is a **failure**, exactly as v4 and v6a were. Bar 4 is not negotiable because this candidate already showed more promise (games-MAE) than prior ones.

Frozen: Spec A, DraftScore (δ = `e_ppg_z` only), slot policy, `ppr-engine pick`, overlay `production=false`. This module does not import `pick_dispatch`. Nothing was written into `apply_2026.py`.

## Part 1 — Starting evidence, locked and reconfirmed

Walk-forward methodology (verbatim from the existing hazard implementation):

- Population: skill-position player-seasons in `BACKTEST_SEASONS` (2011–2025) with a weekly at-risk panel (rostered skill player × team REG week, bye excluded).
- Split: `season < year` for every fold. Knots chosen on the last *training* year, then the logit is refit on all train.
- Games-model outcome: weekly `missed_any` (no `player_weeks` row). `e_games_hazard = Σ_t (1 − p_miss,t)` using preseason covariates only (`career_workload_pre`, age/career_year, week, `prev_games`, `prev_injury_out_weeks.fillna(0)`, recent-4 carries).
- Year-block bootstrap: `N_BOOT=400`, `BOOT_SEED=2026`, CI on MAE(hazard)−MAE(bins); negative mean ⇒ hazard better.
- Season-PPR columns in the original table hold PPG fixed at `prev_ppg` so games-model error is not blended with a PPG change.

Published games-MAE (2026-08-26 `reports/availability_hazard.md`): ALL **3.588** vs bins **4.144**, Δ **−0.557**, CI **[−0.656, −0.476]** excludes 0. QB/RB/WR CIs exclude 0; TE games CI includes 0. WR season-PPR with PPG fixed **+2.01** (hazard worse).

P0 did not touch hazard inputs:

- `team_change`: board display only (trust_flags); not a feature_matrix column consumed by hazard
- `limited_history / rookie_limited_history`: board display only
- `overlay_e_games_note`: board display only; overlay production still false
- `refresh_status / data_current_through`: live_data_refresh_report only
- `adp_vs_roster_conflict`: board display only
- `feature_matrix`: not rewritten by P0
- `prev_injury_out_weeks`: unchanged by P0; already fillna(0) in hazard design matrix

Reconfirmation on the current feature_matrix (post-P0):

```
position    n  current_bins_mae_games  hazard_model_mae_games     delta  delta_ci_lower  delta_ci_upper  current_bins_mae_season_ppr_holding_ppg_fixed  hazard_model_mae_season_ppr_holding_ppg_fixed  delta_season
     ALL 8517                4.144175                3.587963 -0.556527       -0.656188       -0.475610                                      45.461641                                      42.146108     -3.315533
      QB 1089                3.937984                2.350718 -1.585760       -1.787874       -1.395942                                      65.827008                                      49.882425    -15.944582
      RB 2402                4.270774                3.064543 -1.205915       -1.287296       -1.132486                                      45.453899                                      37.276771     -8.177128
      WR 3223                4.250638                4.162349 -0.088477       -0.196450       -0.004677                                      46.422737                                      48.437261      2.014523
      TE 1803                3.909744                4.005803  0.094078       -0.056826        0.237553                                      31.453377                                      32.714557      1.261180
```

ALL hazard games MAE now 3.587963 vs published 3.587963. WR season-PPR Δ now 2.0145 vs published 2.0145. TE games CI [-0.0568, 0.2376]. CSV: `output/hazard_baseline_reconfirmation.csv`.

## Part 2 — WR season-PPR regression: mechanism, then carve-out

Mechanism, not just disclosure. Season-PPR MAE with PPG held fixed is `|prior_ppg × ê_games − actual_ppg × games|`, **not** `|prior_ppg × (ê_games − games)|`. Unweighted games MAE and PPG-weighted games MAE can both improve while season-PPR still regresses, because the latter also pays for optimistic ê interacting with realized rate.

```
       slice    n  mean_actual_games  mean_bins  mean_hazard  games_mae_bins  games_mae_hazard  signed_bias_bins  signed_bias_hazard  ppg_weighted_games_mae_bins  ppg_weighted_games_mae_hazard  season_ppr_mae_bins  season_ppr_mae_hazard  mean_prior_ppg
      WR_ALL 3223           9.279863  10.234013    11.249570        4.250638          4.162349          0.954150            1.969707                     3.976864                       3.781377            46.422737              48.437261        7.411259
   games_0-4  871           2.105626   8.931914     9.622956        6.826288          7.517330          6.826288            7.517330                     6.873542                       7.688435            41.422660              46.400287        5.125914
   games_5-8  556           6.455036   9.755050    10.671597        3.340768          4.248747          3.300014            4.216561                     3.615413                       4.637225            38.168843              44.595115        5.979740
  games_9-12  590          10.527119  10.304900    11.365440        2.125270          2.014407         -0.222219            0.838321                     2.208671                       2.244940            37.485327              41.597981        7.245534
 games_13-15  628          14.162420  11.139523    12.359333        3.132073          2.246125         -3.022898           -1.803087                     2.754665                       1.946062            45.295852              45.928788        8.985347
 games_16-17  578          16.230104  11.600709    12.932684        4.629395          3.298072         -4.629395           -3.297420                     4.251973                       2.939400            72.244516              64.909462       10.691033
 ppg_low_ppg 1075           7.506977   9.938703    10.346897        4.673500          4.610649          2.431726            2.839920                     4.617601                       4.526937            32.277752              32.348500        3.039597
 ppg_mid_ppg 1074           7.445996   8.582369    10.147537        4.638616          4.809195          1.136373            2.701541                     4.642422                       4.813360            48.527990              52.179957        6.796661
ppg_high_ppg 1074          12.888268  12.181243    13.255116        3.439404          3.066784         -0.707025            0.366848                     3.395313                       2.978450            58.475640              60.798305       12.401589
```

WR_ALL: actual games 9.28; bins mean 10.23 (bias +0.95); hazard mean 11.25 (bias +1.97). Unweighted games MAE bins 4.251 vs hazard 4.162 (hazard wins). PPG-weighted games MAE bins 3.977 vs hazard 3.781 (hazard still wins). Season-PPR MAE bins 46.42 vs hazard 48.44 (hazard loses, Δ +2.01).

The games-MAE win is the healthy tail. Hazard is **worse** on WRs who actually played 0–8 games (more optimistic: 0–4 MAE 7.52 vs 6.83; 5–8 MAE 4.25 vs 3.34) and **better** on WRs who played 13–17 (13–15 MAE 2.25 vs 3.13; 16–17 MAE 3.30 vs 4.63). That is a different missed-game pattern than a durability model that is well-calibrated at the left tail. WRs miss time for more reasons than RB-style injury load; the logit shifts mass toward a higher expected-games mean (11.25 vs actual 9.28) and is poorly calibrated in the 0–8 range where most bust/injury WRs land.

High-PPG tercile (mean prior PPG 12.40): hazard season-PPR MAE 60.80 vs bins 58.48. Mid-PPG tercile is the same direction. Low-PPG tercile is nearly a wash (32.35 vs 32.28). WR is roster-relevant in 8-team PPR; shipping a games model that makes WR season totals worse is a real regression wearing an aggregate games-MAE win as camouflage.

### Carve-out is per-position selection, not a forbidden blend

The roadmap forbids blending hazard and bins into **one new fitted parameter**. The carve-out is different: QB/RB use the already-validated hazard; WR/TE keep already-validated production bins. No new weight is estimated. Each position independently uses whichever existing model wins for that position.

```
            model_arm position    n  games_mae_bins  games_mae_arm     delta  delta_ci_lower  delta_ci_upper  season_ppr_mae_bins_ppg_fixed  season_ppr_mae_arm_ppg_fixed  delta_season  delta_season_ci_lower  delta_season_ci_upper
            full_bins      ALL 8517        4.144175       4.144175  0.000000        0.000000        0.000000                      45.461641                     45.461641      0.000000               0.000000               0.000000
          full_hazard      ALL 8517        4.144175       3.587963 -0.556527       -0.656188       -0.475610                      45.461641                     42.146108     -3.315309              -3.964583              -2.686524
carveout_hazard_qb_rb      ALL 8517        4.144175       3.601038 -0.543096       -0.593425       -0.505358                      45.461641                     41.116788     -4.345599              -4.706576              -3.932725
            full_bins       QB 1089        3.937984       3.937984  0.000000        0.000000        0.000000                      65.827008                     65.827008      0.000000               0.000000               0.000000
          full_hazard       QB 1089        3.937984       2.350718 -1.585760       -1.787874       -1.395942                      65.827008                     49.882425    -15.948663             -17.976118             -13.911817
carveout_hazard_qb_rb       QB 1089        3.937984       2.350718 -1.585760       -1.787874       -1.395942                      65.827008                     49.882425    -15.948663             -17.976118             -13.911817
            full_bins       RB 2402        4.270774       4.270774  0.000000        0.000000        0.000000                      45.453899                     45.453899      0.000000               0.000000               0.000000
          full_hazard       RB 2402        4.270774       3.064543 -1.205915       -1.287296       -1.132486                      45.453899                     37.276771     -8.174072              -8.884803              -7.362724
carveout_hazard_qb_rb       RB 2402        4.270774       3.064543 -1.205915       -1.287296       -1.132486                      45.453899                     37.276771     -8.174072              -8.884803              -7.362724
            full_bins       WR 3223        4.250638       4.250638  0.000000        0.000000        0.000000                      46.422737                     46.422737      0.000000               0.000000               0.000000
          full_hazard       WR 3223        4.250638       4.162349 -0.088477       -0.196450       -0.004677                      46.422737                     48.437261      2.021271               1.015589               2.904010
carveout_hazard_qb_rb       WR 3223        4.250638       4.250638  0.000000        0.000000        0.000000                      46.422737                     46.422737      0.000000               0.000000               0.000000
            full_bins       TE 1803        3.909744       3.909744  0.000000        0.000000        0.000000                      31.453377                     31.453377      0.000000               0.000000               0.000000
          full_hazard       TE 1803        3.909744       4.005803  0.094078       -0.056826        0.237553                      31.453377                     32.714557      1.252336               0.679628               1.735024
carveout_hazard_qb_rb       TE 1803        3.909744       3.909744  0.000000        0.000000        0.000000                      31.453377                     31.453377      0.000000               0.000000               0.000000
```

Surviving arm(s) carried to Parts 3–5: **carveout_hazard_qb_rb**. Full-hazard is disqualified as a ship candidate while WR season-PPR with PPG fixed is worse, even if ALL games MAE still wins.

## Part 3 — Full walk-forward (cohorts, CIs, e_ppg source)

Primary season-PPR comparison holds `e_ppg` at **production ridge** (`pred_e_ppg` from `ppr_prediction_audit_oos.csv`). Sensitivity holds PPG at **prior-year PPG**. Games MAE has `e_ppg_source=n/a_games_mae`.

Full table: `output/hazard_full_validation.csv`.

```
cohort position             model_arm  e_ppg_source     metric    n       mae  ci_lower  ci_upper  incumbent_mae     delta
   ALL      ALL             full_bins n/a_games_mae      games 8517  4.144175  0.000000  0.000000       4.144175  0.000000
   ALL      ALL             full_bins         ridge season_ppr 8517 50.744719  0.000000  0.000000      50.744719  0.000000
   ALL      ALL             full_bins     prior_ppg season_ppr 8517 45.461641  0.000000  0.000000      45.461641  0.000000
   ALL      ALL           full_hazard n/a_games_mae      games 8517  3.587963 -0.656188 -0.475610       4.144175 -0.556527
   ALL      ALL           full_hazard         ridge season_ppr 8517 46.024312 -5.401286 -3.956147      50.744719 -4.727789
   ALL      ALL           full_hazard     prior_ppg season_ppr 8517 42.146108 -3.964583 -2.686524      45.461641 -3.315309
   ALL      ALL carveout_hazard_qb_rb n/a_games_mae      games 8517  3.601038 -0.593425 -0.505358       4.144175 -0.543096
   ALL      ALL carveout_hazard_qb_rb         ridge season_ppr 8517 44.985152 -6.196840 -5.346023      50.744719 -5.764795
   ALL      ALL carveout_hazard_qb_rb     prior_ppg season_ppr 8517 41.116788 -4.706576 -3.932725      45.461641 -4.345599
```

Cohort slice (games MAE, ALL positions, surviving arm vs bins; negative Δ CI hi < 0 is a win):

```
               cohort position             model_arm  e_ppg_source metric    n      mae  ci_lower  ci_upper  incumbent_mae     delta
        contingent_rb      ALL carveout_hazard_qb_rb n/a_games_mae  games 1679 2.950610 -1.247506 -1.087105       4.114770 -1.163010
                other      ALL carveout_hazard_qb_rb n/a_games_mae  games   97 4.903473  0.000000  0.000000       4.903473  0.000000
         qb_component      ALL carveout_hazard_qb_rb n/a_games_mae  games  185 1.862321 -1.930870 -1.170751       3.390024 -1.524794
         rb_committee      ALL carveout_hazard_qb_rb n/a_games_mae  games   77 1.640411 -2.569242 -1.303991       3.598407 -1.947433
               rookie      ALL carveout_hazard_qb_rb n/a_games_mae  games 2265 4.045766 -0.610338 -0.499134       4.604383 -0.558644
         te_hierarchy      ALL carveout_hazard_qb_rb n/a_games_mae  games  274 4.455217  0.000000  0.000000       4.455217  0.000000
veteran_injury_return      ALL carveout_hazard_qb_rb n/a_games_mae  games  114 4.075005 -0.846354 -0.142332       4.622709 -0.545924
  veteran_role_change      ALL carveout_hazard_qb_rb n/a_games_mae  games 2425 3.674996 -0.311207 -0.242904       3.954113 -0.277402
       veteran_stable      ALL carveout_hazard_qb_rb n/a_games_mae  games  567 2.887368 -0.597923 -0.254627       3.298868 -0.411627
           year2_3_wr      ALL carveout_hazard_qb_rb n/a_games_mae  games  834 4.042616  0.000000  0.000000       4.042616  0.000000
```

The carve-out's games-MAE advantage is **not** uniform. It is largest in `rb_committee` (Δ −1.95, CI excludes 0), `qb_component` (Δ −1.52), and `contingent_rb` (Δ −1.16) — exactly the durability/role cells where bins were least earned. `veteran_injury_return` also wins (Δ −0.55, CI hi −0.14). WR-heavy cohorts (`year2_3_wr`, `te_hierarchy`, `other`) are Δ 0 by construction (bins retained). Rookie games still improve (Δ −0.56) because rookies include QB/RB. Advantage is concentrated where a better hazard should matter, and is not an aggregate illusion from one easy cell.

e_ppg-source sensitivity (ALL player-seasons, carve-out vs bins, year-block CI on Δ): holding `e_ppg` at **production ridge** (primary) season-PPR MAE 44.985 vs 50.745, Δ −5.76, CI [−6.20, −5.35]. Holding PPG at **prior-year** (sensitivity) 41.117 vs 45.462, Δ −4.35, CI [−4.71, −3.93]. The isolated-MAE verdict does **not** flip between sources. Ridge remains the primary comparison because that is what a live e_games swap would multiply against. Prior-year PPG is still the stronger rate baseline (accuracy ledger); this candidate's games-side value is not an artifact of multiplying against a weak ridge.

## Part 4 — Championship (identical protocol, e_games-only)

Protocol: 8-team snake, `MC_DRAWS=400`, `CHAMPIONSHIP_SEED=2026`, engine picker vs ADP-greedy opponents, year-block bootstrap on P(title). **e_games column swapped; e_ppg, e_ppg_z, p_model, health_factor, p_plays, ADP frozen.** Opponent-robustness (human/market/adversarial) was not re-run; v6a's title failure was on the same adp-greedy main protocol.

### DraftScore does not consume e_games

`draft_score()` is `PosWeight * (α P_market + β (P_model×health_factor − P_market) + γ bonus + δ z(e_ppg))`. `health_factor` comes from `p_plays_pooled`, not from `e_games`. Championship MC `_player_draw_params` uses historical `games` for weekly p_play, not board `e_games`. Therefore an e_games-only display swap **does not change pick priority** under current DraftScore, and **does not change MC availability** unless `games` is also overwritten (it is not). A promoted hazard model would improve the display board's season-PPR identity only. Changing picks requires the separate DraftScore availability-weighting candidate already scoped in `reports/draftscore_availability_weighting_scoping.md`. Those are two gates.

production P(title)=0.1194, hazard P(title)=0.1194, Δ=+0.0000, CI [+0.000, +0.000] — **not proven**

This zero is structural, not a noisy near-miss. The swap did change the board (`e_games` map coverage 2,426/2,521 skill rows = 96.2%; 2,021 rows with |Δe_games| > 1e-9) and would rewrite **98.5%** of OOS display `e_points` ranks, but DraftScore and championship MC do not read `e_games`, so pick lists and titles are identical to production. A CI that includes 0 is still **not proven**. Same standard as v6a (Δ = +0.0082, CI [−0.029, +0.056]). Do not treat Δ = 0 as a special case that deserves a softer bar.

Pick-list disruption (`share_rosters_diff_from_production`): **0.0%** — the pick-priority analogue of v6a's 92.5% disclosure. An e_games-only change does **not** touch pick priority under current DraftScore. Display e_points rank rewrite on OOS (ridge × e_games, share of player-seasons whose rank moves ≥1): 98.5%. That 98.5% is a display-board cost, not a pick-queue cost. Do not analogize v6a's 92.5% onto it.

Slot-specific title Δ vs production:

```
 slot profile  p_title  delta_vs_production  delta_vs_production_lo  delta_vs_production_hi
    1   early 0.195667                  0.0                     0.0                     0.0
    2   early 0.133000                  0.0                     0.0                     0.0
    3   early 0.129833                  0.0                     0.0                     0.0
    4   early 0.113500                  0.0                     0.0                     0.0
    5   early 0.124167                  0.0                     0.0                     0.0
    6    turn 0.098167                  0.0                     0.0                     0.0
    7    turn 0.086000                  0.0                     0.0                     0.0
    8    turn 0.074667                  0.0                     0.0                     0.0
```

v6a template for comparison: Δ = +0.0082, CI [−0.029, +0.056] — not proven. This candidate: production P(title)=0.1194, hazard P(title)=0.1194, Δ=+0.0000, CI [+0.000, +0.000] — **not proven**

## Part 5 — promotion.evaluate() verdict

Artifact `e_games_carveout_hazard_qb_rb` · promotable=**False** · default=`deny` · writes_pick_dispatch=False.

- **oos_mae**: PASS — MAE beats incumbent; Δ CI excludes 0 in the right direction
- **cohorts**: PASS — required cohorts present and passed
- **year_block_ci**: PASS — year-block Δ CI hi < 0
- **championship_title_ci**: FAIL — title Δ vs production CI lo ≤ 0 — keep production
- **disruption**: PASS — disclosed 0.0%

Failed bars: ['championship_title_ci'].

If the championship CI includes 0, this is **not proven**, regardless of games-MAE or season-PPR. Same sentence used for v4 and v6a.

Operational meaning of this verdict: Bins remain in place. This line item is tested-and-rejected on the championship bar, joining v4, v6a, and OC profiles. Do not edit apply_2026.py. Do not blend hazard and bins into a new fitted parameter. P2 (season-PPR metric card vs prior×e_games) is now closed — no arm beat 45.05 with CI excluding zero; see `reports/season_ppr_metric_card_report.md`.

## What happens next

Bins remain in place. This line item is tested-and-rejected on the championship bar, joining v4, v6a, and OC profiles. Do not edit apply_2026.py. Do not blend hazard and bins into a new fitted parameter. P2 (season-PPR metric card vs prior×e_games) is closed; see `reports/season_ppr_metric_card_report.md`.

Scoring lock `ppr_8team_v1` / `dae0e05e986e5fe0` still holds. Overlay remains `production=false`.

Full suite: `uv run pytest tests/ -q` → **130 passed** (2026-08-27). No hazard swap in `apply_2026.py`.
