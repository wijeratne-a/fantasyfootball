# PPG v5 xFP integration and truth audit

Research-only `ppg_v5_xfp_2026.08.24_research`. Scoring hash `dae0e05e986e5fe0`.
Production Spec A, DraftScore, slot policy, injury-overlay gate, and `ppr-engine pick` were **not** modified.

## 1. Data truth verdict (read this before any model number)

Field-truth mismatches logged: **5**. None of them are silent relabelings of the kind that invalidated a prior route-field result: `pass_air_yards`/`rec_air_yards` are context, `_exp` fields are expectations, and source `total_fantasy_points_exp` matches this league's weights within rounding (mean |diff| = 0.01724). v5 **recomputes** xFP from components × hash `dae0e05e986e5fe0` and divides by the **same `games` column as ppg_v4**.

**Coverage:** weekly ff_opportunity is cached **2010–2025**. No gap versus the v4 walk-forward window. 2006–2009 weekly is not in this cache; not needed for 2011–2025 folds. **Play-level tables are absent.** Every xfp_ppg number in this report is a weekly-rollup aggregate, not a play-level rebuild.

**Production `xfp` is a different field** (homemade PBP curve, then overwritten by unfiltered `total_fantasy_points_exp` sums). It is not used as v5 Stage 1. That production join is frozen and listed as D002.

All MAE and championship numbers below were computed **after** these labeling checks, on the REG-week-filtered component recompute.

## 2. ff_opportunity cache audit (Part A.1)

See `output/ffopportunity_cache_audit.md`. Grain = **player-team-week**; `play_id` = False; rows = 91,042. Required weekly columns missing: none.
QB dual-role: 0.809 of QB weeks have both pass and rush attempts; weekly row already holds both models' `_exp`.

## 3. Bias / drift (Part B.2)

- **Era drift:** slope of league-wide mean `fpoe_ppg` = 0.0124 PPG/season (n=9009). mean fpoe 2010-2020=-0.448 (n=6108); 2021-2025=-0.380 (n=2901). Positive slope => players beat a stale xFP model over time.
  No large linear drift at the league-mean level.
- **Blocking-snap contamination (weekly grain):** n=725 high-snap / zero-target TE weeks. frac absent from ff_opportunity = 0.932. absent=676; present_zero_rec_exp~=49; present_nonzero_rec_exp=0. Play-level confirmation unavailable. Hypothesis 'pure pass-block snaps generate no _exp' is supported at weekly grain (mostly absent or ~0 rec exp).
  Play-level confirmation is **not available** in this cache. The weekly evidence is what we have; do not upgrade it to snap-level proof.
- **QB** mean fpoe_ppg = -1.350 (n=1209).
- **RB** mean fpoe_ppg = -0.332 (n=2544).
- **WR** mean fpoe_ppg = -0.324 (n=3375).
- **TE** mean fpoe_ppg = -0.143 (n=1881).
- **blocking_te_high_snap_low_tprr** mean fpoe_ppg = 0.107 (n=24).
- **receiving_rb** mean fpoe_ppg = -0.361 (n=365).

## 4. Uncertainty (Part B.3)

Missing xFP and zero-opportunity are stored as different `xfp_status` values (`missing` vs `zero_opportunity`). Missing seasons are **not** zero-filled into Stage 1; they fall back to the v4 component.
Small-sample seasons (`xfp_plays` < 20) are shrunk with n = plays_proxy.
Source play-level residual distribution / short-yardage calibration: **not in cache, unverified**.
Full table: `output/ppg_v5_uncertainty_audit.csv`.

## 5. Model-form (Part B.4)

See `output/ppg_v5_model_form_audit.md`. We are using **precomputed ffopportunity weekly expectations**, not training XGBoost. Pass/rush split cannot be A/B tested without play-level rows. Blend weights were re-grid-searched for Stage 1 = shrunk xfp_ppg.
Median w_v5: QB=0.30, RB=0.40, WR=0.40, TE=0.60.

## 6. Isolated PPG-MAE (same populations as v4)

Target = next-season PPG when active. Veterans = `prior_ppg` and `next_ppg` defined, walk-forward 2011–2025, hash `dae0e05e986e5fe0`.
Δ is MAE(v5) − MAE(other): negative means v5 is better. Year-block bootstrap CI; **CI including 0 = not proven.**

| Position | Best (v4 blend vs v5 xfp) | PPG MAE | Δ vs v4 blend | Δ vs prior PPG | CI vs v4 |
|---|---|---:|---:|---:|---|
| ALL | v4 blend | 2.983 | 0.137 [0.088, 0.182] | -0.082 | excludes_zero |
| QB | v4 blend | 4.335 | 0.196 [0.114, 0.305] | -0.064 | excludes_zero |
| RB | v4 blend | 3.113 | 0.230 [0.134, 0.308] | -0.060 | excludes_zero |
| WR | v4 blend | 2.933 | 0.123 [0.051, 0.194] | -0.091 | excludes_zero |
| TE | v4 blend | 2.053 | 0.002 [-0.029, 0.031] | -0.105 | not proven |

ALL veterans: prior MAE=3.064, v4 blend MAE=2.846, v5 blend MAE=2.983 (n=6534).
**v5 vs v4 blend on PPG MAE is proven in the wrong direction** (year-block CI entirely above 0: v5 is worse). Beating prior PPG (Δ −0.082) without beating v4 is a lateral move, not progress.

Cohort table: `output/ppg_v5_xfp_model_comparison.csv`.

## 7. Blocking-TE and receiving-RB retests

Same definitions as ppg_v4 (`lag_snap_proxy_route_participation>0.70` and TPRR below median for TEs; high targets/game and/or high pass-down snap share for receiving RBs).

| Group | n | v4 blend MAE | v5 blend MAE | Δ vs v4 | CI |
|---|---:|---:|---:|---:|---|
| te_all | 1380 | 2.051 | 2.053 | 0.002 [-0.029, 0.031] not proven |
| blocking_te_high_snap_low_tprr | 32 | 2.313 | 2.654 | 0.347 [-0.161, 0.926] not proven |

v4 reference on the blocking-TE slice was n=32, tier2 MAE 2.817 vs tier3 3.045 (CI excluded 0 vs tier3, not vs a title test).

| Group | n | v4 blend MAE | v5 blend MAE | Δ vs v4 | CI |
|---|---:|---:|---:|---:|---|
| rb_all | 1843 | 2.885 | 3.113 | 0.230 [0.134, 0.308] excludes_zero |
| receiving_rb | 950 | 2.994 | 3.221 | 0.229 [0.127, 0.321] excludes_zero |

### Elite-veteran (Henry / Taylor / McCaffrey / McBride)

Question: does prior xfp_ppg value their opportunities higher than the share×budget component, and is that direction supported by next-year PPG?

| Name | seasons | mean lag xfp_ppg | mean v4 component | mean next PPG | mean |err| v4 | mean |err| v5 |
|---|---:|---:|---:|---:|---:|---:|
| Christian McCaffrey | 9 | 19.456 | 13.212 | 21.895 | 8.020 | 6.965 |
| Derrick Henry | 10 | 13.834 | 11.875 | 16.123 | 3.759 | 3.595 |
| Jonathan Taylor | 6 | 16.347 | 11.487 | 17.561 | 7.077 | 4.947 |
| Trey McBride | 4 | 11.102 | 7.681 | 12.832 | 4.047 | 3.295 |
Share of player-seasons where lag xfp_ppg > v4 component: 0.80. That is a description of the signals, not proof they should be shipped.

## 8. Championship Monte Carlo

Protocol copied from ppg_v4: 8-team snake, same playoff bracket, 400 weekly draws, seed 2026, e_ppg swap only, frozen Spec A columns. Opponents: ADP-greedy (main) plus human/market/adversarial at MC_DRAWS_FAST. Slot 1 is the user's seat.
**PPG-MAE CI excluding 0 is not a title result.** Only the championship Δ CI is.

| Variant | P(title) | Δ vs production (year-block CI) | Δ vs v4 (year-block CI) | slot-1 P(title) |
|---|---:|---|---|---:|
| production | 0.1194 | n/a | n/a | 0.1957 |
| v4 | 0.1309 | 0.0115 [−0.0128, 0.0488] | n/a | 0.1945 |
| v5 | 0.1417 | 0.0224 [−0.0007, 0.0487] | 0.0109 [−0.0104, 0.0314] | 0.2010 |
| adp | 0.1246 | n/a | n/a | 0.1367 |
Championship Δ vs production CI **includes 0 or is not strictly positive** — not proven as a title improvement over production.
Championship Δ vs v4 CI **includes 0** — xFP is not a proven title upgrade over the previous research branch.

## 9. Rookie fallback bug

**Root cause (not a restatement of the symptom):** `forecast_2026_board` copied only 2025 `feature_matrix` rows as lag, then uniquified unmatched ids as `__board_N`. `board_2026.csv` has no `draft_round`. `component_ppg` rookies look up `pos+draft_round`; NaN round falls through to positional volume means. Injured veterans with no 2025 row (Aiyuk, Dell, Brooks, Lloyd) were therefore scored as rookies. Antonio Williams 2026 also name-collides with a 2020 NFL player — name-only hist attach is unsafe.

Fix: join 2026 `draft_picks` by normalized name for `draft_round`; attach last NFL season only when `gsis_id` matches `00-xxxxxxx` in `feature_matrix`; true rookies use the validated v4 draft-capital component (not positional mean, not xfp from zero rows).

Verification: 27/27 previously-broken names now produce a non-positional-mean value. Table: `output/ppg_v5_rookie_fix_verification.csv`.

| Name | draft_round | path | v4_ppg | v5_ppg |
|---|---:|---|---:|---:|
| Jeremiyah Love | 1.0 | rookie_draft_capital | 2.473 | 10.933 |
| Carnell Tate | 1.0 | rookie_draft_capital | 3.013 | 10.000 |
| Jadarian Price | 1.0 | rookie_draft_capital | 2.473 | 10.933 |
| Jonathon Brooks | 2.0 | last_nfl_season_by_gsis | 2.473 | 3.255 |
| Jordyn Tyson | 1.0 | rookie_draft_capital | 3.013 | 10.000 |
| Makai Lemon | 1.0 | rookie_draft_capital | 3.013 | 10.000 |
| KC Concepcion | 1.0 | rookie_draft_capital | 3.013 | 10.000 |
| Denzel Boston | 2.0 | rookie_draft_capital | 3.013 | 7.274 |
| Jordan James | 5.0 | rookie_draft_capital | 2.473 | 3.377 |
| De'Zhaun Stribling | 2.0 | rookie_draft_capital | 3.013 | 7.274 |
| Cyrus Allen | 5.0 | rookie_draft_capital | 3.013 | 4.759 |
| Kaelon Black | 3.0 | rookie_draft_capital | 2.473 | 5.448 |
| Mike Washington Jr. | 4.0 | rookie_draft_capital | 2.473 | 4.958 |
| Jonah Coleman | 4.0 | rookie_draft_capital | 2.473 | 4.958 |
| Malachi Fields | 3.0 | rookie_draft_capital | 3.013 | 5.498 |
| Tank Dell | 3.0 | last_nfl_season_by_gsis | 3.013 | 10.439 |
| Fernando Mendoza | 1.0 | rookie_draft_capital | 5.867 | 12.128 |
| Travis Hunter | 1.0 | rookie_draft_capital | 3.013 | 10.000 |
| MarShawn Lloyd | 3.0 | last_nfl_season_by_gsis | 2.473 | 3.714 |
| Omar Cooper Jr. | 1.0 | rookie_draft_capital | 3.013 | 10.000 |
| Brandon Aiyuk | 1.0 | last_nfl_season_by_gsis | 3.013 | 10.097 |
| Kenyon Sadiq | 1.0 | rookie_draft_capital | 1.934 | 7.956 |
| Antonio Williams | 3.0 | rookie_draft_capital | 3.013 | 5.498 |
| Emmett Johnson | 5.0 | rookie_draft_capital | 2.473 | 3.377 |
| Germie Bernard | 2.0 | rookie_draft_capital | 3.013 | 7.274 |
| Kaden Wetjen | 4.0 | rookie_draft_capital | 3.013 | 4.125 |
| Caleb Douglas | 3.0 | rookie_draft_capital | 3.013 | 5.498 |

## 10. Defect register (Part B.5)

| ID | Severity | Description | Status |
|---|---|---|---|
| D005 | blocking | 27 2026 board names fell through to positional-mean fallback (missing 2025 hist and/or missing draft_round on board) | fixed_in_v5_forecast |
| D008 | blocking | Antonio Williams 2026 WR name-collides with a 2020 NFL player; name-only hist attach would be wrong | fixed_match_2026_draft_then_gsis |
| D001 | material | Play-level ff_opportunity (pbp_pass/pbp_rush) not cached; weekly rollup only | documented_limitation |
| D002 | material | Production features._join_opportunity overwrites homemade xfp with sum(total_fantasy_points_exp) including postseason weeks | open_do_not_patch_this_branch |
| D003 | material | pfr_advstats cache is empty (0 rows) | open |
| D004 | material | depth_charts cache ends 2024; 2025 missing | open_v5_uses_draft_picks_instead |
| D006 | material | ffopportunity XGBoost trained 2006-2020 applied through 2025 (possible era drift of fpoe) | quantified_in_bias_audit |
| D007 | material | Cannot verify pooled vs two-model split or source play-level calibration; weekly grain only | documented_limitation |

## 11. Final verdict

**Decision: `reject`.** v5 does not beat the ppg_v4 blend on isolated PPG MAE with a CI excluding 0. That is a lateral move at best.

| Position | Best model (v4 blend vs v5 xfp) | PPG MAE | Δ vs v4 blend | Δ vs prior PPG | Championship CI vs production | Championship CI vs v4 | Ship decision |
|---|---|---:|---:|---:|---|---|---|
| ALL | v4 blend | 2.983 | 0.137 | -0.082 | [-0.0007, 0.0487] | [-0.0104, 0.0314] | reject |
| QB | v4 blend | 4.335 | 0.196 | -0.064 | [-0.0007, 0.0487] | [-0.0104, 0.0314] | reject |
| RB | v4 blend | 3.113 | 0.230 | -0.060 | [-0.0007, 0.0487] | [-0.0104, 0.0314] | reject |
| WR | v4 blend | 2.933 | 0.123 | -0.091 | [-0.0007, 0.0487] | [-0.0104, 0.0314] | reject |
| TE | v4 blend | 2.053 | 0.002 | -0.105 | [-0.0007, 0.0487] | [-0.0104, 0.0314] | reject |

To reconsider: (1) ingest play-level `pbp_pass`/`pbp_rush` and re-check blocking-snap zeros at snap grain; (2) retune or rebuild the source xFP model — QB mean FPOE is −1.35 PPG, a structural over-prediction, not a player-skill fact; (3) championship Δ vs production CI entirely above 0 **and** vs v4 entirely above 0, with reach-rate jump ≤ 0.25; (4) isolated PPG MAE must beat v4 with a CI excluding 0 in v5’s favor, not just beat prior PPG; (5) keep the rookie wiring fix. The 14.2% title point estimate is not a reason to reopen the MAE result.

## 12. What remains uncertain or unverified

- Play-level expected points are not in cache; blocking-snap exclusion is inferred from weekly absence, not proven per snap.
- Source XGBoost calibration (short yardage, garbage time, 12/13-personnel) is not in this repository.
- 2006–2009 weekly opportunity is not cached (unused for 2011–2025).
- `pfr_advstats` is empty; `depth_charts` stop at 2024.
- Small-sample xfp_ppg remains noisy even after shrinkage.
- Championship MC variance is year-block bootstrapped; a CI including 0 is **not proven**, not 'probably fine'.
- Production `xfp` / `e_ppg` were not patched; any live-board number still uses the frozen pipeline.

Artifacts: `output/ffopportunity_cache_audit.md`, `output/ppg_v5_field_truth_table.csv`, `output/ppg_v5_bias_and_drift_audit.csv`, `output/ppg_v5_uncertainty_audit.csv`, `output/ppg_v5_model_form_audit.md`, `output/ppg_v5_xfp_model_comparison.csv`, `output/ppg_v5_championship_summary.csv`, `output/ppg_v5_rookie_fix_verification.csv`, `output/ppg_v5_defect_register.csv`.
