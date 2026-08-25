# Quantitative repository audit — 2026–2027 PPR forecasting framework

Research audit only. Scoring spec `ppr_8team_v1`, hash `dae0e05e986e5fe0`.
**Production Spec A, DraftScore, slot policy, overlay gate, and `ppr-engine pick` were not modified.**

Generated 2026-08-25. Evidence is from source in `src/ppr_engine/`, cached tables, and already-run walk-forwards (v4/v5/v6, projection V2/V3, points-prediction audit).

## Executive verdict

The repository is **signal- and constraint-limited, not architecture-limited.** Production does not train trees, Bayes, or quantiles. The live pick objective is Spec A P(elite) plus a small `z(e_ppg)` δ, not a reconciled season-PPR forecast. Adding play-level-adjacent fields (snap-proxy routes, ffopportunity xFP) already lost isolated PPG MAE to a shrunk linear component model (v5 vs v4). The 3-year rolling PPG hybrid beat v4 on MAE and still failed the championship CI (v6a).

Do not grant any experimental model live promotion authority until all five bars clear: out-of-sample MAE, cohort split, year-block bootstrap CI, championship title CI vs production entirely above 0, and board-disruption cost.

---

## Module 1 — Target decomposition and scoring

**Decomposition exists in construction, not in the pick objective.**

- Labels: `scoring.aggregate_seasons` stores `ppg` and `games` separately. `season_ppr = ppg × games` is reconstructed for evaluation (`ppr_prediction_audit.py`).
- Availability: `availability.fit_p_plays` / `e_games_*` — pos × prior-games × experience cells + injury-week factor (`HEALTH_SHRINK_K=8`). Not a hazard function.
- Rate: `points.fit_e_ppg` — per-position ridge on lagged role + `prev_ppg`, clip `(0, 45)`. Walk-forward leave-one-year.
- Product: `draft_score.py` writes `e_points = e_ppg × e_games` on the board, then **does not use it for VORP**. VORP / lineup EV use `exp_ppg = last-year PPG × health_factor`. DraftScore δ is `z(e_ppg)` only.

Season-PPR MAE of `prod_e_ppg × e_games` (49.7) **blends** rate and availability error. The points audit already split it: PPG term ≈ 50% of two-way absolute error; oracle-perfect games cuts veteran season MAE from 45.1 to 29.4; oracle-perfect PPG with current `e_games` would be 26.3. Any script that reports only season-total MAE without that split conceals availability-driven error.

**Scoring conversion:** `config.py` matches the required full-PPR weights. `scoring.ppr_points` uses those constants. Hash lock tests exist (`tests/test_ppg_v4.py`, `test_ppr_prediction_audit.py`). **No half-PPR → full-PPR converter** exists. `data/media_perfect_drafts.json` is labeled `half_ppr` / 12-team and is consumed by `media_draft_backtest.py` without restating to this league’s 1.0 PPR / 8-team roster.

External ADP/ECR are **not** scoring systems (see `.cursor/rules/adp-is-not-a-projection.mdc`). They are not converted because they are not point forecasts.

---

## Module 2 — Feature engineering

**Routes.** `route_participation` is offense snap %. `tprr`/`yprr` = targets or rec yards / (snap% × team dropbacks). Relabeled in `route_labels.py` as `snap_proxy_*`. Linear in the proxy denominator — **no non-linear decay** when participation rises. Empirical-Bayes shrinkage **is** applied in v4 `shrink_series` on lagged rates (n, k_vol) and in `features._add_opportunity_levels` (`SHRINK_K=8`) on WOPR / per-game rates. Production `e_ppg` uses the snap-proxy `prev_yprr` / `prev_route_participation` **unshrunk as TPRR**. TE pass-block snaps are not excluded (`te_pass_block_excluded=False`).

**Trench.** No ESPN PBWR, no PFF pass-block grades. `ol_upgrade_proxy` = same-season team sack rate < prior season (`features._lag`) — contemporaneous if used to predict that season. `ol_upgrade_draft` (t-2 vs t-1) is the PIT-safer flag. Neither is an OL×opponent interaction. Spec A does not use either; V2/V3 residuals do use `ol_upgrade_proxy`.

**Scheme.** `org_features.coach_flags` are binary `new_hc` / `new_oc` / `new_qb`. `scheme_era.py` has league single-high / two-high calendar priors and NGS coverage when present — **not** Neutral-Script Pass Rate, seconds-per-play, or 11 vs 12/13 personnel distributions. Team `pass_rate` exists on PBP team env (all scripts, not neutral). V2/V3 already failed binary coach flags as points residuals.

**Durability.** Injury-week bins (0 / 1–3 / 4+) multiply `e_games`. Overlay gate **failed** (`output/overlay_gate.json`: `production=false`). No hazard, no Weibull, no >1,200 career carries / >4,500 career routes thresholds in the feature matrix.

---

## Module 3 — Model architecture

| Family | In repo | Production? |
|---|---|---|
| L2 logistic P(elite), no sklearn | `model.py` Spec A | **yes** |
| Ridge E[PPG] | `points.py`, `EP_L2=1.0` | yes, as DraftScore δ only |
| Shrunk linear components | `ppg_v4.py` | research; MAE win, title CI includes 0 |
| Residual ridge by cohort | `projection_baseline.py` V3 | research; no cohort cleared |
| Gradient-boosted trees trained here | **none** (no sklearn/XGBoost/LightGBM dep) | no |
| Hierarchical Bayes / quantile | **none** | no |
| External XGBoost xFP | ffopportunity weekly `_exp`, used in v5 | rejected vs v4 |

**Linear-vs-tree diagnostic: missing as a controlled identical-input benchmark.** Closest evidence: v5 Stage 1 = shrunk prior xfp_ppg from source XGBoost expectations, same walk-forward population as v4. v5 blend MAE 2.983 vs v4 2.846 (Δ +0.137, CI excludes 0 — trees-as-features **worse**). Production ridge `e_ppg` MAE 3.263 vs prior PPG 3.064. Ceiling is **signal-limited** (wrong route/volume labels, no matchup-split efficiency, no volume simplex) not model-limited.

No monotonic constraints. Tree depth N/A. Ridge L2 = 1.0; logit L2 = 1.0 / (2n). v4 shrinkage k is walk-forward-chosen, not a tree `min_child_weight`.

---

## Module 4 — Volume reconciliation

**No softmax / multinomial layer on the current depth chart.** v4 does `shrunk_share × lagged team per-game budget` independently per player. Vacated shares are not re-normalized.

Measured leakage (mean of `1 − Σ shares` over teams; negative = underallocation):

| Quantity | Window | Mean Σ | Mean leakage | Notes |
|---|---|---:|---:|---|
| Realized `target_share` | 2011–2025, 480 team-seasons | 0.9984 | **0.16%** | Definitionally ≈ 0; player/team_targets |
| Lagged `prev_target_share` on next-year roster | 2011–2025 | 0.8964 | **10.36%** | Departed players + rookies |
| 2026 board lagged TS (`projection_v2_team_opportunity_budgets_CURRENT.csv`) | 32 teams | 0.6661 | **33.39%** | 0 teams > 1.15; 22 teams < 0.70; 4 teams < 0.50 |
| RB `prev_backfield_touch_share` on 2026 board | 32 teams | **0.00** | n/a | Audit column empty / wrong join |
| Realized RB-only Σ `backfield_touch_share` | 2011–2025 | 0.498 | ~50% | Feature is (carries+targets)/(team_rushes+team_targets), not RB carry share of RB carries |

**Total volume leakage across 32 teams on the current 2026 board is not 0.00%.** Mean underallocation of lagged target share is **33.39%**. Carry/touch reconciliation is **not measured** (zeros). Production DraftScore does not consume these sums.

---

## Module 5 — Validation and draft simulation

**Walk-forward is enforced** for elite logit, `e_ppg`, `e_games`, v4/v5/v6, V2, championship (`BACKTEST_SEASONS` 2011–2025; train `season < year`). **No randomized K-Fold** in `src/`.

Cohorts exist in `assign_cohort` (rookie, year2_3_wr, contingent_rb, rb_committee, veteran_injury_return, veteran_role_change, veteran_stable, te_hierarchy, qb_component). Research MAE tables split them. Production P(elite) does **not** score Accuracy Gap with FantasyPros Maxrank/Minrank/Maxm/Minm. v6a used prior-season rank cutoffs as a slice, not the FP weighting formula.

Monte Carlo: `MC_DRAWS=400` weekly outcome noise, seed 2026, 8-team snake, ADP-greedy opponents. **Not 10,000 draft iterations.** Dynamic VORP exists but `USE_DYNAMIC_VORP=False` (ablation favored static). VORP is last-year PPG × health, **not** an 8% RB haircut vs WR. **No Roster Sharpe.** Board disruption is `share_rosters_diff_from_production` (v6a hybrid rewrote 92.5% of historical pick lists).

---

## Module 6 — Frozen safety

| Surface | Status |
|---|---|
| Spec A `PE_FEATURES_A` | frozen; specs C/D/E/ERA exist unused in live pick |
| DraftScore | frozen; δ = z(e_ppg) |
| Slot policy | `config/slot_policy_current.json` + `slot_policy.py` |
| Overlay gate | `production=false`, `policy=off` |
| `ppr-engine pick` | `pick_dispatch.py`; no research CLI writes this path |
| 5-part success bar | practiced in research reports, **not** a single promotion function |

Current research that **must not** auto-promote: v4 (MAE pass, title CI includes 0), v5 (MAE fail), v6a (MAE pass vs v4, title CI includes 0), V2/V3, overlay policies.

---

## Repository audit ledger

| module_name | file_path | issue_identified | risk_severity | recommended_fix |
|---|---|---|---|---|
| M1 Target | `src/ppr_engine/draft_score.py` | `e_points = e_ppg×e_games` stored but pick VORP uses prior PPG×health; δ is opaque PPG ridge | High | Keep split. Evaluate MAE on PPG and games separately (already in points audit). Do not put `e_ppg` in VORP until championship CI vs production excludes 0. |
| M1 Target | `src/ppr_engine/ppr_prediction_audit.py` | Season-total MAE of blended product still published alongside split | Low | Keep oracle PPG / oracle games tables as the default headline. |
| M1 Scoring | `src/ppr_engine/config.py`, `scoring.py`, `scoring_spec.py` | Full PPR weights match spec; hash `dae0e05e986e5fe0` locked | — | No change. Gate every new artifact on `scoring_hash()`. |
| M1 Scoring | `data/media_perfect_drafts.json`, `media_draft_backtest.py` | Half-PPR / 12-team media library consumed without conversion | Med | Either exclude from points training or convert rec to 1.0 PPR and re-roster to 8-team before any accuracy claim. |
| M1 Scoring | ingest of ADP / `db_fpecr` | Ranks are not PPR points | High if used as y | Do not train on ADP/ECR. Ensemble stays blocked until point snapshots exist. |
| M2 Routes | `features.py`, `route_labels.py` | Snap% labeled as routes; TPRR/YPRR linear in snap×dropbacks | High | Keep snap_proxy names. Do not linearly scale TPRR with snap%. Shrink proxy TPRR toward pos prior with n=implied routes. Blocking-TE exclusion needs charting. |
| M2 Routes | `ppg_v4.py` `shrink_series` | Bayes-style shrink exists for v4 components only | Med | Reuse for production features if a component model is ever promoted; not a substitute for true routes. |
| M2 Trench | `features._lag` `ol_upgrade_proxy` | Same-season sack rate vs t-1 | High (if used as PIT feature) | Drop from any preseason model. Use only `ol_upgrade_draft` (t-2 vs t-1) or licensed OL/DL grades × opponent. |
| M2 Trench | cache | No PBWR / PFF grades / YBC×run-D | High vs PFF framework | Do not fake with sack-rate. License or skip. |
| M2 Scheme | `org_features.py` | Binary `new_hc`/`new_oc`/`new_qb`; V2/V3 residuals failed | Med | Replace with traveling OC profile: NSPR, seconds/play, 11-personnel rate, shrunk over OC seasons. |
| M2 Scheme | `scheme_era.py` | League coverage prior, not team-neutral script | Med | Add PBP filter: score differential ±7, 1st/2nd down, clock > 2:00. |
| M2 Durability | `availability.py` | Injury bins, not hazard; no 1200-carry / 4500-route flags | Med | Cox/discrete-time hazard on lagged workload; add career carry/route cumulative features. Overlay stays off until gate passes. |
| M3 Models | `pyproject.toml` | No sklearn/XGB/LGBM/PyMC | — | Add optional `[trees]` extra only for the diagnostic below. |
| M3 Models | — | No identical-input linear vs tree benchmark | High (prevents false architecture bets) | See diagnostic plan. Do not ship trees until it loses or ties ridge on OOS MAE + CI. |
| M3 Models | `points.py` / `model.py` | No monotonic constraints | Low for linear | If trees are tested: constrain target share → receptions, carry share → rush attempts. Depth ≤ 3. |
| M4 Volume | `ppg_v4.py` `component_ppg` | Unconstrained per-player share×budget | High for any volume model | Softmax (or simplex projection) of θ_target, θ_carry over current team skill IDs so Σ share = 1 and Σ volume = team play cap. |
| M4 Volume | `projection_v2.py` `team_opportunity_budgets` | 2026 lagged TS mean Σ=0.666 (**33.39% leak**); RB touch column all 0 | High | Fix RB join; report 32-team leakage every board build; fail CI if mean \|Σ−1\| > 2% after reconcilation. |
| M4 Volume | `pbp_features.py` `backfield_touch_share` | Numerator carries+targets over team rushes+targets — not RB carry share | Med | Split `rb_carry_share` vs `rb_target_share`; do not mix into one “touch share” for budget math. |
| M5 CV | `points.py`, `model.py`, `backtest.py` | Walk-forward only; no K-Fold in src | — | Keep. Ban sklearn `KFold` in CI. |
| M5 Cohorts | `projection_baseline.assign_cohort` | Cohorts exist; FP Accuracy Gap formula absent | Med | Optional grader: 3-year rolling production at rank slot + Maxrank/Minrank multipliers. Not a projection. |
| M5 MC | `config.py` `MC_DRAWS=400` | Not 10k drafts; weekly noise not draft-order noise | Med | Title gate stays 400 weekly draws × 15 years × 8 slots (current protocol). 10k is a different experiment (ADP jitter). Do not change protocol mid-comparison. |
| M5 VORP | `lineup_ev.py`, `USE_DYNAMIC_VORP=False` | No 8% RB discount; no Roster Sharpe | Low | Do not add an untested 8% RB haircut. Static VORP already beat dynamic in ablation. Sharpe can be a research column, not a ship gate. |
| M6 Frozen | Spec A, DraftScore, slot policy, overlay, pick | Untouched by this audit | — | Keep. Research CLIs (`ppg-v4`, `ppg-v5`, `ppg-v6-rolling`, `projection-v2`) must not write `pick_dispatch` or `DRAFT_BANDS`. |
| M6 Promotion | no single gate function | 5-part bar is documentary | Med | Add `ppr_engine.promotion.evaluate(artifact)` that returns pass/fail on MAE CI, cohorts, title CI, disruption %, overlay. Default fail-closed. |

---

## Linear-vs-tree diagnostic assessment

**Missing as a same-X walk-forward.** Inference from existing identical-population tests:

- Ridge `e_ppg` **loses** to prior PPG (3.263 vs 3.064 MAE).
- v4 shrunk linear components **beat** prior and beat v5 xFP (source XGBoost weekly expectations) 2.846 vs 2.983.
- v6a 3-year rolling hybrid **beat** v4 on MAE (2.776) and **failed** title CI.

**Predictive ceiling is signal-limited** (volume simplex, true routes or honest proxies, player-vs-context efficiency) **and constraint-limited** (33% lagged share hole on the 2026 board). It is not tree-depth-limited. A tree on the current snap-proxy matrix would likely fit committee/role noise.

Construct (research-only, optional extra `ppr-engine[trees]`):

1. Design matrix = `EP_FEATURES` (or v4 lagged component inputs), same `MIN_GAMES`, walk-forward `season < year`.
2. Arm A: existing ridge (`points._fit_ridge`).
3. Arm B: LightGBM `max_depth=3`, `min_child_samples=40`, L1/L2 > 0, **no** future-year early stopping on the holdout (use last train year only).
4. Metric: PPG MAE + year-block CI of Δ(B−A). If CI includes 0 or B worse, stop. If B wins, still require championship + disruption bars before any DraftScore talk.

Command (once implemented): `uv run ppr-engine linear-vs-tree --league 8`

---

## Volume reconciliation gap (exact)

**2026 skill board, lagged target share, 32 teams**

- Mean Σ = **0.6661**
- Mean leakage = **33.39%** underallocation (`1 − Σ`)
- Max Σ = 0.897 (MIN); min Σ = 0.388 (NYJ)
- Teams with Σ > 1.15: **0**
- Teams with Σ < 0.70: **22 / 32**
- RB touch Σ: **0.00 on every team** (audit broken)

**Historical realized target share (in-season, same-season roster):** mean leakage **0.16%** — the identity holds.

**Historical lagged target share on the following year’s observed roster:** mean leakage **10.36%**.

Production does not currently consume a reconciled volume layer, so live DraftScore leakage of *projected* targets is undefined (no projection). Any 2026–2027 volume model that ships without a simplex will inherit the 33% board hole.

---

## Actionable refactoring plan (2026–2027 readiness)

Do not touch Spec A / DraftScore / slot policy / overlay / pick until a research arm clears the five bars.

1. **Keep the target split.** PPG MAE and games MAE stay separate headlines. Season PPR is the product, reported after the split. Validation: `uv run ppr-engine ppr-points-audit`.

2. **Volume simplex (highest-leverage new code).** New research module `src/ppr_engine/volume_simplex.py`: team play cap from lagged dropbacks/rushes (or schedule-implied totals); player logits from shrunk shares + vacated + draft capital; `softmax` within team × (pass targets vs rush attempts). Leakage CSV must show mean \|Σ−1\| < 0.02. Wire into v4-style component PPG only. Validation: unit test on a 4-player toy roster + `uv run ppr-engine ppg-v4` comparison (research).

3. **Do not add more snap-proxy “routes.”** v4 route tiers and v5 xFP already lost or failed title. Next efficiency work is PFF-style YBC (OL × opponent run-D) vs YAC (player) **if and only if** licensed grades exist. Otherwise skip.

4. **3-year rolling prior term** is the only Stage 1 change that beat v4 on MAE (`ppg_v6_rolling.py`, hybrid games-weighted). Re-run championship with opponent robustness if it is ever a promotion candidate. Still **not** production: title CI includes 0. Command: `uv run ppr-engine ppg-v6-rolling --league 8`.

5. **Linear-vs-tree diagnostic** (step above) before any boosting. If trees do not win MAE CI, freeze architecture on shrunk linear + simplex.

6. **Availability:** replace injury bins with a lagged-workload hazard; add career carries/routes. Overlay remains `production=false` until `overlay_gate.json` passes without raising harmful fades. Command: `uv run ppr-engine overlay-backtest`.

7. **Scheme:** stop using `new_hc` as a points feature. Add NSPR / pace / personnel from PBP, shrunk by OC identity. Test as V3-style residual **per cohort**, not pooled.

8. **Ensemble of public point projections:** still blocked (`output/ppg_v6_ensemble_data_gap.md`). Ingest dated CBS/ESPN/NumberFire **points**, not ADP.

9. **Promotion lock.** Implement fail-closed `promotion.evaluate`. Required: MAE CI vs the incumbent research champ (today: v4 blend or v6a hybrid on PPG; prior×e_games on season points); cohort tables; year-block CI; championship Δ vs production lo > 0; disruption % disclosed (v6a was 92.5% — treat high rewrite as a cost, not a plus).

10. **Scoring lock.** Any new file that scores PPR must call `scoring_hash()` and assert `dae0e05e986e5fe0`.

---

## Frozen production confirmation

This audit wrote `reports/quantitative_repository_audit.md` and a canvas only. It did not change Spec A, DraftScore, slot policy, overlay gate, or `ppr-engine pick`.
