# P1 condensed: hazard e_games championship gate

Scoring lock `ppr_8team_v1` / `dae0e05e986e5fe0`. Overlay `production=false`. 2026-08-27. Suite **130 passed**.

**Verdict: `promotable=false`.** Failing bar: `championship_title_ci`. Production bins remain. Nothing was written into `apply_2026.py`. Spec A, DraftScore, slot policy, and `ppr-engine pick` were not modified.

This was an **e_games-only** swap. Live `e_ppg` stayed the production ridge on every primary arm. Prior-year PPG × e_games is a **sensitivity**, not the primary result. A better isolated metric is not a better product. Bar 4 is not negotiable because this candidate already showed more promise (games-MAE) than v4/v6a.

---

## Verdict vs prior rejects

| Candidate | Isolated win | Championship vs production | Decision |
|---|---|---|---|
| v4 PPG blend | MAE 2.846 | CI includes 0 | reject |
| v6a hybrid | MAE 2.776 | Δ **+0.0082**, CI **[−0.029, +0.056]** | reject (`championship_title_ci`) |
| OC profiles | contingent_rb only | not a candidate | reject |
| **Hazard carve-out (P1)** | games MAE **3.601** vs 4.144 | Δ **+0.0000**, CI **[0.000, 0.000]** | **reject (`championship_title_ci`)** |

Same sentence as v4 and v6a: CI includes zero → **not proven**, regardless of games-MAE or season-PPR.

`promotion.evaluate()` on `e_games_carveout_hazard_qb_rb`:

| Bar | Result |
|---|---|
| oos_mae | PASS — 3.601 vs 4.144, Δ CI hi −0.505 |
| cohorts | PASS |
| year_block_ci | PASS |
| **championship_title_ci** | **FAIL** — lo ≤ 0 |
| disruption | PASS — pick-list rewrite **0.0%** disclosed |

---

## Constraint

Frozen: Spec A, DraftScore (δ = `e_ppg_z` only), slot policy, pick, overlay. Research module does not import `pick_dispatch`. `promotion.evaluate()` is the only path onto those surfaces.

Walk-forward (unchanged from `reports/availability_hazard.md`): skill player-seasons 2011–2025; `season < year` folds; knots on last training year; weekly `missed_any`; `e_games_hazard = Σ_t (1 − p_miss,t)` from preseason covariates only; year-block bootstrap `N_BOOT=400`, `BOOT_SEED=2026`. Season-PPR columns hold PPG at `prev_ppg` unless the ridge sensitivity is labeled as such.

P0 did not touch hazard inputs (display flags only). OOS games match the current feature_matrix (max|Δ|=0). Published numbers reconfirmed exactly.

---

## Reconfirmed games + season-PPR (PPG fixed at prior year)

n=8,517. Negative Δ = hazard better.

| Pos | n | Games MAE bins | Games MAE hazard | Δ games | Games CI | Season-PPR MAE bins | Season-PPR MAE hazard | Δ season |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| ALL | 8517 | 4.144 | **3.588** | **−0.557** | **[−0.656, −0.476]** excludes 0 | 45.46 | 42.15 | −3.32 |
| QB | 1089 | 3.938 | 2.351 | −1.586 | excludes 0 | 65.83 | 49.88 | −15.94 |
| RB | 2402 | 4.271 | 3.065 | −1.206 | excludes 0 | 45.45 | 37.28 | −8.18 |
| WR | 3223 | 4.251 | 4.162 | −0.088 | excludes 0 | 46.42 | 48.44 | **+2.01** |
| TE | 1803 | 3.910 | 4.006 | +0.094 | **includes 0** [−0.057, +0.238] | 31.45 | 32.71 | +1.26 |

CSV: `output/hazard_baseline_reconfirmation.csv`.

---

## WR regression — mechanism

Season-PPR MAE with PPG “held fixed” is `|prior_ppg × ê_games − actual_ppg × games|`, **not** `|prior_ppg × (ê − games)|`. Unweighted and PPG-weighted games MAE can both improve while season-PPR still gets worse.

WR_ALL (n=3,223): actual games **9.28**; bins mean 10.23 (bias +0.95); hazard mean **11.25** (bias **+1.97**). Hazard wins unweighted games MAE (4.162 vs 4.251) and PPG-weighted games MAE (3.781 vs 3.977) and still **loses** season-PPR (48.44 vs 46.42).

The games-MAE win is the healthy tail. Hazard is **worse** on WRs who played 0–8 games (more optimistic) and **better** on 13–17.

| Slice | n | Actual games | Bins MAE | Hazard MAE | Season-PPR bins | Season-PPR hazard |
|---|---:|---:|---:|---:|---:|---:|
| games 0–4 | 871 | 2.11 | 6.83 | **7.52** | 41.42 | **46.40** |
| games 5–8 | 556 | 6.46 | 3.34 | **4.25** | 38.17 | **44.60** |
| games 9–12 | 590 | 10.53 | 2.13 | 2.01 | 37.49 | 41.60 |
| games 13–15 | 628 | 14.16 | 3.13 | **2.25** | 45.30 | 45.93 |
| games 16–17 | 578 | 16.23 | 4.63 | **3.30** | 72.24 | **64.91** |
| low prior PPG | 1075 | 7.51 | 4.67 | 4.61 | 32.28 | 32.35 |
| mid prior PPG | 1074 | 7.45 | 4.64 | 4.81 | 48.53 | **52.18** |
| high prior PPG | 1074 | 12.89 | 3.44 | 3.07 | 58.48 | **60.80** |

WR is roster-relevant in 8-team PPR. Shipping a games model that makes WR season totals worse is a real regression wearing an aggregate games-MAE win as camouflage. CSV: `output/wr_regression_diagnosis.csv`.

---

## Carve-out (per-position selection, not a blend)

Not a new fitted weight. QB/RB use already-validated hazard; WR/TE keep already-validated bins. Full-hazard is disqualified as a ship candidate while WR season-PPR is worse.

| Arm | Pos | Games MAE | Δ games CI | Season-PPR Δ (prior PPG fixed) |
|---|---|---:|---|---:|
| full_hazard | ALL | 3.588 | [−0.656, −0.476] | −3.32 |
| **carve-out** | ALL | **3.601** | **[−0.593, −0.505]** | **−4.35** |
| carve-out | QB | 2.351 | excludes 0 | −15.95 |
| carve-out | RB | 3.065 | excludes 0 | −8.17 |
| carve-out | WR | 4.251 (= bins) | 0 | **0** |
| carve-out | TE | 3.910 (= bins) | 0 | **0** |
| full_hazard | WR | 4.162 | excludes 0 | **+2.02** (disqualified) |
| full_hazard | TE | 4.006 | includes 0 | +1.25 |

Surviving arm carried to championship: **`carveout_hazard_qb_rb`**. CSV: `output/position_carveout_evaluation.csv`.

---

## Cohorts and e_ppg sensitivity (carve-out vs bins)

Games-MAE advantage is concentrated where bins were least earned, not an aggregate illusion.

| Cohort | n | Games MAE carve-out | Δ vs bins | CI excludes 0? |
|---|---:|---:|---:|---|
| rb_committee | 77 | 1.64 | **−1.95** | yes |
| qb_component | 185 | 1.86 | **−1.52** | yes |
| contingent_rb | 1679 | 2.95 | **−1.16** | yes |
| rookie | 2265 | 4.05 | −0.56 | yes (includes QB/RB) |
| veteran_injury_return | 114 | 4.08 | −0.55 | yes |
| veteran_stable | 567 | 2.89 | −0.41 | yes |
| veteran_role_change | 2425 | 3.67 | −0.28 | yes |
| year2_3_wr / te_hierarchy / other | — | = bins | 0 | n/a (bins retained) |

Season-PPR, ALL n=8,517 (not the veteran n=6,534 ledger card):

| e_ppg source | Role | MAE bins | MAE carve-out | Δ | CI |
|---|---|---:|---:|---:|---|
| **ridge (primary)** | what a live swap would multiply | 50.74 | **44.99** | **−5.76** | [−6.20, −5.35] |
| prior_ppg (sensitivity) | stronger isolated rate baseline | 45.46 | **41.12** | **−4.35** | [−4.71, −3.93] |

Isolated-MAE verdict does **not** flip between sources. Prior-year PPG is still the stronger rate model; the games-side win is not an artifact of a weak ridge. CSV: `output/hazard_full_validation.csv`.

Ledger context (different population, veterans n=6,534): prior_ppg × bins **45.05**; production ridge × bins **49.71**. Oracle games only 29.4; oracle PPG only 26.3. Season error is ~50/50 rate vs games. Those P1 carve-out season-PPR rows do **not** promote the hazard.

---

## Championship (v6a protocol)

8-team snake, `MC_DRAWS=400`, `CHAMPIONSHIP_SEED=2026`, engine vs ADP-greedy. e_games swapped; e_ppg, e_ppg_z, p_model, health_factor, p_plays, ADP frozen.

**The swap was real.** Map coverage 2,426/2,521 skill rows (96.2%); 2,021 rows with |Δe_games| > 1e-9. Display `e_points` rank rewrite on OOS: **98.5%** of player-seasons move ≥1 rank.

**Picks and titles did not move.**

| | P(title) | Δ vs production | CI |
|---|---:|---:|---|
| production | 0.1194 | — | — |
| hazard carve-out | 0.1194 | **+0.0000** | **[0.000, 0.000]** |

Every slot 1–8: Δ = 0. Slot 1 remains the strongest engine seat at P(title)=0.196 vs ADP 0.137 — identical for both arms.

Pick-list disruption: **0.0%**. Do not analogize v6a’s 92.5% (that was an e_ppg swap that actually reordered the queue). The 98.5% is a **display** cost.

This zero is **structural**, not a noisy near-miss. It is still **not proven**. Do not treat Δ = 0 as a special pass.

CSVs: `output/hazard_championship_summary.csv`, `output/hazard_championship_by_slot.csv`. Artifact: `output/hazard_championship_artifact.json`. Eval: `output/hazard_promotion_eval.json`.

---

## DraftScore does not consume e_games

```
raw = α P_market + β (P_model × health_factor − P_market) + γ bonus + δ e_ppg_z
```

`health_factor` comes from `p_plays_pooled` (P(games ≥ 8)), **not** from `e_games`. Championship MC `_player_draw_params` uses historical `games` for weekly p_play, not board `e_games`.

A promoted hazard would only have improved the **display** season-PPR identity. Changing picks requires a **separate** DraftScore availability-weighting candidate (`reports/draftscore_availability_weighting_scoping.md`) with its own five bars. Scoping preview: if δ used z(e_points) instead of z(e_ppg), 43/73 injury-up movers would reorder ≥5 ranks. That work was not this task and was not run.

Two gates. Do not conflate them.

---

## What happens next

Bins remain. P1 is **tested-and-rejected**, joining v4, v6a, and OC profiles. Do not blend hazard and bins into a new fitted parameter. Do not silently edit `apply_2026.py`.

If picks should ever see availability, that is the already-scoped DraftScore candidate, fail-closed through `promotion.evaluate()`. Until then, δ stays `e_ppg_z`.

P2 (season-PPR metric card vs prior × e_games, incumbent 45.05 veterans) is **closed**: no arm beat the incumbent with CI excluding zero. Card: `reports/season_ppr_metric_card_report.md`. P3–P6 remain parked.

Long form: `reports/hazard_championship_gate_report.md`. Ledger: `reports/definitive_board_and_optimization_report.md`, `reports/project_state_and_accuracy_roadmap.md` §3.2/3.3.
