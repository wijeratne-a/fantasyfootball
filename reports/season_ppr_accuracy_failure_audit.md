# Season-PPR Accuracy Failure Audit

Generated 2026-08-28 05:55 UTC. Model `season_ppr_failure_audit_2026.08.27`. Scoring lock `ppr_8team_v1` hash `dae0e05e986e5fe0`.

Research only. Frozen production surfaces (Spec A, DraftScore, slot policy, pick, overlay) were not modified. `apply_2026.py` was not rewritten. `promotion.evaluate()` remains the only fail-closed path to a pick-affecting surface.

## What this audit is willing to call “more accurate”

A candidate must beat **prior-year PPG × production bins** on veteran season-PPR MAE with a year-block bootstrap CI whose **upper bound is below 0**, must not reverse on QB/RB/WR/TE, and must show via the oracle decomposition whether the gain is rate, games, or both. A point estimate is a hypothesis. Oracle-games MAE ~29.40 and oracle-PPG MAE ~27.55 are why an MAE-below-20 target is not a serious goal on this information set.

---

## 1. Is 49.33 vs 45.05 real?

**Yes, on the current codebase, on the exact matched veteran rows.**

| Quantity | Published | Recomputed | Stable |
|---|---:|---:|---|
| n veterans | 6534 | 6534 | True |
| prior_ppg × bins season MAE | 45.05 | 45.05 | True |
| ridge × bins season MAE | 49.33 | 49.33 | True |
| prior PPG MAE | 3.064 | 3.064 | True |
| ridge PPG MAE | 3.263 | 3.263 | True |
| v4 PPG MAE | 2.846 | 2.846 | True |
| v6a PPG MAE | 2.776 | 2.776 | True |
| oracle games (prior × actual games) | 29.40 | 29.40 | True |
| oracle PPG (actual PPG × bins) | 27.55 | 27.55 | True |

Drift list: `none`. Same-row file: `output/season_ppr_failure_reproduction.csv`. Both arms share `bins_e_games`. Scoring hash is attached to every reproduction row. Duplicate player-season keys are flagged in `row_validated_same_population`.

The **live 2026 board** is a pooled eligible-history ridge fit, not this walk-forward OOS. The 49.33 number is the OOS identity of the production *family*, not a claim that Jefferson’s 176.4 was produced by leave-one-year.

---

## 2. Why ridge loses — mechanism, not vibe

### Algebra

Let `r` = ridge E[PPG|active], `p` = prior PPG, `ĝ` = bins E[games], `g` = actual games, `y = ppg · g`.

```
r·ĝ − y = r·(ĝ − g) + g·(r − ppg)
(r·ĝ − y) − (p·ĝ − y) = ĝ·(r − p)
```

The season-MAE gap is **not** `mean(g) × ΔPPG_MAE`. Isolated PPG MAE gap is **+0.199**. Times mean actual games (9.66) that would be **+1.93** season points. Observed season MAE gap is **+4.28**. Unexplained beyond naive multiplication: **+2.35**.

`E[|ĝ (r−p)|]` = 17.78 vs `E[ĝ] E[|r−p|]` = 19.84. The difference (-2.06) is the concentration of rate disagreement on high-`ĝ` rows.

Oracle-games (actual games, candidate rate): prior **29.40**, ridge **28.30** (gap -1.10). Games-only error (actual PPG × bins) **27.55** is shared by both arms and is not why ridge loses.

Mean(ridge − prior) PPG = +0.797 (signed shrinkage). Corr(ridge rate residual, games residual) = 0.417.

### Where the extra loss sits

- **QB:** n=863 prior MAE 63.74 ridge 72.93 Δ +9.18 CI [6.586, 12.097] winner=prior
- **RB:** n=1843 prior MAE 45.14 ridge 49.05 Δ +3.90 CI [2.061, 6.841] winner=prior
- **WR:** n=2448 prior MAE 45.50 ridge 49.04 Δ +3.54 CI [1.939, 5.808] winner=prior
- **TE:** n=1380 prior MAE 32.44 ridge 35.46 Δ +3.03 CI [1.539, 4.971] winner=prior

**Actual-games buckets**

- **0-4:** n=1555 prior MAE 32.77 ridge 47.04 Δ +14.27 CI [12.039, 17.895] winner=prior
- **5-8:** n=1182 prior MAE 35.33 ridge 38.33 Δ +3.00 CI [0.695, 6.545] winner=prior
- **9-12:** n=1200 prior MAE 36.54 ridge 33.15 Δ -3.39 CI [-5.344, -1.044] winner=ridge
- **13-15:** n=1363 prior MAE 48.11 ridge 47.00 Δ -1.11 CI [-2.358, 0.209] winner=tie_ci_includes_zero
- **16-17:** n=1234 prior MAE 74.73 ridge 81.07 Δ +6.34 CI [4.383, 8.715] winner=prior

Season MAE gap on 0–4 games: +14.27; on 9–15: -2.18; on 16–17: +6.34.

Ridge is trained on `games ≥ 8` then scored on all veterans, including 0–7 game seasons. Prior PPG has no such train filter. That is a **target/population mismatch**, not a join bug.

Signed mean(ridge − prior) = +0.797 PPG: ridge **inflates** relative to last year on average. Combined with bins that still project double-digit games for players who then play 0–4, that is washout over-projection (0–4 signed bias: prior +30, ridge +47). On 16–17 game seasons both arms under-project, and ridge is **more** pessimistic (Δ +6.34). Regression-to-the-mean: too high on washouts, too low on iron-man producers.

A PPG-only dashboard would mislead: oracle-games (rate × **actual** games) is ridge **28.30** vs prior **29.40** (ridge slightly better once games error is removed). Unweighted PPG MAE still favors prior. Season PPR with **bins** favors prior by 4.28. Bins multiply the exact rate errors ridge makes on low-availability players (corr(rate residual, games residual) = 0.417; both-overestimated n=2568). Improving unweighted PPG, or even games-weighted rate, is not sufficient. The product with bins is the target.

### Why v4 / v6a isolated PPG wins did not become season-PPR wins

v4 PPG MAE 2.846 and v6a 2.776 beat prior 3.064 on the same veterans. P2 already showed × bins: v4 Δ −0.016 CI crossing zero; v6a Δ −0.063 CI crossing zero. Isolated PPG error is cheapest to cut on low-games, high-noise rows. Season PPR weights those rows by a small `ĝ` and weights 16–17 game stars by ~16–17. The product does not commute with MAE. Until a rate model beats prior on the **high-games / high-prior-PPG** slices with a CI, it cannot beat 45.05.

---

## 3. What the limitation actually is (quantified, not one slogan)

| Candidate label | Evidence | Verdict |
|---|---|---|
| Data integrity / silent fill | PIT ledger + silent-fill scan in `output/pit_and_integrity_audit.csv` | Not the 4.28 gap — unallowlisted=0, unique keys, scoring hash locked |
| Feature timing / leakage in EP_FEATURES | Lineage: ridge inputs are lagged player stats; `ol_upgrade_proxy` / `qb_upgrade_proxy` are same-season **and not in EP_FEATURES** | Not the ridge loss. Do not add them. |
| Train/apply protocol | 2026 pooled fit ≠ OOS walk-forward; prev_* overwrite is correct for 2026 | Explains why the live board is not numerically the OOS 49.33; does not excuse OOS loss |
| Weak / collinear features displacing prev_ppg | Ablation ladder vs prior_ppg, not vs ridge | See §4 |
| Wrong decomposition (independence of rate and games) | Interaction CSV; corr 0.417 | Secondary; product of two conditionals is biased if injury-affected PPG ≠ healthy PPG, but games-only MAE 27.55 is shared |
| Irreducible variance | Oracle games 29.40 / oracle PPG 27.55 vs incumbent  45.05 | Large remaining error even with one side perfected |
| Model architecture (need trees / DL) | Prior linear-vs-tree on identical inputs favored linear; this audit’s ablation is still linear | Architecture is not the diagnosed failure |

**Dominant OOS mechanism: the live ridge is a worse rate estimator than last year’s PPG, and that extra rate error is multiplied by bins and concentrated on tails.** Integrity issues exist in the repo’s history; they are not required to explain 49.33 vs 45.05 on this locked panel.

---

## 4. Ridge technical audit

Standardization: `_fit_ridge` uses **train-fold** μ/σ; `_predict_ridge` applies those frozen stats. Confirmed in `points.py`. Clip `EP_PPG_CLIP=(0,45)` — see `output/ridge_fallback_clip_audit.csv`. Mean fallback only if n<25, which does not fire on QB/RB/WR/TE folds in this window.

**Ablation vs prior_ppg × bins (walk-forward, no new features)**

- `prior_ppg_only`: PPG MAE 3.064, season MAE 45.05, Δ +0.000 CI [0.000, 0.000] → **incumbent**
- `prior_ppg_plus_volume`: PPG MAE 3.095, season MAE 47.84, Δ +2.974 CI [2.349, 3.466] → **hurts**
- `prior_ppg_plus_volume_efficiency`: PPG MAE 3.100, season MAE 47.83, Δ +2.964 CI [2.366, 3.460] → **hurts**
- `prior_ppg_plus_volume_efficiency_age`: PPG MAE 3.145, season MAE 47.86, Δ +2.997 CI [2.367, 3.512] → **hurts**
- `full_ep_features`: PPG MAE 3.145, season MAE 47.86, Δ +2.997 CI [2.367, 3.512] → **hurts**

If `full_ep_features` hurts or is neutral vs `prior_ppg_only`, the extra columns are not paying rent. That is a **feature-information** finding, not a reason to try XGBoost on the same matrix.

Coefficients / VIF: `output/ridge_coefficients_last_fold.csv`, `output/ridge_vif.csv`.

Last-fold (train season < 2025) signs that collinearity explains: WR `prev_route_participation` **negative** after target share; TE `prev_route_participation` and `prev_sum_targets` **negative** given `prev_target_share`; RB `prev_backfield_touch_share` VIF **126** vs `prev_sum_carries` VIF **89**; QB pass-attempt/carry/games VIFs **20–23**. Clip `(0, 45)` binds on **5** veteran OOS QBs (the floor, not an elite ceiling) and **0** 2026-board rows. Mean fallback does not fire.

Ablation n=6,108 is the subset where custom ridge produced a prediction (426 veteran rows, mostly the first walk-forward year, have no custom-ridge pred). The hurt CI is not a sample-size artifact.

---

## 5. Games side (diagnosis only — P1 stays closed)

Bins error is the shared `actual_ppg × bins` term. Localization by injury-out bins, age, team-change, and games buckets is in `output/season_ppr_failure_localization.csv`. This audit does **not** introduce hazard as a fifth arm. P1 already showed a games MAE win for QB/RB that does not survive championship because DraftScore does not consume `e_games`. Empty 2026 injury feed is current-board uncertainty, not the historical 45.05.

---

## 6. Did the engine pick better players than ADP?

This is **not** season-PPR MAE. Decision audit: `output/historical_draft_decision_audit.csv`.

Do **not** cite 19.6% vs 13.7% as the current DraftScore result. That figure is from a **projection_v2 / prod_e_ppg championship ranking**, a different picker than DraftScore snake. Fresh numbers from this audit:

- Slot 1 engine title rate: **26.7%** vs ADP **20.0%** Δ **0.076** CI [-0.200, 0.333]. **CI includes 0. Slot 1 is not a proven title edge.**
- Pooled slots engine title: **9.2%** vs ADP **12.5%** Δ **-0.029** CI [-0.117, 0.050]. Point estimate is **worse** than ADP; CI includes 0 so pooled engine is **indistinguishable from ADP**, not better.
- Mean pick-level PPR regret (ADP greedy alternative − engine pick, slot 1): **-0.707** (negative = engine scored more PPR at the pick than the ADP alternative).
- Round-range mean regret (all slots): r1–3 **0.391**, r4–7 **-3.758**, r8+ **-2.194**. Early rounds are the weak spot; middle rounds are where pick-level PPR looks better.
- This re-run **matches** `draft_backtest.json` (2026-08-22): pooled 9.17% vs 12.5%, slot 1 26.7% vs 20.0%. The CI is new. **19.6% vs 13.7% is a different picker (projection_v2 e_ppg rank) and is retired as a DraftScore citation.**

Hindsight-best-available-by-actual-PPR is reported only as a ceiling in the draft module logs, never as the primary baseline.

### Board flags vs realized error

See localization for team-change and short-sample. `data_completeness` is **not** confidence. P4 conformal coverage failed; residual bands are at most directionally wider for movers. Team-change movers have a **larger** ridge season MAE gap than stayers (Δ +4.76 vs +4.10) and a **positive** signed bias (+17.6 vs −8.5): the P0 team-change warning is directionally useful as a risk label, not as a score rewrite (P3 remap lost). Avoiding low-completeness names at equal ADP was not identifiable on year boards (`avoid_low_completeness_helps`=False). Do not assume that filtering flags improves titles.

---

## 7. Integrity

- No FAIL rows. Silent-fill unallowlisted=0. Duplicate player-seasons=0. Scoring hash locked. Published MAEs stable.
- note `ridge_train_min_games_vs_eval_all_veterans`: train games>=8; OOS season-PPR eval includes 0-7 game seasons
- note `pooled_2026_fit_vs_walkforward_oos`: live board fits ridge on all eligible hist; 49.33 is walk-forward OOS. Do not mix.

Full ledger: `output/pit_and_integrity_audit.csv`. Silent-fill allowlist was not weakened.

---

## 8. Highest-priority next action

**Keep prior_ppg × bins as the season-PPR display incumbent; do not promote ridge, v4, or v6a**

Mechanism: Ridge isolated PPG MAE is 0.20 worse; × bins yields ~4.3 season MAE worse. v4/v6a isolated PPG wins evaporate under × bins (CI includes 0).

What would prove it wrong: season-ppr-card: candidate × bins MAE vs prior × bins with year-block CI upper < 0 and no QB/RB/WR/TE reversal

Success: CI upper bound on ΔMAE < 0 on veterans; no position reversal

Ranked plan: `output/season_ppr_accuracy_recovery_plan.csv`. Dead ends listed there include trees-on-current-features, raw xFP repeat, generic OC flags, untime-stamped news, and P6/availability-weighting as a sneak path.

---

## 9. What to trust today vs what not to trust

**Trust**

- Prior-year PPG × production bins as the honest veteran season-PPR reconstruction (MAE 45.05).
- The oracle floors: even perfect games leaves ~29.4 MAE; even perfect PPG leaves ~27.6.
- P0 display flags as *labels* (team change, limited history, overlay not applied). Team-change is associated with error in localization — useful as a warning, not a score rewrite (P3 remap lost).
- DraftScore as a **pick queue**, not as a season-total forecast. Title claims need the CIs in §6, separately for slot 1 and pooled.
- Scoring lock `dae0e05e986e5fe0`.

**Do not trust**

- Live `e_points` / ridge × bins as more accurate than last year × bins. It is worse on the locked veteran panel.
- Isolated PPG leaderboards (v4 2.846, v6a 2.776) as evidence the season forecast is better.
- `data_completeness` as probability of being right.
- Residual P10/P90 as calibrated intervals (P4 coverage failed).
- Stale “slot 1 19.6% vs ADP 13.7%” as the current DraftScore championship result.
- Any vendor or architecture pitch that does not name a slice in `season_ppr_failure_localization.csv` and a CI vs **prior × bins**.

Jefferson’s board 176.4 remains the production ridge × bins *display* identity. It is not an accuracy certificate.

---

## Artifacts

- `src/ppr_engine/season_ppr_failure_audit.py`
- `src/ppr_engine/draft_decision_audit.py`
- `output/season_ppr_failure_reproduction.csv`
- `output/season_ppr_failure_localization.csv`
- `output/ridge_feature_lineage.csv`
- `output/ridge_ablation_ladder.csv`
- `output/ridge_fallback_clip_audit.csv`
- `output/rate_games_interaction_audit.csv`
- `output/historical_draft_decision_audit.csv`
- `output/pit_and_integrity_audit.csv`
- `output/season_ppr_accuracy_recovery_plan.csv`
