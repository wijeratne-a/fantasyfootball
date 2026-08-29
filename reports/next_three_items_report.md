# Next three queued items

Generated 2026-08-25 · scoring lock `ppr_8team_v1` hash `dae0e05e986e5fe0`.

Research/reconciliation only. Order was Part 1 → Part 2 → Part 3 as queued. Part 1’s result did **not** justify reordering or switching Parts 2–3 onto trees.

`uv run pytest tests/ -v`: **94 passed, 0 failed** (includes `test_injury_join.py` after the listing fillna).

Part 2 was **re-run** after `features._fillna_injury_weeks_covered_seasons` so the bins arm and `prev_injury_out_weeks` are the post-fix matrix. Parts 1 and 3 do not read that field; they were not re-run. Overlay re-check is unchanged (`production=false`).

Commands: `uv run ppr-engine linear-vs-tree --league 8`; `uv run ppr-engine availability-hazard`; `uv run ppr-engine oc-profiles --league 8`; overlay re-check `uv run ppr-engine overlay-backtest`.

`role_rz_gap` and catchable-rate-as-receiver-effect remain **candidates**, not production features.

---

## Frozen surfaces

This task did not modify Spec A (`PE_FEATURES_A`), DraftScore, slot policy, the overlay gate’s production flag, `ppr-engine pick`, `pick_dispatch.py`, or `DRAFT_BANDS`. `promotion.evaluate()` remains the sole fail-closed path to those surfaces. `linear_vs_tree.py`, `availability_hazard.py`, and `oc_profiles.py` pass the AST isolation check against `pick_dispatch`. LightGBM is an optional `[trees]` extra only.

Overlay re-check (unchanged policy outcome): `output/overlay_gate.json` **`production=false`**, `policy=off`. Official overlay still does not beat no-overlay without high harmful fades (games MAE 4.135 vs 4.131). `LIVE_OVERLAY_PRODUCTION` remains `False`.

---

## Part 1 — Linear vs tree

**Arm A chosen:** PPG v4 `pred_blend_t2` (shrunk lagged-component blend). Ledger: v4 2.846 vs prior-only 3.064 vs `points.py` ridge 3.263 on n=6,534 veterans. Ridge is not the comparison target.

**Arm B:** LightGBM `max_depth=3`, `min_child_samples=40`, `lambda_l1=0.1`, `lambda_l2=1.0`, monotone +1 on target-share/receptions and carry-share/carries. Walk-forward `season < year`. Early stopping used only the last **training** year.

Identical inputs: lagged columns `component_ppg` already reads (`TREE_FEATURES`). No `role_rz_gap`, no catchable rate, no age.

### Walk-forward (year-block bootstrap n=400)

| cohort | n | arm_a_mae | arm_b_mae | Δ (B−A) | CI | winner | CI excludes 0 |
|---|---:|---:|---:|---:|---|---|---|
| ALL | 8872 | 2.874 | 3.107 | +0.228 | [0.079, 0.429] | arm_a | yes |
| veteran_all | 6534 | 2.846 | 3.014 | +0.162 | [−0.039, 0.443] | tie | no |
| rookie | 2351 | 2.947 | 3.363 | +0.414 | [0.260, 0.557] | arm_a | yes |
| year2_3_wr | 877 | 2.844 | 2.944 | +0.095 | [−0.086, 0.319] | tie | no |
| contingent_rb | 1753 | 2.834 | 3.014 | +0.175 | [0.008, 0.425] | arm_a | yes |
| rb_committee | 78 | 4.113 | 5.562 | +1.336 | [−0.446, 3.398] | tie | no |
| veteran_injury_return | 120 | 3.053 | 3.389 | +0.334 | [−0.010, 0.713] | tie | no |
| veteran_role_change | 2345 | 2.821 | 2.912 | +0.087 | [−0.055, 0.268] | tie | no |
| veteran_stable | 673 | 2.597 | 3.050 | +0.429 | [−0.001, 0.974] | tie | no |
| te_hierarchy | 329 | 2.019 | 2.067 | +0.048 | [−0.145, 0.309] | tie | no |
| qb_component | 221 | 4.536 | 4.539 | −0.012 | [−0.410, 0.477] | tie | no |
| other | 125 | 3.096 | 3.124 | +0.021 | [−0.169, 0.268] | tie | no |

Veteran_all n=6,534 and Arm A MAE 2.846 match the published v4 ledger exactly.

### Verdict (unhedged)

Arm B **does not beat** Arm A with a CI excluding zero in aggregate or in any cohort. Where the CI excludes zero (ALL, rookie, contingent_rb), **linear wins**. The documented MAE plateau is **signal-limited, not architecture-limited**.

**Recommendation:** freeze on shrunk linear + (if separately validated) the volume simplex. Deprioritize further model-family experiments. Do not add LightGBM to `points.py`, `ppg_v4.py`, or any production path. Redirect remaining research toward feature acquisition (`role_rz_gap` / red-zone share as a *future* candidate; traveling OC profiles tested in Part 3).

**Cost:** optional `[trees]` extra only; unused in production.

---

## Part 2 — Injury / durability hazard

### Data audit

See `output/hazard_data_audit.csv`.

| Need | Status |
|---|---|
| Career carries / targets / attempts per week | Computation from `player_weeks` (2010–2025). Built. |
| Career routes | **Unavailable** as charted routes (PFF paid). Proxy: `snap_counts.offense_snaps` 2013+ labeled snap-proxy; pre-2013 uses career targets. |
| Games-missed weekly | Built: skill player-season × team REG weeks. `missed_any` rate **0.409**; not a true weekly 53-man (rosters are sparse early-week). |
| Injury vs other absence | Separable: `injuries.report_status` Out/IR. Injury-week rate **0.030**. Other misses (inactives, scratches, suspensions) are the bulk of `missed_any`. |
| Dated injury-report archive | Historical `date_modified` exists; **current-year coverage still incomplete**. No fuller free archive found. **Exhausted.** Games-missed is the outcome; injury-report granularity was not fabricated. |

### Specification

Discrete-time logistic `P(miss week t)` by position. Games arm uses `missed_any` (maps to games played). Durability knots use `missed_injury` only — summing P(Out) into e_games would ignore healthy inactives and is not a fair bins comparison.

Walk-forward `season < year`. Preseason features: career workload entering the season, age, week, prior games, prior injury-out weeks, recent-4-week carries.

### Knots (median across folds, injury outcome)

| pos | hypothesized | data-supported (median) |
|---|---:|---:|
| RB | 1,200 career carries | **1,000** |
| WR | 4,500 career routes | **3,000** snap-proxy snaps (not charted routes) |
| TE | 4,500 (route hyp. reused) | **1,500** career targets — different scale; hyp. does not transfer |
| QB | 4,500 pass attempts (analogue) | **3,500** |

The 1,200-carry / 4,500-route round numbers are **not** the data-supported breakpoints. WR 4,500 was tested as a candidate on a labeled snap proxy, never as true routes.

### Games evaluation (PPG held fixed at `prev_ppg`)

Refreshed on the post-fillna `feature_matrix`. The hazard already used `prev_injury_out_weeks.fillna(0)` as a covariate, so **hazard MAE did not move**. Bins MAE improved slightly because production `e_games` no longer maps never-listed to `unk`. The hazard’s lead over bins therefore **shrank** a little; the CI still excludes zero for ALL / QB / RB / WR.

| position | n | bins MAE games | hazard MAE games | Δ | CI | season PPR Δ (PPG fixed) |
|---|---:|---:|---:|---:|---|---:|
| ALL | 8517 | 4.144 | 3.588 | **−0.557** | [−0.656, −0.476] | −3.32 |
| QB | 1089 | 3.938 | 2.351 | **−1.586** | [−1.788, −1.396] | −15.94 |
| RB | 2402 | 4.271 | 3.065 | **−1.206** | [−1.287, −1.132] | −8.18 |
| WR | 3223 | 4.251 | 4.162 | **−0.088** | [−0.196, −0.005] | **+2.01** |
| TE | 1803 | 3.910 | 4.006 | +0.094 | [−0.057, 0.238] | +1.26 |

Pre-fix ALL delta was −0.604 [−0.677, −0.544]. Same verdict, slightly fairer baseline.

### Verdict (unhedged)

The hazard **clears a CI-excluding-zero games-MAE improvement** for ALL, QB, RB, and WR. TE does not (CI includes zero). WR’s games win does **not** translate to season-PPR with PPG held fixed (PPR MAE rose +2.01) — games error and high-PPG mass are not the same thing.

This is a real availability-model result. It does **not** authorize touching the overlay gate or any production surface. Overlay policy independently **fails** (`production=false`). A better games model and a safe draft overlay are two different questions.

**Cost:** no new required dependency. Complexity is a weekly panel + per-position logit. At-risk construction is a season-roster × schedule proxy, not official inactives.

---

## Part 3 — Traveling OC / play-caller profiles

### Data audit

See `output/oc_profile_data_audit.csv`.

| Need | Status |
|---|---|
| Coordinator identity | **Partial.** Community PFR-derived table (jchernak96, 2006–2021, offense fill 100%) + Wikipedia infobox OC when present 2022–2026 + HC as labeled `playcaller_proxy_hc`. Titled-OC share **78.7%** of 544 team-seasons. PFR live scrape is HTTP 403. Mid-season OC changes are **season-modal** — week-level play-caller unavailable, documented, not interpolated. |
| Neutral-script filter | **Not** in `scheme_era.py` (that file is league two-high/single-high calendar). Built: \|score\|≤8, downs 1–2, half clock >120s. |
| 11 vs 12/13 personnel | nflverse `load_participation` `offense_personnel`, **2016–2025** (478,989 plays). **2011–2015 gap — not interpolated.** |
| RZ/GL coordinator tendency | Built from `pbp_slim.yardline_100` as a **profile dimension** linked to explainability `role_rz_gap`. Not adopted as a player feature. |

Unit test: synthetic multi-team coordinator history — profile carries forward on a job change and does not reset to the new team’s prior OC; first-year play-callers receive the league prior (`shrink_series` / k=8, recency 0.70^age).

### Residual evaluation (V3-style, by cohort; baseline = shrunk prior PPG)

| cohort | n | baseline MAE | with OC MAE | Δ | CI | CI excludes 0 |
|---|---:|---:|---:|---:|---|---|
| ALL | 6108 | 3.082 | 3.118 | +0.037 | [0.009, 0.063] | yes (OC **worse**) |
| year2_3_wr | 815 | 3.124 | 3.292 | +0.169 | [0.087, 0.254] | yes (worse) |
| **contingent_rb** | 1644 | 3.055 | 3.024 | **−0.031** | **[−0.061, −0.002]** | **yes (better)** |
| rb_committee | 68 | 4.030 | 4.030 | 0 | [0, 0] | no (n_train < 80; residual not fit) |
| veteran_injury_return | 111 | 3.011 | 2.988 | −0.026 | [−0.222, 0.147] | no |
| veteran_role_change | 2205 | 3.007 | 2.979 | −0.028 | [−0.064, 0.003] | no |
| veteran_stable | 624 | 2.649 | 2.932 | +0.283 | [0.204, 0.374] | yes (worse) |
| te_hierarchy | 305 | 2.091 | 2.224 | +0.134 | [0.052, 0.230] | yes (worse) |
| qb_component | 206 | 6.170 | 6.103 | −0.066 | [−0.211, 0.085] | no |
| other | 117 | 3.544 | 3.540 | −0.006 | [−0.116, 0.110] | no |

### Verdict (unhedged)

**One cohort-specific win:** `contingent_rb`, Δ −0.031 PPG, CI barely excludes zero. Do **not** generalize. Pooled ALL, `veteran_stable`, `year2_3_wr`, and `te_hierarchy` got **worse** with CIs excluding zero.

This does **not** change `org_features.py` production usage. Spec A does not consume those binary flags. A 0.03 PPG cohort residual is not a repo-wide architecture or feature change.

**Cost:** new personnel cache (2016+); coordinator identity is still a labeled mix of OC names and HC proxies.

---

## Does Part 1 change Parts 2 and 3?

**No.** Trees did not win in any cohort, including `rb_committee` (the most plausible nonlinear role-share case) and `contingent_rb` (linear **beat** the tree). Parts 2 and 3 stay discrete-time logistic and linear residual. There is no stated reason to put a tree on the hazard or the OC residual.

Part 1’s signal-limited verdict **does** raise the priority of feature work over more model families. That is why Part 3 still ran, and why `role_rz_gap` remains the next *feature* candidate — not a tree.

---

## Combined recommendation

**Nothing from this task is ready for `promotion.evaluate()` to return `promotable=True`.**

| Candidate | Enter evaluate() pipeline? | Still needed |
|---|---|---|
| LightGBM / any tree on v4 inputs | **No. Reject.** | — |
| Availability hazard as e_games | **Not yet.** Games MAE cleared (ALL/QB/RB/WR). | Independent overlay pass (**currently fails**), championship simulation, disruption cost, TE non-win, WR PPR-held-fixed regression. Overlay and games-MAE are different questions. |
| Traveling OC residual | **Not as pooled.** `contingent_rb` only, tiny Δ. | Full-model year-block CI, championship, disruption. Do not ship a cohort residual that hurts `veteran_stable`. |
| `role_rz_gap` / catchable-as-receiver | **Not this task.** | Own five-bar gauntlet. |

Redirect research budget toward **feature acquisition** (red-zone share as a distinct volume feature; better coordinator-identity years 2022+; true routes if a paid source is ever authorized) rather than more learners.

---

## Confirmation

Spec A, DraftScore, slot policy, the overlay gate (`production=false`), and `ppr-engine pick` were not modified by this task. Isolation: research modules do not import `pick_dispatch`. Scoring hash `dae0e05e986e5fe0` is asserted in every new module that reports PPR totals.
