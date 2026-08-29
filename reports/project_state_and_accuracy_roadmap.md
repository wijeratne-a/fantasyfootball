# Project state and accuracy roadmap (condensed, complete)

**As of:** 2026-08-27  
**League:** 8-team full PPR snake, slot 1, 1QB / 2RB / 2WR / 1TE / 2FLEX  
**Scoring lock:** `ppr_8team_v1` / hash `dae0e05e986e5fe0`  
**Live board:** `output/board_2026_8.csv` (222 skill players) after ingest → analyze → apply-2026  
**Display board:** `output/definitive_player_board.csv`  
**Draft-prep join:** `output/draft_prep_board.csv`  
**Does not change** Spec A, DraftScore, slot policy, overlay, or `ppr-engine pick`.

**Goal:** high confidence without overfitting, daily-current news, high accuracy in expected points per season.

---

## 0. Verdict

**Process-clean, product-incomplete.**

Process-clean: walk-forward is real; `promotion.evaluate()` is fail-closed; silent-fill evals exist; injury never-listed bug found and closed; volume simplex research-only; trees lost a controlled test and were not swapped in; overlay failed its gate and is off DraftScore; 2026 board is usable for an 8-team draft **if** you draft off ADP + DraftScore and read P10–P90 instead of treating `e_points` as a promise.

Product-incomplete: a daily-updating, well-calibrated, high-accuracy **season PPR forecast** is not what production optimizes, not what DraftScore consumes, and not what the live data path can support.

Three facts that prevent misreading the rest:

1. **Production does not pick from expected season points.** It picks Spec A P(elite) plus a small within-position `z(e_ppg)` term. `e_points = e_ppg × e_games` is a display identity. Folding it into pick priority would reorder **43 of 73** injury-up movers by ≥5 ranks and has not cleared `promotion.evaluate()`.
2. **Live PPG is not the best isolated PPG model in-repo.** Ridge MAE **3.263**; last-year PPG **3.064**; v4 blend **2.846**; v6a hybrid **2.776**. Ridge is live because nothing that beats it cleared the championship-title CI. Discipline, not accuracy.
3. **`information_confidence=high` is not a tight forecast.** It means GSIS id, team, ADP, and role/health fields are present. Josh Allen is high-info with P10–P90 **218–403**. Love is low-info with a **47.1** placeholder and P10 = 0. Treating “high” as “we know this player” is the failure mode recent work was built to prevent.

Getting to the stated goal is dedicated research-and-promotion tasks, not a polish pass on the CSV.

---

## 1. What it is vs what the destination is

**What it is:** 8-team full-PPR **draft engine** — frozen scoring spec, frozen elite-finish logit (Spec A), frozen DraftScore, fail-closed overlay, research layer isolated from `pick_dispatch`.

Live pick path:

```
ingest → feature_matrix → apply_2026
  → Spec A P(elite)
  → ridge e_ppg  →  z(e_ppg) as DraftScore δ
  → bins e_games →  e_points for display only
  → overlay labels (production=false; does not write e_games)
  → slot policy + pick_dispatch
```

ADP is market cost of a pick, not a projection. Ranking by ADP is who is on the clock. Ranking by `e_points` takes QBs first (~14 games, high PPG floor).

**What the destination is:** a **season-points product**.

| Desired property | Requires | Exists today |
|---|---|---|
| High accuracy in expected points per season | A model whose *target* is season PPR (or a reconciled PPG × games product evaluated as season PPR), walk-forward, cohort-split, championship-gated | Display identity `e_ppg × e_games`. Production pick ignores it. Veteran season MAE of the honest baseline is **~45 points**. |
| High confidence without overfitting | Calibrated intervals (P10/P90 coverage actually ≈ 10/90), not join-completeness labels; no in-sample refit; no news-text features fit on this year’s rumors | Empirical residual bands by cohort (min n=80). P50 = point estimate, not residual median. Information confidence ≠ interval calibration. |
| Up-to-date daily news | Dated, time-valid, as-of injury/role/transaction feed allowed to write `e_games` and/or role only after a gate that does not raise harmful fades | Curated 5-row `injury_overrides.csv` (as_of 2026-08-21). Overlay production=false. `injuries_2026` = **0 rows**. Depth charts max season **2024**. Team-change is computed (P0) but does not remap N-1 role. |

Those three fight if you are sloppy. Daily news without a time-valid gate overfits August narratives. Tighter intervals without coverage tests fake confidence. A better MAE that rewrites **92%** of historical pick lists and fails the title CI overfits the metric instead of the decision.

Existing discipline is the right instinct, applied to **draft P(elite)**. The destination is **season expected points + live news**. Related, not the same system.

**Four numbers that look like “the player’s score”:**

| Number | Source | Used to pick? | Honest reading |
|---|---|---|---|
| `e_ppg` | `points.py` ridge | Yes, as `e_ppg_z` only | Rate when active. Loses isolated MAE to last-year PPG. |
| `e_games` | injury-bin availability, post never-listed fill | No | Durability. Overlay multipliers labeled, not applied. |
| `e_points` | product of the two | No | Season-total headline. QBs dominate the sort. |
| Spec A `p_model` | linear logit P(elite) | Yes — this is the engine | Probability of an elite finish, not expected points. |

Plus market: ADP, `p_market`, mispricing. Plus overlay labels that do not write scores.

Making `e_points` more accurate then silently writing it into DraftScore δ changes the product. Allowed only through `promotion.evaluate()`. Until then, improving `e_points` improves a **display board**, not who gets picked. Central design fact of the repo.

---

## 2. Frozen surfaces

Unchanged through the latest board / refresh / definitive-board work:

- `model.py` — Spec A, `PE_FEATURES_A`
- `draft_score.py` — δ = `e_ppg_z` only
- `slot_policy.py` / `config/slot_policy_current.json`
- `live_status.py` / `output/overlay_gate.json` (`production: false`, `policy: off`)
- `pick_dispatch.py`
- Scoring hash tests — `dae0e05e986e5fe0`

`promotion.evaluate()` is the only fail-closed path onto those surfaces. All five bars required, in order:

1. `oos_mae` — candidate MAE < incumbent and year-pooled Δ CI hi < 0
2. `cohorts` — required cohorts present and passed
3. `year_block_ci` — year-block Δ CI hi < 0
4. `championship_title_ci` — title Δ vs production CI lo > 0
5. `disruption` — rewrite share disclosed; optional cap

Missing evidence fails. A research module importing `pick_dispatch` fails isolation tests. Volume simplex, hazard, v6a, OC profiles, linear-vs-tree, and the definitive board stay off that path on purpose.

This anti-overfitting machinery is working. It is also why live `e_ppg` is a worse isolated MAE than models in `reports/`. Isolated MAE is bar 1. The live picker is a title-rate product. Several candidates cleared bar 1 and died on bar 4.

Do not weaken bar 4 to “feel more accurate on the CSV.” That overfits PPG MAE at the expense of who to draft. If season-points accuracy is a product, add a **new** evaluated surface for season PPR — do not smuggle it in by swapping ridge because 2.776 < 3.263.

---

## 3. Accuracy ledger

All MAE is walk-forward, not in-sample. Scoring lock held.

### 3.1 Rate (PPG when active)

| Model | Population | MAE | Status |
|---|---|---:|---|
| Naive last-year PPG | veterans n=6,534 | **3.064** | Incumbent baseline. Beats production ridge. Not “the engine.” |
| Production ridge (`points.py`) | same / broader | **3.263** | **Live `e_ppg` on the board.** Deliberate. |
| PPG v4 shrunk component blend | veterans n=6,534 | **2.846** | Best linear in-repo. Research. Title CI includes 0. |
| LightGBM, identical inputs, depth 3 | ALL n=8,872 | **3.107** vs v4 **2.874** | Linear wins; CI excludes 0. Freeze trees. |
| v5 xFP/opportunity blend | vs v4 | **2.983** vs 2.846 | Worse. Charted-xFP-as-feature did not help. |
| v6a: v4 frozen-w + 3-year rolling prior | veterans | **2.776** | Best isolated hybrid. Championship Δ vs production CI includes 0. `promotable: false`. Board rewrite historically **92.5%**. |
| Traveling OC residual | ALL n=6,108 | **worse** (+0.037, CI excludes 0 the wrong way) | contingent_rb only tiny win. Not a candidate. |

Live board rate is the **third-best** isolated PPG model tested; the two that beat it have not proven they change championship titles.

Linear-vs-tree is the anti-overfitting exhibit: same columns, walk-forward, year-block bootstrap n=400, monotone constraints, early stopping on the last *training* year only. Trees lost on ALL, rookies, and contingent RBs. Where CIs include 0, they still do not win. MAE plateau is **signal-limited, not architecture-limited.** Further LightGBM/XGBoost on the current feature set is a wasted cycle and an overfitting temptation.

### 3.2 Availability (games)

| Model | Games MAE ALL | Notes |
|---|---:|---|
| Production bins × injury factor | **4.144** | Live `e_games`. Never-listed fill is on this path. |
| Discrete-time hazard logit (full) | **3.588** | Δ −0.56, CI excludes 0 on ALL/QB/RB/WR. WR season-PPR +2.01; TE games CI includes 0. |
| Hazard carve-out (QB/RB hazard, WR/TE bins) | **3.601** | Games Δ −0.54, CI [−0.593, −0.505]. Championship `e_games`-only: Δ **+0.0000**, CI **[0.000, 0.000]**. Pick disruption 0.0% (DraftScore does not consume `e_games`). **`promotable: false` (`championship_title_ci`). Bins remain.** |
| Overlay “official” week-1 close | 4.135 vs none 4.131 | Harmful fade 14.3%. Gate failed. Production=false. |

Hazard won games-MAE and still failed the same bar that killed v4 and v6a. Full-hazard WR season-PPR with PPG held fixed is **worse (+2.01)**; TE games CI includes 0. The per-position carve-out (hazard QB/RB, bins WR/TE — not a fitted blend) removes those regressions and still wins ALL games MAE (3.601, CI hi −0.505) and season-PPR vs bins on both ridge (44.99 vs 50.74) and prior-PPG (41.12 vs 45.46). Championship as an `e_games`-only swap: Δ **+0.0000**, CI **[0.000, 0.000]** — **not proven**. DraftScore δ is `e_ppg_z` only; MC uses historical `games`, not board `e_games`. Pick lists did not move. Bins remain. Full write-up: `reports/hazard_championship_gate_report.md`.

### 3.3 Season PPR (the destination number)

Veteran honest baseline: **prior PPG × current `e_games`**, n=6,534. Standing card: `output/season_ppr_metric_card.csv` (P2). Incumbent is this row, **not** production ridge.

| Model | Season PPR MAE | Spearman | R² |
|---|---:|---:|---:|
| prior_ppg × bins (**incumbent**, veterans n=6,534) | **45.05** | 0.70 | 0.50 |
| v4_blend × bins (veterans) | 45.04 | 0.69 | 0.49 |
| v6a_hybrid × bins (veterans) | 45.00 | 0.70 | 0.49 |
| ridge × bins (veterans) | 49.33 | 0.66 | 0.46 |
| ridge × bins (full n=8,872) | **49.71** | 0.57 | 0.42 |
| prior season points | 45.57 | 0.70 | 0.45 |
| ridge × hazard carve-out e_games (OOS n=8,517, P1) | **44.99** | — | — |
| prior_ppg × hazard carve-out e_games (OOS n=8,517, P1 sensitivity) | **41.12** | — | — |
| oracle-perfect games, veterans | 29.40 | — | — |
| oracle-perfect PPG, veterans | 27.55 | — | — |
| oracle-perfect PPG, full pop n=8,872 (published 26.34 was this, mislabeled n=6,534) | 26.34 | — | — |
| positional mean | 66.58 | 0.12 | 0.04 |

- ~45 season MAE on veterans is **not high accuracy**. In 8-team PPR, 45 points is a large fraction of WR2 vs flex.
- Production `e_ppg × e_games` is **worse** than last-year PPG × `e_games` (49.33 veterans / 49.71 full vs 45.05). The live season-total headline is not even the best reconstruction of itself. P2 confirmed **no arm** (v4, v6a, ridge) beats 45.05 with a year-block CI excluding zero.
- Isolated PPG wins (v4 2.846, v6a 2.776) do **not** become season-PPR wins after × bins. The rate edge lives on players who played 0–12 games; on 13–17 both hybrids lose season-PPR to prior × bins.
- P1 carve-out rows above are **n=8,517 all-skill OOS**, not the veteran n=6,534 card. They show that a better games model improves reconstructed season PPR vs bins on the same rows; they do **not** promote the hazard. Championship still failed. P2 did not reintroduce hazard.
- Error is **~50/50** rate vs games (veteran oracle-games 29.40, veteran oracle-PPG 27.55). “Just fix injuries” or “just fix PPG” ignores half the residual.
- **Ceiling with current features is not a 10-point MAE.** Perfect games *or* perfect rate still misses a full starter-week of PPR. Perfect both is a fantasy. Beating 45.05 would not be near-perfect accuracy.

By cohort (not uniform):

| Cohort | Season MAE | Comment |
|---|---:|---|
| te_hierarchy | 26.3 | Least bad. TE is a binary in 8-team; still not “precise.” |
| contingent_rb | 43.5 | Typical. |
| year2_3_wr | 43.6 | Typical. |
| veteran_role_change | 45.4 | Typical; this is the team-change cohort. |
| veteran_stable | **55.4** | Stable veterans are *not* easy. High PPG, fat tails. |
| veteran_injury_return | **60.0** | Wide residual band on the definitive board is earned. |
| rb_committee | **84.5** | n=78. Committees are close to unforecastable at season grain. |

If “high confidence expected points” is the goal, **rb_committee and unmatched rookies cannot be in the same product sentence as Gibbs.**

### 3.4 Draft / title (what production actually optimizes)

Slot 1 engine vs ADP (older championship audit, still the shipped seat): realized title ~**26.7%** vs ADP **20%**; MC Δ **+4.9pp**, **CI includes 0**. Pooled engine title **11.3%** vs ADP **12.5%**. Slot 1 is the only strong engine seat; several other slots are hybrid or ADP-follow by design.

v6a championship: production P(title) **0.1194**, v6a **0.1276**, Δ **+0.0082**, CI **[−0.029, +0.056]** — includes 0. v4 similarly includes 0. Hazard carve-out `e_games`-only: Δ **+0.0000**, CI **[0.000, 0.000]** — includes 0 (`championship_title_ci`). Isolated MAE wins have repeatedly failed to move titles enough to beat noise at **400 draws**. Hazard's zero is structural: DraftScore and MC do not consume `e_games`. That is still **not proven**, not a special pass.

That is why ridge is still live, and why “swap the better MAE onto `e_points` and call it more accurate” is a product lie unless you re-define the product.

---

## 4. Confidence, as implemented, is the wrong word

### 4.1 Information confidence is a join audit

Produced in `apply_2026._attach_visible_flags` via `pick_dispatch.info_confidence`. High = identity and core fields present. Medium = unmatched history or short sample. Low = missing critical identity — almost all unmatched 2026 draftees.

Current board: **156 high / 38 medium / 28 low**.

Useful fragility flag for `ppr-engine pick` (hybrid seats already refuse `ENGINE_OVERRIDE` on low-info). It is **not** a credible interval, not a statement that `e_points` is well estimated, and not a reason to treat 229.9 as more “true” than 47.1 beyond “we found this player in nflverse.”

Same board: Allen (high, veteran_stable, width ~185), A.J. Brown (high, width ~185), McLaurin (medium, veteran_injury_return, width ~196), Love (low, placeholder 47.1, P10=0). Only Love is a “we don’t know who this is” problem. The other three are “football is noisy.” The label does not distinguish them.

### 4.2 P10–P90 is honest and not calibrated

No quantile regression in production. Definitive board intervals come from walk-forward residuals (`actual season PPR − pred_prod_points`) in `output/ppr_prediction_audit_oos.csv`, by residual cohort (min n=80), else position, else ALL.

Gets right: does not round confidence up; does not multiply P10 PPG × P10 games (double-counts the low tail); P50 is the engine point estimate, not the residual median (disclosed); unmatched rookies share a positional fallback (~**47.1** skill, ~**67** unmatched QBs, **27.3** for Kenyon Sadiq) with P10=0; veteran-stable width ~185 and injury-return width ~196 are evidence that a complete row is not a tight forecast.

Does not get right relative to “high confidence”: these are **not** 10%/90% coverage statements until coverage is measured on held-out walk-forward; every player in a cohort inherits the same residual width (Allen and a replacement-level veteran_stable QB get the same ± band — opposite of per-player uncertainty); `information_confidence=high` plus a 185-point band is easy to misread as “we’re sure, and also here’s a range.” The range is the forecast. The point is a midpoint of a wide historical error distribution.

A real uncertainty layer (quantile regression, conformal prediction, or hierarchical Bayesian games×rate) is P4. Not a weekend patch. Only way “high confidence” becomes statistically meaningful.

### 4.3 Flags that currently lie or mislead

1. **`team_change` was hardcoded `False` through 2026-08-26; now computed (P0).** Thirty-four players actually changed teams (aliases collapsed). Draft-prep also has `chg_n1_board` from N-1 vs 2026 ADP team. Do not remap `e_ppg` from this flag.
2. **`rookie_limited_history` used to fire on Rice, McLaurin, Evans, Godwin, Purdy** — veterans/short-sample, not rookies. P0 splits `limited_history` (short sample or unmatched) from `rookie_limited_history` (that, and actually a rookie / unmatched).
3. **Gibbs labeled `contingent_rb` / `role_availability` at ADP 1.5** because `assign_cohort` uses `prev_backfield_touch_share < 0.35`. Cohort definition, not a claim Gibbs is a committee back. Easy to misread on a “confidence” board.
4. **Nabers PUP is overlay-only.** `e_games=6.46` comes from the injury-bin path (short sample, 4 prior games). Overlay `avail=0.35` is visible and **does not further cut** the 74.7. P0 adds `overlay_applied_to_e_games=false` and `overlay_e_games_note` so a reader of “PUP” can see the total is not PUP-adjusted.
5. **`refresh_status` used to mean file mtime after fetch.** P0 splits `data_current_through`. Depth charts max season 2024 → `stale_payload`. `injuries_2026` 0 rows → `fetched_empty`.

Accuracy and trust are not the same. The project has been better at not overfitting than at not mislabeling.

---

## 5. Live news and daily freshness — largest product gap

### 5.1 What “live” meant on 2026-08-26

Ingest manifest `fetched_at`: **2026-08-26T08:32:04Z**. Freshness is **not uniform**.

| Source | Timestamp | Reality |
|---|---|---|
| FFC 8-team PPR ADP | 2026-08-26 04:46Z | Actually current. 270 current-season rows. The one live feed that behaves like a live feed. |
| Rosters | 2026-08-26 04:45Z | Includes 2026 (2,930 rows). Week-1 only for 2026. Team identity, not in-season role. |
| Historical injuries | 2026-08-26 04:46Z | Seasons 2010–2025. `date_modified` max **2025-02-07**. Last year’s archive, not today’s report. |
| `injuries_2026` | same clock | **0 rows.** nflverse has no 2026 weekly injury feed yet. |
| Depth charts | same clock | Cache **max season 2024**. Unused in `e_ppg`. A 2026 depth-chart change cannot enter the model through this table. |
| Coordinators | 2026-08-26 08:32Z | Wikipedia 429s. 2026: 26 rows, **16 missing OC**. Spec A does not consume OC. |
| Ridge / bins / Spec A | same clock | **Static by design.** Not ad-hoc retrained. Correct. |
| Curated overlay | as_of **2026-08-21** | Five rows: Olave, Nabers, CMC, Jacobs, Rice. Display only. |

No daily news pipeline. A manual CSV of five August stories, a failed overlay gate, and an empty 2026 injury file.

### 5.2 Why you cannot just “add news”

Overlay backtest already tried dated injury discounts. Official week-1-close overlay (2018–2025):

- Games MAE **4.135** vs no-overlay **4.131** (slightly **worse**)
- Harmful fade rate **14.3%** (discounted players who still played ≥12 games and finished elite)
- Useful fade rate **4.8%**
- Engine title rate **unchanged** at **0.286**

nflverse weekly reports have **no August dates**. Snapshots dated 08-15 / 08-25 / 09-01 are usually empty. The informative time-valid test is week-1 close, and even that failed the gate.

“Ingest Twitter/ESPN every morning and haircut `e_games`” is the policy that already lost, plus a dirtier as-of problem. Camp tightness (CMC) is already tagged `needs_review` with **no automatic haircut** — that class of fade is how you sell a guy who then plays 17 games.

Daily news without `published_at`, as-of cutoff, source tier, expiry, harmful-fade metric, and a promotion gate overfits this August. The five-row override file is already the maximum-news object evidence currently permits, and it is **not allowed to write scores**.

### 5.3 Transactions and role (also news)

News is not only injuries: trades, cuts, signings, depth-chart changes, “this rookie is actually the starter.”

Engine role features are **N-1 PBP shares**. No 2026 in-season role model. Mid-offseason team changes do not remap target share or touch share.

Recomputed off the refreshed board (LA/LAR and ARI/AZ collapsed):

- **34 of 194** boarded players with N-1 history changed teams (pre-P0 alias-collapsed count). Live `team_change` now flags **36** rows: those movers plus Boutte/Lane whose ADP team disagrees with both N-1 and the 2026 roster.
- **9** of those sit at ADP ≤ 80
- **5 of 15 slot-1 queue names** are movers: Dowdle, Wan'Dale, Gainwell, Deebo, Doubs
- Production `team_change` is now computed (P0). Confirm the count against `output/offseason_team_changes.csv`.

Named early movers whose `e_ppg` is last year’s team:

| ADP | Player | Move | What the number actually is |
|---:|---|---|---|
| 18.2 | A.J. Brown | PHI → NE | Eagles 26% targets applied to Patriots WR1. Range 104–289. |
| 21.8 | Kenneth Walker | SEA → KC | Seahawks 28% touch share applied to a Chiefs committee. |
| 39.1 | Travis Etienne | JAX → NO | Jaguars 32% touches on the Saints. |
| 46.0 | Jaylen Waddle | MIA → DEN | Dolphins 22% targets. Width ~185. |
| 48.5 | DJ Moore | CHI → BUF | DraftScore already cooler (rank 74 vs ADP 49). |
| 54.3 | Mike Evans | TB → SF | Injury-return + new team. Width 196. |
| 58.4 | David Montgomery | DET → HOU | Lions committee leftover. |
| 74.5 | Rico Dowdle | CAR → PIT | Queue pick 9. 32% Panthers touches now Steelers. |
| 85.9 | Wan'Dale Robinson | NYG → TEN | Queue pick 10. 28% Giant targets; largest mispricing on the board. |

**Boutte is worse than a simple team change.** ADP **166.5** says HOU. nflverse 2026 week-1 roster still says **NE / ACT**. N-1 usage is Patriots **9.5%** targets. Ja'Kobi Lane (ADP **157**, BAL vs WAS) is the only other ADP-vs-roster conflict. ADP, roster, and N-1 role can all disagree, and the engine still prints a high-info `e_points` of **109**.

Vacated volume on the 2026 board is not reconciled. Lagged target-share sum across 32 teams has historically leaked **~33%** (departed players + rookies, not renormalized); 2026 board lagged TS mean Σ measured near **0.67**. Volume simplex can diagnose this and must not be a live multiplier until it clears promotion. Wiring simplex into apply because the audit looked ugly would be a silent production change.

### 5.4 What a real daily path must look like

Not a scraping loop. A **dated overlay bus**:

1. Ingest only sources with `published_at`, `as_of`, `expires_at`, `source_type`.
2. Classify: official injury report / transaction / depth chart / rumor.
3. Map to a structured effect: `e_games` multiplier, role remap, or label-only.
4. Run overlay backtest protocol (harmful fade, useful fade, games MAE, title rate) on a rolling as-of, not “whatever we believe this morning.”
5. Fail closed. Default is no write to scores.
6. Display the label even when the gate is off — already exists; correct UX for CMC/Jacobs.

Until week-1 nflverse injuries exist, the honest daily object is **ADP + a short curated override file + human review**, not a news model.

Claiming “the board is current as of this morning” because ingest mtime is today is false. ADP is current. Role is 2025. Injuries are 2025. Overlay stories are five days stale relative to 2026-08-26 and do not write numbers anyway.

---

## 6. Signal limits — more model will not save a bad label

Quantitative repository audit still holds: **signal- and constraint-limited, not architecture-limited.**

**Routes are not routes.** `route_participation` is offense snap %. `tprr` / `yprr` divide targets or yards by snap% × team dropbacks. TE pass-block snaps are not excluded. True charted routes, alignment, route tree, and first-read rate are absent (PFF paid, PIT-gated). v5 already tried ffopportunity xFP as a feature and **lost** to v4. Receptions and yards dominate WR/TE PPR error and rest on this proxy. You cannot quantile-regress to calibrated WR season points while the volume denominator is snap %.

**Volume is not a simplex on the live path.** Realized target share sums to ~1 by definition. **Lagged** target share on next year’s roster does not. 2026 lagged TS mean Σ ~0.67 (leak ~33%). RB carry reconciliation was a real bug (column dropped / zero-filled); the RB-share fix is on the feature path and was re-checked post-refresh (**69** boarded RBs, **86.96%** `prev_backfield_touch_share` non-null, not all-zero). Simplex itself remains CLI-only until promotion. Seeing the leak ≠ multiply live `e_ppg` by a reconciled share tonight.

**Scheme flags already failed.** Binary `new_hc` / `new_oc` / `new_qb` are on the matrix. V2/V3 residual models failed them. Traveling OC profiles: pooled ALL **worse** (+0.037, CI excludes 0 the wrong way); year2_3_wr, veteran_stable, te_hierarchy all worse with CIs excluding zero the wrong way; contingent_rb a **−0.031** MAE toy win. Wikipedia OC ingest currently broken (**16/26** 2026 missing); Spec A does not consume OC. Fixing the 429s is housekeeping for a research thread that already lost, not an accuracy lever.

**Tracking cached and unused.** NGS separation / YACOE / RYOE / time-to-throw in cache, coverage thin (**~12%** sep, **~4%** RYOE), **not in `e_ppg`**. Depth charts ingested, unused, and stale. `pfr_advstats` empty in prior audits. Stuffing sparse NGS into ridge overfits players who happen to have chips.

**Components vs opaque PPG.** Engine fits `E[PPG|eligible]` directly; does not forecast rec / yards / TD / TO and score them. Component persistence × `e_games` is **tied** with prior PPG on veterans (~**44.97** vs **45.05**). The mix is already inside last year’s PPG. A component model is still the right next *architecture* for interpretability and for attaching news to *volume* rather than a blob — but it has to beat prior PPG × `e_games` on season MAE, by cohort, with CIs, then titles. v4 is the closest attempt and still failed the championship bar.

---

## 7. Overfitting protections that must not be dismantled

If the destination includes “without overfitting,” these are load-bearing:

1. **Walk-forward `season < year`.** No randomized K-fold in `src/`. Do not add one for a prettier notebook.
2. **Year-block bootstrap CIs.** A point MAE win with a CI that includes 0 is a tie. Report it as a tie.
3. **Championship title CI vs production, lo > 0.** Killed v4 and v6a. Keeps ridge live. If season-points becomes a product, it still needs a decision-relevant gate, not just a smaller CSV error.
4. **Cohort splits.** Pooled wins that reverse on WR, TE, rookies, or injury-return are not promotions. Hazard’s WR season-PPR regression is the exhibit.
5. **Research isolation.** Hazard, simplex, OC, trees, v6a must not import `pick_dispatch`. AST tests exist. Keep them.
6. **Overlay fail-closed.** Harmful fades are first-class. “This guy is hurt in August” is not evidence he should have `e_games` cut.
7. **No silent fills.** Never-listed injury = 0 Out weeks on a covered season, not NaN-as-unk. Jefferson was the proof (**143.4 → 176.4**). Join-match evals 1.1–1.4 exist. Do not invent 2026 injury weeks from an empty file.
8. **Scoring lock.** Hash `dae0e05e986e5fe0`. Half-PPR media lists are a different sport. Do not tune toward FantasyPros rankings.
9. **Do not retrain on 2026 ADP.** Ridge coefficients are static-by-design relative to this season’s crowd. Refitting ridge to this year’s ADP is circular and overfits the market.

Failure mode to fear is not “too conservative, left MAE on the table.” It is “swapped v6a because 2.776 looks better, rewrote the queue, missed the title CI, then layered August rumors on top” — a more accurate-looking board and a worse engine.

---

## 8. What is usable today (draft night, not the destination)

- Draft off **ADP order** and the **slot-1 DraftScore queue**, not `e_points` sort.
- Read **P10–P90** before treating a point as a promise. Allen, A.J. Brown, McLaurin/Godwin/Evans/Purdy/Njoku, unmatched rookies.
- Treat **47-point unmatched-rookie cells as placeholders**.
- Treat **team-change players** as “last year’s role on a new team.” Sanity-check A.J. Brown, Walker, Etienne, Waddle, Moore, Evans, Montgomery, Dowdle, Wan'Dale before taking them off this board.
- Overlay names (CMC haircut, Jacobs legal, Rice Q, Olave Q, Nabers PUP) are **warnings**, not `e_games` writes.
- Slot 1 is the engine seat. Other slots are weaker; several should follow ADP/hybrid.

| File | Use |
|---|---|
| `output/draft_prep_board.csv` | Full 222, ADP + DS ranks + ranges + real team-change flags |
| `output/definitive_player_board.csv` | Same scores, rounded, with residual metadata |
| `output/board_2026_8.csv` | Production dump (100+ columns). `team_change` is computed (P0); still does not remap `e_ppg`. |
| `output/queue_2026_8.csv` | 15-name slot-1 replay, not a locked board. Live path is `ppr-engine pick --slot 1`. |
| `output/offseason_team_changes.csv` | The 34 real movers |

Canvases: `draft-prep-board.canvas.tsx` (pick view), `definitive-player-board.canvas.tsx` (range view).

Last green suite: **119 passed**. Do not report on a red suite.

Good 8-team draft kit for a human who will still think about Brown-to-NE and Nabers-PUP. **Not** a daily expected-points product.

---

## 9. Ranked improvements

Order is leverage against **season-points accuracy + honest confidence + current information**, subject to **no overfitting**. Items that only make the CSV look decisive are anti-goals.

### P0 — Trust bugs on the current board — **done 2026-08-26 (display-only)**

Did not raise MAE. Did not remap `e_ppg`. `ppr-engine pick` path unchanged.

1. **`team_change` is computed**, not hardcoded False. N-1 roster/FM team vs board ADP team, alias map (LA/LAR, ARI/AZ, plus JAC/JAX, WSH/WAS, …). Display-only.
2. **`limited_history` vs `rookie_limited_history`.** Short sample ≠ rookie. Veterans like McLaurin/Godwin/Evans/Purdy keep `limited_history` and lose the fake rookie bit.
3. **Overlay vs `e_games` disclosed.** `overlay_applied_to_e_games` (false while production=false), `overlay_stated_e_games`, `overlay_e_games_note`. Nabers PUP is a label; bins still own `e_games`.
4. **`refresh_status` vs `data_current_through`.** Empty `injuries_2026` is `fetched_empty`; 2024 depth charts and 2025 injury archives are `stale_payload`. Fetch mtime is no longer “this feed is current.”
5. **ADP vs roster conflicts** (`adp_vs_roster_conflict`) are first-class (Boutte, Lane).

Code: `src/ppr_engine/trust_flags.py`. Surfaces: board CSVs, `definitive_player_board.csv`, `draft_prep_board.csv`, `offseason_team_changes.csv`, `live_data_refresh_report.csv`.

### P1 — Closed: hazard `e_games` championship candidate, tested-and-rejected

**Injury hazard as an `e_games`-only championship candidate.** Ran through `promotion.evaluate()` on 2026-08-27. Games-MAE reconfirmed. WR +2.01 diagnosed (optimistic left-tail) and carved out (QB/RB hazard, WR/TE bins — per-position selection, not a fitted blend). Bars 1–3 passed. Bar 4 **failed**: title Δ +0.0000, CI [0.000, 0.000]. Pick disruption 0.0% because DraftScore does not consume `e_games`. **Bins remain.** Report: `reports/hazard_championship_gate_report.md`.

This line is closed. Do not blend hazard and bins into a new fitted parameter. Changing picks would be a **separate** DraftScore availability-weighting candidate (`reports/draftscore_availability_weighting_scoping.md`), with its own five bars. That is not a silent follow-on to this fail.

### P2 — Closed: season-PPR metric card vs the correct incumbent

Standing yardstick: `uv run ppr-engine season-ppr-card --league 8` → `output/season_ppr_metric_card.csv`. Report: `reports/season_ppr_metric_card_report.md`. Incumbent is **prior_ppg × bins (45.05 veterans)**, not production ridge × bins (49.71 full / 49.33 veterans). Four arms only, all × production bins. No arm beat the incumbent with a CI excluding zero. Isolated PPG wins (v4 2.846, v6a 2.776) **do not survive** × bins: rate edge is on 0–12 games; both hybrids **lose** season-PPR on 13–17. Production has never cleared this bar. **No promotion task opened.** Display-only vs pick-priority promotion are different gates; championship is not skipped on a technicality. P3–P6 and DraftScore availability-weighting were not started.

### P3 — Closed: team-change remap tested, honest-minimum shipped

Vacated-volume shrink **loses** to keep-N-1 on the team-changed `veteran_role_change` slice (MAE 49.56 vs 46.39, Δ +3.17, CI [+2.07, +4.11]). 2026 depth charts **do not exist** (cache max season 2024); not simulated from 2024. No remap promotion candidate. Shipped: one-level completeness downgrade + stated reason on `team_change` rows (display only). Report: `reports/p3_p4_p5_report.md`.

### P4 — Closed: conformal intervals measured; coverage failed; rename shipped

Walk-forward split conformal around the **displayed** ridge × bins point (P2 incumbent swap not implemented). ALL/ALL tails in 7–13%; QB, TE, and every completeness tier fail. Anti-gaming fail (high-info P90 0.139 vs low-info too wide). **No `interval_confidence` field.** Display column renamed `information_confidence` → `data_completeness`. Pick-compat alias retained on production board CSVs because `pick_dispatch` is frozen. Team-change bands are wider than stayers (`movers_wider=True`).

### P5 — Closed: fail-closed as-of bus + transaction snapshot; 2026 injuries dormant

Items without `published_at` never enter the bus. `label_only` cannot write score columns (tested). Official injuries classify as `e_games_multiplier_candidate` and stay gated (`overlay_gate.passed=false`). Transaction as-of is label-only (roster snapshot). Historical 2018–2025 week-1-close used for the injury path; 2026 was not simulated. Camp overrides remain label_only.

### P6 — Feature acquisition that could move PPG, if PIT-gated

Priority order, only with as-of history:

1. True charted routes / TE pass-block exclusion (paid).
2. Red-zone / inside-5 **target** share as a candidate (`role_rz_gap` remains a candidate, not a feature).
3. Volume simplex as a **constraint** on lagged shares for *research* season-PPR, then promotion — not a live multiplier in the first PR.
4. Sparse NGS: do not dump into ridge. Maybe a missingness-aware residual on the subset that has chips, evaluated on that subset only.

v5 and OC profiles are the warning labels on this class: new features have already lost.

### Explicitly deprioritized

- More tree models on current features.
- Traveling OC as a Spec A input (already lost; Wikipedia 429s are irrelevant to production).
- Equal-weight 3-year PPG on veteran_stable TEs (proven worse than 1-year).
- Dynamic VORP (`USE_DYNAMIC_VORP=False` after ablation).
- 10,000-draft Monte Carlo as a substitute for a better games/rate split (400 draws is a precision limit on title CI, not the reason MAE is 45).
- Any “ensemble of public point projections” until that data exists with as-of stamps (`ppg_v6_ensemble_data_gap.md` already blocked this). Substituting ADP/ECR for missing projections is forbidden.

---

## 10. What “done” looks like

**Accuracy**

- [ ] Season PPR MAE on veterans beats **45.05** (prior PPG × e_games) with year-block CI hi < 0. **P2 measured: none of v4 / v6a / ridge do.**
- [ ] Same win holds on WR and RB separately, not only ALL.
- [x] PPG-term vs games-term split is reported; neither arm hides inside a blended MAE. Standing tool: `ppr-engine season-ppr-card`.
- [ ] Production `e_ppg × e_games` is no longer worse than the naive reconstruction. Bug in the *display product* even if DraftScore should stay rate-only. P2 reconfirmed: ridge veterans 49.33 vs incumbent 45.05, Δ CI excludes 0 against production.

**Confidence without overfitting**

- [ ] Intervals have measured walk-forward coverage within a pre-registered tolerance (e.g. 10% / 90% hit rates by pos). **P4 measured: ALL/ALL in band; QB/TE and completeness tiers fail. `interval_confidence` not shipped.**
- [x] Completeness labels are not named “confidence” on the display board (`data_completeness`). Pick-compat alias remains on production CSVs.
- [ ] No candidate writes pick_dispatch without all five promotion bars.
- [ ] Trees, news text, and 2026-only features stay off the live path unless they win the same bars.

**Daily current information**

- [ ] Every live source has `as_of` / `published_at` / `current_through`, not just fetch mtime.
- [ ] 2026 injuries, when they exist, go through overlay-backtest before writing `e_games`.
- [ ] Team changes are detected, aliased, and either remapped under evaluation or explicitly widen/downgrade.
- [ ] ADP vs roster conflicts are anomalies on the board.
- [ ] Overlay production remains false until harmful fade is not the cost of being “up to date.”

**Product honesty**

- [ ] Pick engine and season-points board are labeled as two surfaces. If they ever share a number, that sharing is a promoted candidate, not a convenience.
- [ ] Slot-1 queue still exists for drafting. Season-points board exists for forecasting. Mixing them without a gate is how Allen jumps **47 ranks**.

Nothing on that list is true today except parts of the anti-overfitting machinery and the existence of a display interval.

---

## 11. Critical summary

The project will not promote a prettier MAE; will not let August rumors write `e_games`; will not pretend trees beat a shrunk linear on the same columns; closed a silent injury fill that was stealing ~33 points from Jefferson; kept volume simplex off apply; published P10–P90 that are wide on purpose.

That is why the board is **trustworthy as a draft kit** and **not trustworthy as a season-points + daily-news product**.

Live rate is worse than last year. Live season total is worse than last year × bins. Live picker ignores the season total. Live injury file is empty. Live depth chart is 2024. Team changes are flagged on the board as of P0; they still do not remap N-1 role. “High confidence” means “we found the row.” Hazard, the only availability model that actually wins games-MAE, was championship-tested as an `e_games`-only swap and **rejected** (`championship_title_ci`, structural zero). v6a, the only rate model that clearly wins isolated MAE, failed titles, would rewrite the pick queue, and **does not beat 45.05 on season-PPR** after × bins (P2).

The destination — high-confidence, non-overfit, daily-current, high-accuracy expected points per season — is a **different system** on top of this one. Do not squeeze the CSV until ranges look smaller. Path:

1. Stop lying with flags (P0).
2. Hazard championship-gated as an `e_games`-only swap, with WR/TE in the open — **done, rejected** (`championship_title_ci`). Bins remain (P1).
3. Evaluate season PPR against the naive 45-point baseline, not against ridge — **done (P2)**. No arm beat 45.05 with CI excluding zero. Card is now the standing yardstick.
4. Treat team changes as a role problem or an uncertainty problem, not a silent N-1 copy — **done (P3)**. Remap lost; honest-minimum shipped.
5. Measure interval coverage before saying “confidence” — **done (P4)**. Coverage failed by position/tier; rename shipped; no calibrated field.
6. Build an as-of bus for injuries and transactions that is not allowed to write scores until it beats no-overlay on harmful fades — **done (P5)**. Transaction live (label-only); injuries gated and dormant for 2026.

Until then: **Use the board to draft. Do not use it as a belief about how many points someone will score. Do not wait for a daily news model that the overlay gate has already told you not to trust.**

---

## 12. Evidence pointers

| Document / artifact | Why it exists |
|---|---|
| `reports/definitive_board_and_optimization_report.md` | Last board/refresh/config audit; ridge live; 119 tests |
| `reports/draftscore_availability_weighting_scoping.md` | What happens if δ consumes e_games/e_points (43/73) |
| `reports/quantitative_repository_audit.md` | Signal-limited diagnosis; volume leak; no Bayes/quantiles in prod |
| `reports/ppr_points_prediction_data_audit.md` | Season MAE 45; 50/50 PPG vs games; route proxy |
| `reports/ppg_v6_rolling_anchor.md` | v6a MAE 2.776, title CI includes 0, 92.5% rewrite |
| `reports/linear_vs_tree.md` | Trees lose; freeze architecture |
| `reports/availability_hazard.md` | Games win; WR season-PPR regression |
| `reports/hazard_championship_gate_report.md` | P1: carve-out passed MAE/cohorts/CI; failed `championship_title_ci`; bins remain |
| `reports/season_ppr_metric_card_report.md` | P2: standing season-PPR card; incumbent 45.05; no arm beats it; production 49.71 never has |
| `reports/p3_p4_p5_report.md` | P3 remap lost; P4 conformal coverage failed; P5 as-of bus fail-closed |
| `reports/overlay_backtest.md` | Why overlay is off |
| `reports/oc_profiles.md` | Why OC is not a candidate |
| `reports/next_three_items_report.md` | Queued research outcomes as of 2026-08-25 |
| `output/engine_configuration_audit.csv` | What is live vs best-validated |
| `output/live_data_refresh_report.csv` | Per-source timestamps; empty 2026 injuries |
| `output/overlay_gate.json` | production=false |
| `output/offseason_team_changes.csv` | 34 real movers |
| `src/ppr_engine/promotion.py` | The five bars |

Scoring lock `ppr_8team_v1` / `dae0e05e986e5fe0` is the constant. If a future task changes scoring, nothing in this document still applies.
