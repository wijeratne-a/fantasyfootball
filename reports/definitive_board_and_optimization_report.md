# Best current estimates: engine audit, live refresh, and per-player board

**As of:** 2026-08-26  
**Scoring lock:** `ppr_8team_v1` / `dae0e05e986e5fe0`  
**Board:** `output/board_2026_8.csv` (222 players) after `ingest --refresh` → `analyze` → `apply-2026`  
**Display artifact:** `output/definitive_player_board.csv`  
**This is not a pick change.** Spec A, DraftScore, slot policy, the overlay gate, and `ppr-engine pick` were not modified. `promotion.evaluate()` remains the only path onto those surfaces.

“Definitive” here means **the engine’s best current, evidence-backed estimate, with an honestly quantified range**. It does not mean guaranteed, and it does not mean every player is equally knowable.

---

## Part 1 — Engine configuration audit

Live `e_ppg` on the board is **`points.py` ridge** (`fit_e_ppg` / `predict_e_ppg` in `apply_2026.py`). That is deliberate, not a documentation/code mismatch.

| Result | MAE | Championship gate |
|---|---|---|
| Naive prior-year PPG | 3.064 | incumbent baseline |
| Production ridge | 3.263 | **what the live board uses** |
| 3-year games-weighted hybrid (v6a) | 2.776 | **`promotable: false`** (`championship_title_ci` failed) |

Ridge loses isolated MAE to last-year PPG. v6a wins isolated MAE vs v4 and still fails the one test this project treats as decisive (does it change what you should draft / championship titles). Nothing that beats ridge has cleared `promotion.evaluate()`. The board was **not** swapped to v6a.

`exp_ppg` / VORP still uses last-year PPG × historical `health_factor`. Overlay `production=false`; live status rows (CMC, Jacobs, Rice, Olave, Nabers) are labeled on the board and **do not write** `e_games` or DraftScore.

Closed research, re-checked on the **refreshed** board:

- **Injury never-listed fill:** Jefferson `prev_injury_out_weeks=0`, `e_games=14.233`, `e_points=176.4`. Matched-history injury match rate **1.00**. No matched player is NaN-as-unk.
- **RB touch share:** 69 boarded RBs; `prev_backfield_touch_share` 86.96% non-null, not all-zero (mean of matched 0.215). There is still no `prev_rb_carry_share` column on the board — only `prev_inside5_carry_share` among carry-like fields.
- **Volume simplex:** still research CLI only. Audit after refresh: listed target mass mean Σ=0.673 (leak 32.7%); RB carry listed mean Σ=0.808; reconciled |Σ−1| mean=0; RB-zero teams=0. **Not wired into apply.**
- **Silent-fill evals:** join-match deltas vs baseline all &lt; 5pp (player_id −0.23pp, RB share +0.39pp). Eval 1.3 still explained=yes. No baseline rewrite required.

Queued research — restated, not re-run:

- **Linear vs tree:** linear wins; freeze. No follow-up.
- **Injury hazard (P1, closed):** games-MAE win reconfirmed (ALL 3.588 vs 4.144, Δ −0.56, CI excludes 0 on ALL/QB/RB/WR). WR season-PPR with PPG fixed still **worse** (+2.01); TE games CI includes 0. Position carve-out (hazard QB/RB, bins WR/TE) keeps the games win (3.601, CI hi −0.505) and removes the WR regression. Championship as an `e_games`-only swap: Δ = **+0.0000**, CI **[0.000, 0.000]**, pick-list disruption **0.0%** (DraftScore does not consume `e_games`). `promotion.evaluate()`: **promotable=false**, failing bar **`championship_title_ci`**. Bins remain. See `reports/hazard_championship_gate_report.md`.
- **Season-PPR metric card (P2, closed):** incumbent is **prior_ppg × bins (45.05 veterans)**, not production ridge (49.33 veterans / 49.71 full). Arms: prior / v4 / v6a / ridge, all × production bins. Isolated PPG reconfirmed (prior 3.064, ridge 3.263, v4 2.846, v6a 2.776). No arm beats 45.05 with CI excluding zero (v4 Δ −0.016 [−0.303, +0.289]; v6a Δ −0.063 [−0.446, +0.362]). Isolated PPG wins do not survive × bins (hybrids lose season-PPR on 13–17 games). Jefferson ridge × bins **176.4**. **No promotion task.** See `reports/season_ppr_metric_card_report.md`. Re-run: `uv run ppr-engine season-ppr-card --league 8`.
- **P3–P5 (closed):** vacated shrink loses to keep-N-1; 2026 depth chart missing; honest-minimum downgrade shipped. Conformal coverage measured and **failed** by position/tier; `data_completeness` rename on display boards; no `interval_confidence` field. As-of bus fail-closed; transaction snapshot label-only; 2026 injuries dormant. See `reports/p3_p4_p5_report.md`.
- **Traveling OC:** `contingent_rb` only (Δ −0.031); pooled ALL worse. Not a promotion candidate. Wikipedia 429s this refresh left 16/26 of 2026 OC fields empty — Spec A does not consume them anyway.

Full table: `output/engine_configuration_audit.csv`.

---

## Part 2 — Live data refresh

Ingest manifest `fetched_at`: **2026-08-26T08:32:04Z**. Freshness is **not uniform**.

### Live (refreshed this run)

| Source | Timestamp | How current |
|---|---|---|
| FFC 8-team PPR ADP | 2026-08-26 04:46 UTC | 270 current-season rows. Gibbs 1.5 (was 1.7). |
| Rosters | 2026-08-26 04:45 UTC | Includes 2026 (2,930 rows). |
| Historical injuries | 2026-08-26 04:46 UTC | Seasons 2010–2025. `date_modified` max **2025-02-07**. |
| Trades / players / PBP / snaps / NGS | same ingest | Historical through 2025. |
| Coaches | from schedules | Apply-season included. |
| Coordinators (Wikipedia) | 2026-08-26 08:32 UTC | **Incomplete:** many 429s. 2026: 26 rows, **16 missing OC**. |

### Live in name only, actually empty or stale

| Source | Reality |
|---|---|
| `injuries_2026` | **0 rows.** nflverse has no 2026 weekly injury feed yet. Current-season flags come from curated `data/injury_overrides.csv` (as_of 2026-08-21) and do not change `e_games` while overlay production=false. |
| Depth charts | Cache **max season 2024**. Unused in e_ppg (role is N-1 PBP shares). A 2026 depth-chart change cannot enter the model through this table. |

### Static by design (not retrained)

Ridge coefficients, injury-bin / shrinkage constants, Spec A linear logit, hazard fits, v6a weights. `apply_2026` still runs the established pooled historical fit of ridge on eligible seasons. That is the walk-forward protocol already in production, not an ad-hoc 2026 refit. No new model parameter was trained outside that protocol.

Full table: `output/live_data_refresh_report.csv`.

### What actually moved vs `board_2026_8_pre_live_refresh.csv`

Board size 218 → **222**.

**ADP band (DraftScore r1_3 / r4_6 / r7_plus) changes — 2 players:**

| Player | ADP before → after | Band |
|---|---|---|
| Zay Flowers | 24.9 → 26.1 | r1_3 → r4_6 (round 3 → 4) |
| DJ Moore | 49.4 → 48.5 | r7_plus → r4_6 (round 7 → 6) |

53 other players moved a snake round inside the same band (ADP noise, not a DraftScore-band change).

**N-1 injury weeks:** no player changed `prev_injury_out_weeks`. The never-listed fill still holds (matched NaN count = 0). No *new* 2026 nflverse injury listing exists to flow through that path.

**Curated live_status (CMC haircut, Jacobs legal, Rice Q, Olave Q, Nabers PUP):** unchanged vs the pre-refresh snapshot. These are overlay labels, not `e_games` inputs.

**Roster / ADP composition:**

- Dropped: Brandon Aiyuk, Chimere Dike, Christian Kirk, Samaje Perine, Theo Wease Jr.
- Added: Bub Means, David Njoku, Geno Smith, Jaylin Noel, Kimani Vidal, Malik Davis, Najee Harris, Will Levis, Xavier Hutchinson.
- Team change on the ADP board: **Kayshon Boutte NE → HOU**. N-1 target share is still last year’s Patriots usage. The engine has no 2026 in-season role model, so this is a **known gap**, not a silent update.

---

## Part 3 — Score and confidence

### How the number is built

For every boarded player:

1. **e_ppg** — production ridge, when active.
2. **e_games** — injury-bin availability (post never-listed fill). Overlay multipliers are **not** applied.
3. **e_points = e_ppg × e_games** — the season-total headline. Both factors stay visible so a total can be read as rate, durability, or both (Jefferson: 12.391 × 14.233 = 176.4; the old 143.4 was the NaN-as-unk games cell).

There is no implemented quantile-regression layer. The interval is a **walk-forward empirical residual**: `actual season PPR − pred_prod_points` from `output/ppr_prediction_audit_oos.csv`, P10/P90 by residual cohort (min n=80), else position, else ALL. P50 is the **engine point estimate**, not the historical residual median. Combining P10 e_ppg × P10 e_games is not used (that double-counts a low-low tail). Games clips stay 2–17; points floor at 0.

This interval is **not** a calibrated Bayesian credible set. It is the historical spread of the same production identity this board still uses. Veteran-stable P10–P90 width is about **185 season PPR**. That is the project’s own evidence that a confident-looking point estimate is not a tight forecast.

### Information confidence

Unchanged `information_confidence` from board generation: **156 high / 38 medium / 28 low**.

- High: GSIS id, team, ADP, role/health fields present.
- Medium: unmatched history or short sample.
- Low: missing critical identity (almost all unmatched 2026 draftees).

Dominant uncertainty driver is last-year explainability (`volume` / `role_availability` / `efficiency_vs_expected`) when a 2025 row exists; unmatched and low-info players are labeled **role_availability** because there is no prior role to be confident in.

### Draft-prep ranking

The interactive board defaults to **ADP order** (what is on the clock). Sorting by e_points is available and is dominated by QBs (Allen 283, Maye 263, Hurts 261) because 8-team PPR QBs play ~14 games at a high PPG floor. That is arithmetic, not a recommendation to take QBs first — DraftScore / slot policy still govern pick.

Jefferson (ADP 11.7): e_ppg 12.391, e_games 14.233, e_points **176.4**, P10–P90 **105.5–258.4**, info **high**, driver **efficiency_vs_expected** (2025 catchable-share / QB-scheme residual). Priority is still `e_ppg_z` only.

Nabers (ADP 27.3): e_games 6.46, e_points **74.7**, P10–P90 11–147, info **medium**. Overlay PUP label is visible; it does not further cut this total.

Love (ADP 27.7, unmatched GSIS): e_points **47.1**, P10 **0**, P90 **119**, info **low**. Same fallback as the other unmatched rookies. Not a player-specific forecast.

Full CSV: `output/definitive_player_board.csv`.  
Quantiles: `output/e_points_residual_quantiles.csv`.

### Widest uncertainty ranges

These are mostly **veteran_injury_return** (cohort residual n=120, P10−P90 ≈ 196 points), not rookies. High information completeness does not shrink this tail.

| Player | ADP | e_points | P10–P90 | Info | Why the range is wide |
|---|---|---|---|---|---|
| Terry McLaurin | 46.9 | 117.4 | 54.5–250.8 | medium | Injury-return cohort + short sample |
| Chris Godwin Jr. | 80.0 | 88.9 | 26.0–222.3 | medium | Same |
| Brock Purdy | 88.0 | 163.2 | 100.3–296.6 | medium | Same |
| Mike Evans | 54.3 | 102.7 | 39.9–236.1 | medium | Same |
| David Njoku | 136.0 | 75.7 | 12.9–209.2 | medium | Same |
| Josh Allen | 34.2 | 283.0 | 218.4–403.2 | high | Veteran-stable residual ~185 pts even when data is complete |
| A.J. Brown | 18.2 | 168.5 | 104.0–288.8 | high | Same cohort width |

### Lowest information-confidence (28 players)

All unmatched GSIS / no prior season. Point estimate is a positional fallback (~47.1 for skill rookies, ~67 for the two unmatched QBs, 27.3 for Kenyon Sadiq). P10 is 0 for most of them.

Jeremiyah Love (27.7), Jadarian Price, Carnell Tate, Jonathon Brooks, Makai Lemon, KC Concepcion, De'Zhaun Stribling, Denzel Boston, Jordan James, Jordyn Tyson, Mike Washington Jr., Will Levis, Cyrus Allen, Jonah Coleman, MarShawn Lloyd, Tank Dell, Malachi Fields, Kenyon Sadiq, Antonio Williams, Emmett Johnson, Kaelon Black, Fernando Mendoza, Omar Cooper Jr., Bub Means, Germie Bernard, Travis Hunter, Kaden Wetjen, Caleb Douglas.

**Do not round these up.** A timeshare or unmatched rookie is supposed to look less definitive than Gibbs.

---

## Frozen surfaces and future tasks

Confirmed unchanged this task (git diff empty): `model.py`, `draft_score.py`, `slot_policy.py`, `config/slot_policy_current.json`, `live_status.py`, `pick_dispatch.py`, `output/overlay_gate.json` (`production: false`).

Logged, **not actioned**:

1. Championship-gate swap of **v6a** onto display `e_ppg` — isolated MAE win is not enough. P2: v6a × bins also does **not** beat prior_ppg × bins on veteran season-PPR (45.00 vs 45.05, CI includes 0). Do not open a display promotion on this card.
2. Championship-gate swap of **hazard `e_games` only** — **done, rejected.** `championship_title_ci` failed (Δ +0.0000, CI [0, 0]). Bins stay. Not a DraftScore change.
3. Retry Wikipedia OC ingest (429s); still not a Spec A input.
4. Optional quantile-regression layer as a complement to the empirical residual (research only until promotion). P4, parked.
5. Boutte (and any similar mid-offseason team change): current-year role is not in N-1 PBP; do not pretend it is. P3, parked.

---

## Test suite

`uv run pytest tests/ -v`: **156 passed** (2026-08-27, including P3–P5). No e_ppg / e_games swap. Overlay production=false. P6 and DraftScore availability-weighting were not started.
