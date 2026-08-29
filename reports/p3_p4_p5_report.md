# P3–P5: Team-change role, calibrated uncertainty, as-of bus

Generated 2026-08-27. Scoring lock `ppr_8team_v1` / `dae0e05e986e5fe0`.

This is measurement and display-layer work. Spec A, DraftScore, slot policy, `ppr-engine pick`, and overlay `production=false` were not modified. `promotion.evaluate()` remains the only path onto pick-affecting surfaces. P2 stays closed (no season-PPR arm beat 45.05). Hazard, v4, v6a, and ridge were not reopened as season-PPR candidates. P6 and DraftScore availability-weighting were not started.

---

## P3 — Team-change role (the Boutte class)

### Problem

P0 made `team_change` a computed flag (36 live rows). It did not fix the inputs. For every flagged player, ridge still sees last year's target / air-yards / route / carry shares as if they transferred to the new offense.

The incumbent for this test is **keep N-1 share** (today's apply-time behavior). That is not the P2 season-PPR incumbent. Role shares feed production ridge, so the MAE here is ridge × bins on the role-uncertainty cohort — not prior_ppg × bins (ledger 45.4 for `veteran_role_change`). Using prior_ppg would be a no-op: remapping shares cannot change last year's PPG.

Decision rule (stated before seeing results): a remap becomes a promotion candidate only if it beats keep-N-1 on the **team-changed sub-slice of `veteran_role_change`** with year-block CI hi < 0. A win would need a full `promotion.evaluate()` (role → e_ppg → e_ppg_z; DraftScore consumes `e_ppg_z`; not a P1 structural zero). Do not implement the remap in this task. If neither candidate wins, or 2026 depth charts do not exist: ship the honest-minimum (widen/downgrade). Ship the honest-minimum either way.

### Depth chart (candidate 2)

Max season in `depth_charts` cache: **2024**. 2026 chart is not in the feed. **Not buildable.** Not simulated from stale 2024 data.

### Evaluation (`output/team_change_remap_evaluation.csv`)

Walk-forward ridge, seasons < year, prediction-time remap only. `e_games` held at production bins. Shrinkage is `ppg_v4.shrink_series` (rate = vacated, n = 16 when vacated known else 0, mu = N-1, k = 8).

| candidate | cohort | sub_slice | n | MAE | Δ vs keep-N-1 | CI | beats? |
|---|---|---|---:|---:|---:|---|---|
| keep_n1_share | veteran_role_change | all | 2310 | 47.93 | 0 | — | incumbent |
| keep_n1_share | veteran_role_change | team_change | 850 | 46.39 | 0 | — | incumbent |
| keep_n1_share | ALL | team_change | 1948 | 45.21 | 0 | — | incumbent |
| vacated_volume_shrink | veteran_role_change | all | 2310 | 49.10 | +1.17 | [+0.73, +1.58] | **no** (worse) |
| vacated_volume_shrink | veteran_role_change | team_change | 850 | 49.56 | +3.17 | [+2.07, +4.11] | **no** (worse) |
| vacated_volume_shrink | ALL | team_change | 1948 | 46.78 | +1.57 | [+0.92, +2.27] | **no** (worse) |
| depth_chart_2026 | (all slices) | — | 0 | — | — | — | not buildable |

Vacated-volume shrink **loses** on the slice that matters. CI excludes zero against the candidate. Not a promotion candidate.

### What shipped vs what was logged

- **Logged for future promotion:** nothing. No remap won.
- **Shipped (display, P0 class, no promotion gate):** honest-minimum. Team-changed players get a one-level `data_completeness` downgrade and the reason `team change: new-team role unknown, N-1 share used as fallback`. Idempotent. Does not touch e_ppg / e_games / e_points / DraftScore. Interval widening is P4's conformal mover pool, not a one-off multiplier here.

CLI: `uv run ppr-engine team-change-remap`.

---

## P4 — Calibrated uncertainty

### Method choice

| Option | Verdict |
|---|---|
| Quantile regression (linear or tree) | Ruled out as first ship. Extra models per quantile, would need a linear-vs-tree bake-off, no finite-sample coverage guarantee. |
| Hierarchical/Bayesian from P1 hazard | Ruled out. Would reintroduce a championship-rejected games model. P1 closed; this task must not reopen hazard. |
| **Walk-forward split conformal** | **Chosen.** Calibration = seasons < year (time-aware; does not assume global exchangeability on a non-stationary panel). Joint season-PPR residual only — P10(ppg)×P10(games) remains forbidden. |

**Center:** live displayed identity `pred_prod_points` (ridge × bins). P2 found this loses to prior_ppg × bins (45.05) and forbade implementing that swap here. Intervals that do not contain the number on the board are dishonest. Coverage around prior_ppg × bins is a sensitivity CSV (`output/interval_coverage_prior_center.csv`), not the shipped center.

### Coverage (`output/interval_coverage_report.csv`)

Tolerance: actual P10-below and P90-above rates in **[0.07, 0.13]** for slices with n≥80.

| position | completeness tier | n | P(y&lt;P10) | P(y&gt;P90) | within 7–13%? |
|---|---|---:|---:|---:|---|
| ALL | ALL | 8305 | 0.077 | 0.086 | yes |
| QB | ALL | 1058 | 0.149 | 0.085 | **no** |
| RB | ALL | 2341 | 0.071 | 0.097 | yes |
| WR | ALL | 3151 | 0.074 | 0.080 | yes |
| TE | ALL | 1755 | 0.046 | 0.080 | **no** |
| ALL | high | 2264 | 0.119 | 0.139 | **no** |
| ALL | medium | 4475 | 0.062 | 0.076 | **no** |
| ALL | low | 1566 | 0.058 | 0.037 | **no** |
| ALL | team_change | 1948 | 0.098 | 0.041 | **no** (P90 too conservative) |
| ALL | not_team_change | 6357 | 0.070 | 0.099 | yes |

**coverage_passed = False.** Aggregate ALL/ALL is inside tolerance; QB, TE, and every completeness tier fail. **`interval_confidence` / `coverage_tier` was not added.** Shipping a calibrated-looking field after this table would be the named confidence scam.

### Anti-gaming

High-completeness P90 rate **0.139** (slightly too narrow on the right). Medium/low tiers are too wide (P10 rates 0.062 / 0.058). Aggregate “yes” is bought by mixing tiers. Anti-gaming **fail**. Do not read ALL/ALL as a pass.

### Team-change widening (P3.5 / P4.5)

Movers use the wider of the position conformal band and the team-change-only conformal band (empirical residual quantile of movers, not an arbitrary ×1.5). Mean width movers **>** mean width stayers (`movers_wider=True`). Mover P10 rate 0.098 is in band; mover P90 rate 0.041 is too conservative (few outcomes above P90). Widening is coverage-driven and currently over-wide on the right tail. That is disclosed, not claimed calibrated.

### Rename

Display schema: `information_confidence` → **`data_completeness`** (join / identity / sample-size completeness — what the field always measured). `definitive_player_board.csv` and `draft_prep_board.csv` use `data_completeness_tier`. No `interval_confidence` field.

Frozen pick surfaces still key player dicts on `information_confidence` (`pick_dispatch`, `slot_policy_current.json` rule name `information_confidence_not_low`, `draft_sim` / `draft_readiness` profile key). Production `board_2026_*.csv` keeps `information_confidence` as a **pick-compat alias equal to `data_completeness`**, plus the public `data_completeness` column. Same join-completeness value, not a calibration claim. pick_dispatch.py was not edited.

CLI: `uv run ppr-engine calibrated-intervals`.

---

## P5 — Daily as-of bus (fail-closed)

### Structure

Every item: `published_at` (or `as_of` / `source_published_at`), `source_type` ∈ {official_injury_report, transaction, depth_chart, rumor}, staleness via `expires_at` or “until next official report / roster snapshot.” **No published_at → rejected at ingest. Not a warning.**

Effect types at ingest:

| source | effect | may write scores? |
|---|---|---|
| transaction | **label_only** | no (P0-class flag only; no overlay backtest required) |
| rumor / curated camp | **label_only** | no, by construction |
| official_injury_report | e_games_multiplier_candidate | only with passing overlay-style backtest for that source type |
| depth_chart | role_remap_candidate | only with passing overlay-style backtest |

Default is not writing scores. A passing backtest flips a **source type**, not the global overlay forever. Current `overlay_gate.json`: `passed=false`, `production=false`. Harmful-fade 14.3% on official remains the gate.

Score columns the bus will not write without a pass: e_ppg, e_games, e_points, e_ppg_z, p_model, health_factor, DraftScore columns, lagged role shares.

### Transaction as-of (live)

`uv run ppr-engine asof-bus` diffs current roster/ADP team vs `output/asof_roster_snapshot.csv`. A new roster team vs the last snapshot sets `team_change` with `team_change_detected_at` / `team_change_published_at`. First run wrote 222 snapshot rows, 0 new diffs (no prior snapshot). Subsequent refreshes catch mid-offseason moves without a Wikipedia OC scrape. **Classification: label_only.** Does not write e_games or role features.

### 2026 injury feed (dormant)

`injuries_2026` is still empty. Path is wired: official week-1-close reports classify as `e_games_multiplier_candidate`. Validated on historical **2018–2025** week-1-close objects already used by `overlay_backtest.py` — **635 items**, 25 sampled through `apply_item_to_board` with the live gate, **25 blocked**. **2026 data was not backfilled or simulated.** When nflverse publishes 2026 weekly injuries they enter this same gate, not a new news brand.

### Curated camp / rumor

CMC, Jacobs, Rice, Olave, Nabers remain `label_only`. Tests attempt an e_games write and assert `AsOfGated`. Overlay production stays false.

CLI: `uv run ppr-engine asof-bus`.

---

## Cross-cutting verification

### Test suite (green after each part, then final)

| After | command | result |
|---|---|---|
| P3 | `uv run pytest tests/ -q` | 143 passed |
| P4 | `uv run pytest tests/ -q` | 150 passed |
| P5 (final) | `uv run pytest tests/ -q` | **156 passed** |

Isolation: `team_change_remap.py`, `calibrated_intervals.py`, `asof_bus.py` do not import `pick_dispatch`.

### Stability (same diagnostic as P2 §3.1)

| Check | value | stable |
|---|---|---|
| Jefferson e_points (ridge × bins, post never-listed fill) | 176.36 | **True** (matches 176.4) |
| Jefferson e_games | 14.233 | **True** |
| P2 incumbent prior_ppg × bins veteran MAE | 45.05 (n=6534) | **True** |
| P1 bins remain on the live board (no hazard write to apply) | Jefferson still bins identity | **True** (championship not re-run; display identity unchanged) |

### Frozen surfaces

Git diff empty on `draft_score.py`, `slot_policy.py`, `pick_dispatch.py`, `model.py` (Spec A), `config/slot_policy_current.json`, `output/overlay_gate.json` (`production: false`). `apply_2026.py` still has the P0 trust-flag hook plus a `data_completeness` column; it does not swap e_ppg or e_games.

### P6 / DraftScore availability-weighting

Not started. `reports/draftscore_availability_weighting_scoping.md` was not used as an implementation spec. No new features, no paid charted-routes ingest, no δ = z(e_points) candidate.

---

## What “promotion” would mean from this task

- **P3 remap:** would be a pick-affecting role-feature change. It lost. No promotion task.
- **P4 intervals:** display-only. Coverage failed. Not a calibrated product. No `interval_confidence` field.
- **P5 transaction as-of:** already shipped as label-only, same category as P0. Injury multipliers still need overlay_backtest to pass before they can write e_games.

Re-run: `uv run ppr-engine team-change-remap && uv run ppr-engine calibrated-intervals && uv run ppr-engine asof-bus`.
