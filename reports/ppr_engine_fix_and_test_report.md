# PPR engine — remaining fixes, full test run, and accuracy report

Research/reconciliation only. Scoring spec `ppr_8team_v1`, hash `dae0e05e986e5fe0`.

**Production Spec A, DraftScore, slot policy, overlay gate, and `ppr-engine pick` were not modified at any point in this task.** `promotion.evaluate()` remains the only path evidence can reach those surfaces, and it remains fail-closed (`writes_pick_dispatch=false`).

---

## Direct answer: is this more accurate than before?

**No.** Isolated PPG MAE did not move:

| Model | Prior MAE | Current MAE | Δ |
|---|---:|---:|---:|
| Prior-only | 3.064 | 3.064 | 0 |
| v4 blend | 2.846 | 2.846 | 0 |
| v5 xFP blend | 2.983 | 2.983 | 0 |
| v6a hybrid (games-weighted 3y + frozen v4) | 2.776 | 2.776 | 0 |

n = 6534 veteran-all walk-forward rows. Bootstrap CIs that previously excluded 0 still exclude 0 in the same direction. `promotion.evaluate()` on v6a is still `promotable=False`, failed bar `championship_title_ci` (title Δ vs production CI lo = −0.0288 ≤ 0).

What improved is **data integrity, reporting, and test/CI coverage** — not the model. A name-join for boarded players missing season N−1 history raised the 32-team mean lagged target-share Σ from **0.6664 → 0.6742**. That is a corrected coverage number, not a modeling win, and it does not enter DraftScore or pick.

---

## Part 1 — Repo sweep findings

Sweep of `.fillna(0)` / `fillna(0.0)` / `na_action` / left-merge-then-fillna across `src/ppr_engine/`, plus isolation, media, scoring-hash, and the RB coverage gap. Full ledger: `output/repo_sweep_findings.csv`.

### Silent fill / join risk (the class of the RB column bug)

| File:line | Severity | Missing join → plausible wrong number? | Fix required |
|---|---|---|---|
| `context_features.py:101` `trade_flags` left-merge of prior shares | medium | Yes — missing prior share summed as 0 | yes — flag, do not fabricate |
| `projection_v2.py:432` `attach_prior_volume` N−1-only join | medium | Yes — injured vets unmatched | yes — research name-join only |
| `volume_simplex.py:160` listed TS/carry `fillna(0)` | low | Residual bucket absorbs; `n_with` tracked | no |
| `projection_v2.py:560` budget sum `fillna(0)` | low | Same as listed simplex; RB-missing now flagged | no |
| `features.py:411` `thin_wr_room` after WR-count merge | low | Empty WR group is truly 0 WRs at 15% | no |
| `ppg_v4.py:468` `shrink_series` on `lag_rb_carry_share` → 0.25 | medium | Modeling prior, not a silent join zero | **no** (would move MAE) |
| `draft_score.py` / `apply_2026.py` / `live_status.py` `exp_ppg.fillna(0)` | info | Production-adjacent | **no** (frozen) |

### `consistency_audit.py` and `turn_policy.py`

Neither module has `.fillna(0)` after a left merge. Neither imports `pick_dispatch`. Both are research/reconciliation:

- `consistency_audit.py` compares title-rate JSON artifacts only when experiment manifests match.
- `turn_policy.py` writes `output/turn_policy_grid.json` (including a `ship_slot_r16_policy` **suggestion**). It does **not** write `config/slot_policy_current.json`.

Static CI: `tests/test_research_isolation.py` AST-walks `src/ppr_engine/*.py` and fails if any non-allowlisted module imports `pick_dispatch`. Allowlist: `pick_dispatch.py`, `cli.py`, `apply_2026.py`, `draft_readiness.py`.

### `promotion.evaluate()` isolation

Prior tests asserted fail-closed bars and `writes_pick_dispatch is False`. They did **not** assert the module never imports `pick_dispatch`. Added:

- `tests/test_promotion.py::test_evaluate_never_imports_pick_dispatch` (AST)
- `tests/test_research_isolation.py::test_evaluate_does_not_load_pick_dispatch` (`evaluate()` must not load that module)

### RB carry-coverage gap (~0.20)

This is **off-board 2025 RB carries**, not boarded RBs missing a prior share. 67 boarded RBs; gap = 2314 / 11882 = **19.5%** of prior-year team RB carries.

| cohort | count | carries | % of gap |
|---|---:|---:|---:|
| featured_not_on_adp_board | 8 | 944 | 40.8% |
| committee_or_backup | 18 | 647 | 28.0% |
| rookie_prior_year_not_on_board | 18 | 352 | 15.2% |
| depth_low_volume | 22 | 214 | 9.2% |
| short_sample_not_on_board | 33 | 157 | 6.8% |

**Not fabricated.** Rookies have no NFL history; featured/committee names simply are not on this ADP board. Jonathon Brooks / MarShawn Lloyd have 2024 history only — a name-join does not move the 2025 off-board carry total (gap table unchanged at 2314). `apply_2026.py` was not changed.

### Media library (half-PPR / 12-team)

**Not converted.** `data/media_perfect_drafts.json` has no reception-level projections to restate at 1.0 PPR / 8-team roster. Option (b): excluded from points-training, PPG MAE, season-PPR accuracy, and `promotion.evaluate` evidence. `POINTS_ACCURACY_EXCLUDED = True` in `media_drafts.py`; `ppr_prediction_audit` and `media_draft_backtest` assert it.

### Scoring hash enforcement

`assert_locked_scoring()` in `scoring_spec.py` requires `scoring_hash() == "dae0e05e986e5fe0"`. Wired into `scoring.aggregate_seasons` (every season PPR total) and research writers: v4/v5/v6, volume simplex, points audit, projection v2/baseline/championship, overlay/draft/media backtests, consistency, turn-policy, TE-tier, analysis, backtest, audit.

**Not given an in-module assert** (production-adjacent or kernel; callers assert):

- `championship.py` / `draft_sim.py` — used by pick via `pick_dispatch`
- `draft_score.py`, `apply_2026.py`, `live_status.py` — frozen production
- `points.py` — per-play kernel; missing stat cols as 0 is correct scoring, not a join bug

---

## Part 2 — Fixes applied (research/test only)

Each row with `fix_required=yes` in `output/repo_sweep_findings.csv`:

1. **CI isolation** — `tests/test_research_isolation.py` + promotion AST/runtime tests.
2. **Scoring hash** — `assert_locked_scoring()`; `scoring.aggregate_seasons` fail-closed.
3. **Media exclusion** — `POINTS_ACCURACY_EXCLUDED`; asserted on MAE/audit paths.
4. **Trade-share fillna** — `trade_flags` no longer treats missing prior share as 0 before the team sum; `trade_acquired_share_incomplete` flags incomplete teams. **Numeric share unchanged** (groupby sum already skipped NaN).
5. **Name-join** — `attach_prior_volume` falls back to latest hist season ≤ N−1 by `name_norm`+`pos` when the N−1 `player_id` join misses. Research board/simplex only. **Did not change `apply_2026.py`.**

**Flagged metric delta from (5):** 32-team mean lagged target-share Σ **0.6664 → 0.6742** (+0.0077). Teams with Σ < 0.70: 22 → 21. RB listed carry mean **0.7953 → 0.7966**. Board RB carry-coverage mean **0.8038 → 0.8050**. Off-board 2025 gap **unchanged** (2314 carries). This is last-available NFL history on boarded names, not a fabricated 2025 share and not a PPG MAE change.

No fix touched Spec A, DraftScore, slot policy, overlay gate, or pick.

---

## Part 3 — Full test suite

Command: `uv run pytest tests/ -v`

**Final green run:** 71 passed, 0 failed, 0 skipped (2.34s).

First run after Part 2: **70 passed, 1 failed**. Failure was introduced by this task’s name-join (not pre-existing):

- File: `tests/test_projection_v2.py`
- Test: `test_attach_prior_volume_name_joins_older_season_when_n_minus_1_missing`
- Assertion/error: `KeyError: Index(['pos'])` then `TypeError` assigning player_id into a float64 column
- Fix: keep `pos` on the name-join frame; initialize new columns as object dtype
- Re-run: 71 passed

**Scoring-hash lock tests (unmodified files) still pass:**

- `tests/test_ppg_v4.py::test_scoring_hash_locked`
- `tests/test_ppr_prediction_audit.py::test_scoring_matches_full_ppr`

**Promotion isolation tests pass:**

- `tests/test_promotion.py::test_evaluate_never_imports_pick_dispatch`
- `tests/test_research_isolation.py::test_research_modules_do_not_import_pick_dispatch`
- `tests/test_research_isolation.py::test_promotion_module_does_not_import_pick_dispatch`
- `tests/test_research_isolation.py::test_evaluate_does_not_load_pick_dispatch`

Part 4 was not started until this suite was green.

---

## Part 4 — Before/after accuracy

Commands re-run (fresh):

```
uv run ppr-engine ppg-v4
uv run ppr-engine ppg-v5
uv run ppr-engine ppg-v6-rolling --league 8
uv run ppr-engine ppr-points-audit
uv run ppr-engine volume-simplex
uv run ppr-engine promotion-eval --v6a
uv run ppr-engine consistency-audit
uv run ppr-engine turn-policy-grid
```

Full table: `output/before_after_accuracy_report.csv`.

MAE walk-forwards and v6a championship CIs are **identical** to the last established values (including bootstrap CIs). v5/v6 championship used 8 slots × 15 years × 400 inner draws; the summary `n=120` column is slot-years, not draw count.

`promotion-eval --v6a`: `promotable=False`, `default=deny`, `failed=['championship_title_ci']`, `writes_pick_dispatch=false`. Unchanged, as expected — none of today’s fixes touch the championship simulation.

The only MAE-adjacent numerical moves are the volume-reconciliation coverage stats from the name-join (above). PPG MAE was never wrong; reporting of lagged listed shares on the 2026 board was incomplete.

**Turn-policy grid** (research; does not write `config/slot_policy_current.json`): recommended follow/policy per slot is **unchanged** (4 and 6: `engine_with_policy` / `te_force`; 7 and 8: `adp` / shipped). Slot 7/8 numbers match the 2026-08-16 artifact exactly. Slot 4/6 `te_force` point Δ vs ADP moved (0.0394 → 0.0233 and 0.0156 → 0.0061); both CIs still include 0. This task only added `assert_locked_scoring()` to `turn_policy.py` — that cannot change title rates. The move is a re-run against current MC/board code vs an Aug 16 artifact (`data_update`), not a Part 2 bugfix and not a promotion signal.

---

## Next queued items — sequencing unchanged

This task’s findings do **not** change the three-item queue:

1. **Linear-vs-tree diagnostic** on identical inputs (optional `[trees]` extra — still not a production path).
2. **Injury hazard model** vs current injury-week bins.
3. **Traveling OC profiles** (NSPR/pace/personnel) vs binary `new_hc`/`new_oc`.

Reason: MAE is unchanged; the remaining accuracy ceiling is still signal (routes, availability hazard, scheme), not another silent fillna. v6a still fails the title CI. Do not promote.

---

## Guardrail restatement

Spec A (`model.py` `PE_FEATURES_A`), DraftScore (`draft_score.py`), slot policy (`slot_policy.py` + `config/slot_policy_current.json`), overlay gate (`live_status.py`, production overlay still off), and `ppr-engine pick` (`pick_dispatch.py`) were **not modified**. `promotion.evaluate()` remains the sole, fail-closed gate to those surfaces.
