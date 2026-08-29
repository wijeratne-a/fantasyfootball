# Silent-fill CI evals

Scoring lock `ppr_8team_v1` / `dae0e05e986e5fe0`. Overlay `production=false`.

Infrastructure, not a model. Spec A, DraftScore, slot policy, the overlay gate, and `ppr-engine pick` were **not modified**. `promotion.evaluate()` remains the only fail-closed path to those surfaces. DraftScore availability weighting was scoped, not implemented (`reports/draftscore_availability_weighting_scoping.md`).

Full suite: **`114 passed`** (`uv run pytest tests/ -q`, 37.96s).

## What “silent fill” means here

A left join (or a sparse-by-default aggregation) leaves a column NaN where the true meaning is “no row to join.” A later `fillna(0)`, `np.where(isna, …)`, or bin assignment then treats that NaN as a **specific measured value**. Two production-adjacent hits of this shape:

1. RB touch-share: missing share filled to 0 (looked like a measured zero committee share).
2. Injury listing: missing listing binned as `unk` (haircut) instead of 0 Out weeks (healthy), so never-listed veterans were punished relative to listed-Questionable-never-Out.

An eval is an automated pass/fail check, not a guideline.

---

## Eval 1.1 — Static: unguarded fillna after a left join

**Implementation:** `ppr_engine.silent_fill_evals.scan_source` / `scan_package`. AST walk of every function in `src/ppr_engine/*.py`.

**What it flags**

- `.merge(..., how="left"|"right"|"outer")` in `_join_injuries` whose result is returned **without** calling `_fillna_injury_weeks_covered_seasons` and without a matched-row marker (`_source_row_found`, `_season_covered`, `_matched`, or `indicator=True`). This is the pre-fix injury shape: join, return NaNs, let `_bin_injury` invent meaning.
- `.fillna(0)` / `.fillna(0.0)` on a column whose name ends in `share`, `injury_out_weeks`, `injury_any_weeks`, or `wr_with_15pct`, unless a marker name appears in the same function or the four surrounding source lines.

**Pass:** every such fill has a marker (or the coverage handler), or is listed in `config/silent_fill_allowlist.json` with a non-empty `justification`.

**Fail:** any remaining `status=flagged` row after the allowlist is applied.

**Output:** `output/silent_fill_scan.csv`  
`file_path, line_number, join_variable, filled_column, has_matched_marker, risk_severity, status, check_type`

Count fills (`carries`, `targets`) used as numerators of a share are ignored (name does not match the sensitive suffix list).

---

## Eval 1.2 — Static: bin functions that treat NaN as a named category

**What it flags:** every top-level function named `_bin_*`. If it has a `pd.isna` / `.isna` branch, the function source must contain an explicit comment that NaN means **unknown / missing feed**, not a measured zero (regex: `NaN` near `unknown|unk|missing feed|not a measured|not never listed|genuinely unknown`). If there is no NaN branch at all, that is also a fail.

**Pass:** `_bin_injury`, `_bin_prev_games`, `_bin_exp` in `availability.py` each have that comment. After the injury fix, remaining NaN in `_bin_injury` **is** uncovered feed; covered-season never-listed is 0 **before** this bin runs.

**Fail:** NaN falls through to `"unk"` (or any named bin) with no adjacent intent comment — the injury bug’s exact shape.

**Output:** same CSV, `check_type = binning_nan_handling`.

---

## Eval 1.3 — Data-level: join match rates vs baseline

**What it checks** on `output/board_2026_8.csv`:

| feature | population | current | baseline | Δ |
|---|---|---:|---:|---:|
| `injury_out_weeks` | `matched_history` (n=191) | 1.000 | 1.000 | 0 |
| `player_id` | ADP board (n=218) | 0.876 | 0.876 | 0 |
| `prev_backfield_touch_share` | RB (n=67) | 0.866 | 0.866 | 0 |
| `prev_target_share` | WR/TE (n=122) | 0.861 | 0.861 | 0 |
| `vacated_target_share` | `matched_history` (n=191) | 0.838 | 0.838 | 0 |

**Pass:** \|Δ\| ≤ 5 percentage points, **or** `explained=yes` in `config/join_match_rate_baseline.json`.

**Fail:** a >5pp shift with no explanation on file. A collapse of RB share match toward 0 would be the dropped-column touch-share bug returning. A drop of injury match among `matched_history` below 1.0 would be the covered-season fill regressing.

The 27 unmatched ADP names (no GSIS id) are documented in `reports/jefferson_e_points_anomaly.md` and are **excluded** from the injury denominator.

**Output:** `output/join_match_rate_report.csv`.

---

## Eval 1.4 — Data-level: directional inversion

**What it checks**

1. **Synthetic multipliers.** `0 ≥ 1-3 ≥ 4+` (higher = more expected games). `unk` must not sit below `0` when `unk` means never-listed. Pre-fix WR table `{0: 1.15, unk: 0.877}` fails `unk_vs_0`. Post-fix `{0: 1.078, 1-3: 1.0, 4+: 0.80}` (no veteran unk) passes.
2. **Live board, veterans (`prev_games` ≥ 12).** Mean `e_games` by injury bin; currently `0` (13.47) ≥ `1-3` (13.14). Veteran `unk` count must be 0. It is.
3. **Delta file (retroactive).** Players whose `e_games` rose >0.5 after the fill (never-listed, were `unk`) had **lower** pre-fix `e_games` (mean 10.59) than players who fell >0.5 (already in bin `0`, lost the 1.15 clip; mean 11.63). That inversion **is** the injury bug. Post-fix means do not invert.

`0` vs `1-3` on small same-cell slices can invert from selection (healthy scratches in `0`, starters in `1-3`). That is **not** the silent-fill inversion; it is not forced isotonic in this task (that would be a model-design change). The live veteran aggregate is already monotonic.

**Output:** `output/monotonicity_check.csv`.

---

## Part 2 — Wired into the standard suite

Module: `tests/test_silent_fill_evals.py` (plus the earlier `tests/test_silent_fill.py` and `tests/test_injury_join.py`).

`uv run pytest tests/` runs these every time. No separate optional job. No GitHub Actions added (local suite still needs `data/cache` for other tests).

Allowlist: `config/silent_fill_allowlist.json`. Every entry has a required `justification`. Weakening the scanner to silence a flag is not permitted.

### Retroactive validation

`output/eval_retroactive_validation.csv`:

| eval | would have caught RB touch-share | would have caught injury | synthetic passes |
|---|---|---|---|
| 1.1 left-join fillna | yes | yes | yes |
| 1.2 binning NaN | no (not a bin bug) | yes | yes |
| 1.3 match rate | yes (dropped column → match ~0) | yes | yes |
| 1.4 monotonicity | no (not an ordinal bin) | yes | yes |

Together, both historical bugs are caught. Each eval that claims a catch also has a **constructed** snippet matching that bug’s shape (`SYNTHETIC_INJURY_PRE_FIX`, `SYNTHETIC_RB_PRE_FIX` in `silent_fill_evals.py`), not only the saved board snapshots. Pre-fix injury board snapshot (`output/board_2026_8_before_injury_fillna.csv`) dropped `prev_injury_out_weeks`; eval 1.4 therefore uses the delta file for the historical inversion, which is the quantity that actually moved.

No pre-fix RB-share board snapshot remains in `output/`; eval 1.1/1.3 reconstruct that shape synthetically (left-join then `fillna(0)` on `rb_carry_share` / all-null share column).

---

## Part 3 — Sweep of `src/ppr_engine/`

No new production-path missing-vs-zero bug. Frozen surfaces (`model.py`, `draft_score.py`, `slot_policy.py`, `live_status.py`, `pick_dispatch.py`) had **zero** flags; nothing was patched there.

Ten research `fillna(0)` hits on share-like columns remain. All are **threshold filters** (NaN `>= x` is already False) except `analysis.py` `_traps` `prev_target_share.fillna(0) < 0.12`, which **does** treat missing as low volume. That output is an elite-rate diagnostic table, not `e_games` / DraftScore / Spec A. It is allowlisted with that distinction written down, not silently passed, and **not patched** (would retitle a research trap, not a production number).

Full ledger: `output/part3_new_fills_found.csv`. `fix_applied=no` on all ten. `is_production_surface=no`.

**Marker-only edits this task (no value change):** `_source_row_found` / `_season_covered` on already-justified fills in `features.py`, `apply_2026.py`, and `availability_hazard.py`; NaN-intent comments on `_bin_*` in `availability.py`. These make eval 1.1/1.2 pass on the paths that were already correct after the two historical fixes.

---

## Part 4 — DraftScore (scoping only)

See `reports/draftscore_availability_weighting_scoping.md`. Confirmed: δ is `e_ppg_z` only. Not implemented. Not recommended as a now-item.

---

## Guardrails held

- DraftScore availability weighting was not implemented.
- Evals were not weakened; research fills went through the allowlist with justifications.
- Frozen production surfaces: reported clean, not patched.
- Retroactive checks against both historical bugs passed, including synthetic snippets.
- Suite is green: **114 passed**.

Implementation: `src/ppr_engine/silent_fill_evals.py`. Tests: `tests/test_silent_fill_evals.py`.
