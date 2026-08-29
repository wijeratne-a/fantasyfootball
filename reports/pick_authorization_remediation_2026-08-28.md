# Pick Authorization Remediation

**Date (UTC):** 2026-08-29  
**Scoring lock:** `ppr_8team_v1` / `dae0e05e986e5fe0` (unchanged)  
**Live data refreshed:** false  
**YouTube/FSE transcripts retried:** false  

---

## Executive result

**Board-to-pick bypass: closed.**

`ppr-engine pick` now fails closed unless a SHA-256-bound sidecar manifest authorizes the board. Legacy `output/board_2026.csv` has **no** valid contract and is **not pick-eligible**. Ridge/display-only and research/legacy statuses are rejected. Non-incumbent identities require a fingerprint-bound `promotion.write_authorized_decision()` artifact **and** a checked-in `config/approved_forecast_identities.json` entry (currently empty). `--allow-stale` is not a bypass.

This task did **not** run `apply-2026` or refresh ADP. There is **no** authorized incumbent board on disk yet. **`ppr-engine pick` should remain blocked** until a deterministic `apply-2026` build produces a matching manifest **and** ADP is inside the 72-hour window.

Default **new** production identity (when `apply-2026` is next run): `prior_ppg_x_bins` (incumbent). Ridge is written only as `board_2026_*_ridge_display.csv` with `pick_eligible=false`.

---

## Baseline trace (pre-change)

| Step | Location | What happened |
|---|---|---|
| CLI `apply-2026` | `cli.py` ~L343–346 | `apply_2026.apply_2026()` |
| Ridge write | `apply_2026.py` (was L263–265) | `board["e_ppg"] = predict_e_ppg(...)` — **ridge** |
| `e_games` / `e_points` | `draft_score.py` L220–231 | bins `e_games`; `e_points = e_ppg * e_games` |
| Board serialize | `apply_2026.py` ~L385–390 | `output/board_2026.csv`, `board_2026_{6,8,10}.csv` |
| Meta | `apply_2026.py` ~L395–404 | `board_2026.meta.json` (hash/ADP age; **no forecast identity**) |
| CLI `pick` | `cli.py` ~L371–380 | `pick_dispatch.run_pick()` |
| Board load | `pick_dispatch.py` `load_board_players` | `pd.read_csv(output/board_2026.csv)` with **no** promotion call |
| Columns consumed | `draft_sim._row_to_player` / `_pick_engine` | generic `e_ppg`, DraftScore bands, `p_model`, ADP |

**Pre-change identity consumed by pick:** ridge `e_ppg` (walk-forward MAE **49.33**), not incumbent prior×bins (**45.05**). `promotion.evaluate()` never wrote the board.

Existing `output/board_2026.csv` was **not** rewritten. It is now **legacy/unverified** for pick (missing sidecar).

---

## New authorization contract

**Schema:** `board_contract_v1` (`src/ppr_engine/board_contract.py`)  
**Sidecar:** `{board_filename}.manifest.json` next to the CSV (e.g. `board_2026.csv.manifest.json`)  
**SHA binding:** SHA-256 of **exact board file bytes**  
**Path binding:** resolved `board_path` in the manifest must match the file being validated  

**Incumbent lock:** checked-in `config/incumbent_forecast_lock.json`, fingerprint  
`1d63299d62e5e625c66aec8ac1fd159f8b3377c36dd2c8f6b61a6661c2093379`  
(code constant `REQUIRED_INCUMBENT_FINGERPRINT`). Mutating the lock file fails runtime validation. Incumbent is **not** re-promoted via `evaluate()`.

**Non-incumbent:** `promotion.write_authorized_decision()` writes a fingerprint (`decision_id` = SHA-256 of canonical body). Pick accepts it only if that id is listed in `config/approved_forecast_identities.json` (`approved_decision_ids`, currently `[]`). Hand-edits break the fingerprint; unlisted ids fail even if the JSON looks valid.

**Identity enums:** `incumbent` | `approved_candidate` | `display_only` | `research_only` | `legacy_unverified`  
Pick-eligible statuses: **incumbent**, **approved_candidate** only.

**Prediction map:** `prediction_columns.{e_ppg,e_games,e_points}` → actual CSV columns. Pick copies mapped columns onto `e_ppg` / `e_games` / `e_points` so a tempting ridge column cannot be used by name collision.

**Data health:** injury (`fetched_empty` ≠ healthy), depth (`stale_max_season_2024`), roster `label_only`, ADP freshness. Overlay production flags must stay false.

**FSE lineage:** `fse_attached`, `fse_context_artifact`, `fse_score_changed=false`, `fse_pick_changed=false`, `fse_claims_are_official_confirmation=false`. A pick-eligible manifest **cannot** be built if FSE change flags are true.

**Validator:** `validate_pick_board_contract(...)` — called by `pick` **before** loading predictions.

**ADP policy (A):** ADP-aware pick fails closed when ADP is stale over 72 hours. `--allow-stale` raises; it is **not** a bypass.

---

## Behavior changes

| Case | Result |
|---|---|
| Valid incumbent board + matching manifest + fresh ADP | Pick proceeds; prints identity, lock, SHA prefix, as-of, warnings (empty injuries ≠ health, stale DC, uncalibrated intervals, DraftScore unproven, FSE label-only). |
| Valid approved-candidate + fingerprint + registry id | Accepted only if all other fields match. Registry is empty in production. |
| Ridge/display-only | **PICK BLOCKED** (`display_only`). |
| Missing/legacy manifest | **PICK BLOCKED**. `board-audit` explains. |
| Hash mismatch | **PICK BLOCKED**. |
| Score lock mismatch | **PICK BLOCKED**. |
| Stale ADP (ADP-aware) | **PICK BLOCKED** (policy A). |
| Empty injuries | Warning: not health; overlay stays off. |
| Stale depth charts | Warning: not 2026 role truth. |
| FSE context attached | Warning: label-only; flags must be false or pick blocked. |
| `--allow-stale` | **PICK BLOCKED** (not a bypass). |

`apply-2026` now: `assert_locked_scoring`; production `e_ppg` from **prior PPG** (`assign_incumbent_and_ridge_display`); ridge stored as `ridge_display_e_ppg`; aliases `production_e_*` vs `ridge_display_e_*`; sidecar manifests; sibling `board_2026_{n}_ridge_display.csv` with `pick_eligible=false`. Missing prior PPG **fails closed** (no ridge fallback). Overlay production true **fails closed**. FSE is not merged into score columns.

---

## Migration and operator workflow

Inspect without changes:

```bash
uv run ppr-engine board-audit --board output/board_2026.csv
```

Build an authorized incumbent board (uses **local** cache; will change **new** `e_ppg` to prior×bins; do this only when you intend to rewrite boards):

```bash
uv run ppr-engine apply-2026 --slot 1 --league 8
```

View ridge navigation (not a pick recommendation):

```bash
uv run ppr-engine board-audit --board output/board_2026_8_ridge_display.csv
```

Attempt a pick only with an authorized board **and** ADP inside 72h:

```bash
uv run ppr-engine pick --slot 1 --board output/board_2026.csv
```

Diagnose blocks: `board-audit` error list. **No force-bypass command.**

**Right now:** do not run pick expecting a recommendation. Legacy board is unverified; ADP is past 72h. After a future `apply-2026`, pick still blocks until ADP is refreshed under a **separate** write-authorized task.

---

## Tests

Added: `tests/test_board_contract.py` (31 tests) covering accept/reject contract cases, mapped columns vs ridge trap, promotion fingerprint/registry, FSE flag refusal, ADP policy A, `--allow-stale` rejection, `run_pick` on a fixture board, FSE join score identity, AST isolation of `board_contract` from `pick_dispatch`.

Also updated: `test_season_ppr_failure_audit.py` (apply now assigns incumbent, not ridge, for production `e_ppg`); FSE import denylist includes `board_contract`, `promotion`, `model`.

**Full suite:** `uv run pytest tests/ -q --tb=line`  
**233 passed**, 0 failed, 0 skipped, 144 warnings, 46.44s.

Limitations: ADP-aware accept tests monkeypatch `inspect_data_health` (offline). Full `apply-2026` against production caches was **not** executed (would write boards / may snapshot ADP). Interval “confidence” prohibition is checked on contract disclosure text, not every historical markdown report.

---

## Security and residual risk

- A developer with filesystem access can still edit CSVs; pick will fail unless they also forge a matching SHA **and** the incumbent lock fingerprint **and** (for non-incumbent) the registry. Hash-only integrity is not a signed release.
- Compromising the checked-in lock + registry in git would authorize a new identity; treat those files as scoring-lock equivalents.
- `draft_readiness` still reads `board_2026.csv` for audits without the pick contract (not `ppr-engine pick`).
- Inner `dispatch_pick()` remains callable from tests without a manifest; **CLI pick** is gated.
- `apply-2026` still calls existing `load_or_fetch_adp` / `snapshot_adp` (pre-existing); this remediation did not invoke it.

---

## Current operator guidance

**Safe now:** scoring lock; research incumbent MAE 45.05 as the **evaluated** identity; overlay off; FSE as label-only captions; `board-audit` on the legacy board (expect blocked).

**Do not use:** `ppr-engine pick` on the current tree (legacy board, stale ADP). Empty 2026 injuries as health. P10/P90 as calibrated confidence. FSE as confirmation. Ridge `e_ppg` as the production recommendation.

**Before any numerical pick:** authorized incumbent (or registry-approved candidate) board + matching manifest + scoring lock + ADP &lt; 72h + overlay still off + FSE flags false.
