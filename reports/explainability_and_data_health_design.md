# Explainability and data-health design

**Date:** 2026-08-28  
**Code:** `src/ppr_engine/foundations/explainability.py`, `feature_catalog.py`  
**Tests:** `tests/foundations/test_explainability.py`

## Player lineage card

Authorized identity: `prior_ppg_x_bins`. Drivers listed **only** if the identity actually uses them:

- `prev_ppg` (aliases `ppg_prior`, `prior_ppg`)  
- `e_games_bins` (aliases `production_bins`, `e_games`)

`prev_target_share`, FSE labels, P10/P90, empty-injury status are **not** listed as drivers of the authorized identity. Other identities return an empty driver list with an explanatory note.

## Data-health dashboard (computed, not hardcoded)

Observed at cache-build as-of 2026-08-29T04:29:10Z:

| Flag | Value |
|---|---|
| injuries_2026 | fetched_empty, healthy_inferred=false (empty ≠ healthy) |
| depth_charts | stale_max_season_2024, n_2026=0 |
| FSE | label-only; numeric perturbation false |
| intervals | uncalibrated; not confidence |
| ADP 8-team | fetched 2026-08-26T04:46:20Z; age ≈ 71.7h; threshold 72h (fail-closed when over) |
| overlay production | false |

## Research registry dashboard

Read from `config/season_ppr_candidate_registry.json` (not hard-coded):

- n_candidates = **16**  
- by_status: rejected=9, blocked=7  
- n_eligible = **0**  
- `hardcoded=false`

The concurrent agent’s `opportunity_share_v1` row is included in those counts because it is in the JSON. This layer did not edit the registry.
