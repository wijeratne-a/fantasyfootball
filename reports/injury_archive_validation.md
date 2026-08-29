# Injury archive validation

**Date:** 2026-08-28  
**Code:** `src/ppr_engine/foundations/injuries.py`  
**Tests:** `tests/foundations/test_injuries.py`

## Cache build

- Historical events archived: **85,931**
- 2026 snapshot status: **fetched_empty**
- `healthy_inferred`: false
- `writes_e_games`: false
- `writes_health_factor`: false

## Tests

| Case | Result |
|---|---|
| fetched_empty snapshot is not healthy | pass |
| FSE ingest forces is_official=false / blocked_unofficial | pass |
| ingest with e_games raises PermissionError | pass |
| historical rows labeled usable_historical | pass |

## Isolation

FSE cannot become official. Empty 2026 ≠ healthy. No production score columns on archive frames.
