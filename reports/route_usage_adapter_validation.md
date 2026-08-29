# Route-usage adapter validation

**Date:** 2026-08-28  
**Code:** `src/ppr_engine/foundations/routes.py`  
**Tests:** `tests/foundations/test_routes.py`

## Adapter

`RouteUsageAdapter` protocol. Default implementation: `BlockedRouteAdapter`.

`load_player_week()` returns an empty frame with `missingness_reason=no_pit_valid_charted_route_source`.

`refuse_fabricated_routes(snaps, targets)` raises `PermissionError`.

Manifest `pit_status=blocked_no_lawful_source`.

## Tests

| Case | Result |
|---|---|
| snaps/targets fabrication refused | pass |
| empty cache dir → blocked | pass |

No charted-route rows were invented.
