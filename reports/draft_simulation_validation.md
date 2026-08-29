# Draft simulation validation

**Date:** 2026-08-28  
**Tests:** `tests/foundations/test_simulations.py`

| Case | Result |
|---|---|
| YAML 6×26, lock hash, 8-team production roster untouched | pass |
| ridge board rejected for recommended strategy | pass |
| fixture_only strips FSE numeric, labels ADP stale, records latency | pass |
| all four opponent policies produce 156 picks / replay standings | pass |
| stale ADP blocks non-fixture authorized run | pass |
| used_p10_p90_as_outcomes is false | pass |

Snake length: 6×26 = 156. Scoring hash after sim import: `dae0e05e986e5fe0`.
