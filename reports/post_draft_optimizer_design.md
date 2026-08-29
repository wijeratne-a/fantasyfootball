# Post-draft optimizer design

**Date:** 2026-08-28  
**Code:** `src/ppr_engine/foundations/post_draft.py`  
**Tests:** `tests/foundations/test_post_draft.py`

## Role

Decision support after the draft. **No auto waivers. No auto trades.**

Uses the same starter constraints as `config/league_6team_26round_2qb.yaml` and the same lineup optimizer (point estimates, not P10/P90).

## Outputs

- Waiver add/drop pairs ranked by starting-lineup delta; `auto_execute=false`  
- 1-for-1 trade ideas ranked by our lineup delta; `auto_execute=false`

Does not call league APIs, does not write pick queues, does not mutate `e_points`.
