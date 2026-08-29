# Team context validation

**Date:** 2026-08-28  
**Code:** `src/ppr_engine/foundations/team_context.py`  
**Tests:** `tests/foundations/test_team_context.py`

## Cache build

| Output | n |
|---|---|
| team_week | 8,351 |
| team_season | 513 |
| coaching_events | 1,014 |
| OL adapter | assessment_only; player_level_numeric_adjustment=false |

## Tests

Pass rate 0.5 on a 1-pass/1-rush fixture. OC events carry `generic_numeric_adjustment=false` and a `published_at` when source provides `fetched_at`.

Manifest extra: `generic_new_oc_numeric_adjustment=false`.
