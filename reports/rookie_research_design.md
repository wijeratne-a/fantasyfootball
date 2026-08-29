# Rookie research design

**Date:** 2026-08-28  
**Code:** `src/ppr_engine/foundations/rookies.py`

## Incumbent baseline (preserved)

`rookie_position_x_draft_round_mean`: first-year NFL season PPR, walk-forward by draft class, buckets `r1`, `r2`, `r3`, `r4plus_or_udfa`. This matches `rookie_features.py` and is **not** prior_ppg (rookies have none).

Foundations **does not replace** that baseline. It adds:

- identity/crosswalk workflow (fail-closed collisions)
- documentation of years_exp=0 with NFL weeks
- explicit college ingest block

## Non-goals

- Do not ingest CFBD/NCAA without a lawful PIT snapshot archive.
- Do not write apply-2026 rookie `e_ppg`.
- Do not treat college_name on draft_picks as production.

Tests: `tests/foundations/test_rookies.py`.
