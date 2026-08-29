# Route-usage source assessment

**Date:** 2026-08-28

## Verdict

**Blocked.** No PIT-valid charted routes-run source in the local cache. Do not fabricate routes from snaps or targets.

| Table | Present | Route-named columns | Interpretation |
|---|---|---|---|
| ftn_charting | 185,215 rows (2022–2025) | none | catchable/contested/screen/RPO; **not** routes-run |
| ngs | 26,723 | none | separation/cushion; not routes-run |
| participation_dropbacks | 5,247 | inferred/snap-proxy flags (`pbp_inferred_route_share`, `is_true_route_metric`, …) | on-field for dropbacks; **not** charted routes |
| snap_counts | 324,611 | none | offense snaps — must not be relabeled routes |
| player_weeks | 275,073 | none | targets — must not be used as route substitute |

Existing production name `prev_route_participation` is a **snap proxy** (`src/ppr_engine/route_labels.py`). Foundations will not emit a charted-route feature until a lawful PIT charting dump exists.

Block reason: `no_pit_valid_charted_route_source`.
