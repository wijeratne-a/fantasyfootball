# Injury / eligibility source assessment

**Date:** 2026-08-28  
**No live refresh. No FSE fetch.**

## Verdict

Historical nflverse injuries exist and may be archived as research events. **2026 feed is fetched_empty (0×0) and is not a health certificate.**

| Table | Status | Rows | Season span |
|---|---|---|---|
| injuries.parquet | present | 85,931 | 2010–2025 |
| injuries_2026.parquet | fetched_empty | 0 (shape 0×0) | — |

Columns on historical: `gsis_id`, `week`, `report_status`, `practice_status`, `report_primary_injury`, `date_modified` (usable as `published_at`).

## Rules encoded

- Empty / missing 2026 → `source_missing` or `fetched_empty`, `healthy_inferred=false`.
- FSE / YouTube / transcript sources cannot become `official`.
- No writes to `e_games` or `health_factor`.
- Overlay production remains false; this archive does not flip it.

## Not sources of official eligibility

- FSE captions / claims
- Manual rumor overlays (`data/injury_overrides.csv` is a separate live-status product; foundations archive does not promote it to official)
- Depth charts (stale max 2024)
