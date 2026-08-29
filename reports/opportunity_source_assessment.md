# Opportunity source assessment

**Date:** 2026-08-28  
**Scope:** local nflverse cache only. No live refresh.

## Verdict

Pipeline-ready from **existing** cache. `player_weeks`, `snap_counts`, and `pbp_slim` are present through 2025. There are **no 2026 weekly rows** (expected for a 2026 preseason). PIT rule: for target season Y, use seasons `< Y` only.

## Tables

| Table | Status | Rows | Season span | n_2026 | Role |
|---|---|---|---|---|---|
| player_weeks | present | 275,073 | 2010–2025 | 0 | counting stats (targets, carries, air yards, TDs) |
| snap_counts | present | 324,611 | 2013–2025 | 0 | offense snaps; **pfr_player_id only** |
| pbp_slim | present | 737,117 | 2010–2025 | 0 | inside-5 / RZ HVO |
| players | present | 25,052 | — | — | gsis/pfr crosswalk |
| ff_playerids | present | 12,480 | — | — | secondary ids; collisions exist |
| ff_opportunity | present | 91,042 | 2010–2025 | 0 | xFP research baseline; not a forecast writer |

`data/cache/ingest_manifest.json` `fetched_at` = 2026-08-26T08:32:04Z. This build did not re-fetch.

## Gaps (null + missingness_reason, never invented zeros)

- Snap counts start 2013; 2010–2012 snap_share is unjoined.
- Snap identity is pfr→gsis; collisions without curated override stay unresolved.
- `player_weeks.target_share` from nflverse is **not** the foundations share; foundations recomputes from team-week sums.
- 2026 preseason has no current-season opportunity weeks.

## Production coupling

`production_consumers=[]`. This pipeline must not write `e_ppg` / pick / board.
