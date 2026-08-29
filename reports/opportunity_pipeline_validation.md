# Opportunity pipeline validation

**Date:** 2026-08-28  
**Code:** `src/ppr_engine/foundations/opportunity.py`  
**Tests:** `tests/foundations/test_opportunity.py` (synthetic)  
**Cache run:** `foundations.runner.run_local_cache_build` (read-only cache)

## Outputs (research-only)

| Artifact | Rows |
|---|---|
| output/foundations/opportunity_player_week.parquet | 275,073 |
| output/foundations/opportunity_team_week.parquet | 8,350 |
| output/foundations/opportunity_season_pit.parquet | 31,618 |

Season rollup seasons = 2010–2025 = seasons `< 2026`.

## Share formulas (documented denominators)

| Share | Numerator | Denominator |
|---|---|---|
| target_share | player targets | sum(targets) over (season, week, team) |
| air_yards_share | receiving_air_yards | sum(receiving_air_yards) over team-week |
| carry_share | carries | sum(carries) over team-week |
| snap_share | offense_snaps | sum(offense_snaps) over team-week (snap_counts) |
| inside5_carry_share | PBP rushes yardline_100≤5 | team-week inside-5 rushes |
| rz20_target_share | PBP targeted passes yardline_100≤20 | team-week RZ targets |

## Missingness (cache run)

| Field | non-null | null | Dominant null reason |
|---|---|---|---|
| target_share | 275,073 | 0 | cache stores 0, not NA, for non-skill rows |
| snap_share | 216,852 | 58,221 | snap_unjoined_or_identity_unresolved |
| inside5_carry_share | 172,373 | 102,700 | zero_or_missing_denominator (no team inside-5 that week) |
| rz20_target_share | 260,636 | 14,437 | zero_or_missing_denominator |

pfr→gsis collisions blocked: **12** (no silent resolve).

## Tests

Synthetic fixtures prove: team-week denominator, missing numerator → null not 0, zero denominator → null, PIT excludes target season, unjoined snaps stay null, PBP inside-5 share 1/2.

## Isolation

Does not import pick_dispatch / apply_2026 / draft_score. Does not write `board_2026.csv`.
