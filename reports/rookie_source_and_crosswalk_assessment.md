# Rookie source and crosswalk assessment

**Date:** 2026-08-28

## Sources

| Table | Status | Rows | Notes |
|---|---|---|---|
| draft_picks | present | 12,927 | draft capital; preseason-valid after the draft |
| rosters | present | 46,786 | years_exp, rookie_year; includes 2026 |
| players | present | 25,052 | rookie_season, draft_round |
| player_weeks | present | 275,073 | **NFL** weekly stats |
| ff_playerids | present | 12,480 | cfbref_id on some rows; **no college boxes** |
| college_player_seasons | source_missing | 0 | blocked |

## Crosswalk workflow

1. Prefer `gsis_id` from draft_picks / rosters / players.  
2. pfr / espn / sleeper via `ff_playerids` only when unique.  
3. Collisions require curated override (`author`, `reason`, `date`) in `data/crosswalks/identity_overrides.csv`.  
4. Unmatched stay unmatched — never silent.

## years_exp=0 with NFL stats

4,691 player-seasons have `years_exp=0` **and** NFL `player_weeks` rows. Documented as NFL participation (practice-squad / redshirt / listing convention), **not** college production.

## College ingest

Blocked: `no_lawful_pit_college_box_score_source`. `cfbref_id` is an identifier, not a box-score dump.
