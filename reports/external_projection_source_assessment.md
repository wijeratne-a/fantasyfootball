# External projection source assessment

**Date:** 2026-08-28

## Verdict

**Blocked.** `data/raw/external_projections/` has no lawful historical snapshots. FSE transcripts under `data/external_analyst/fse/` are **not** projection snapshots and are not ingested here.

Do **not** scrape FantasyPros / ESPN / etc. A fixture provider (`provider=fixture`) is allowed only in tests.

## Required snapshot fields

`provider`, `snapshot_published_at`, `player_id`, `season`, `metric`, `value`. PIT: published_at ≤ as_of; retrieved later is allowed if publication is before cutoff.

Lawful providers in code: `fixture`, `manual_archive`, `incumbent_research`.
