# Route-tier feasibility

Generated 2026-08-25T06:09:21.893424+00:00 for `ppg_v4_2026.08.25_research`.
Production DraftScore / Spec A / slot policy / pick queue were not modified.

## Scoring lock
Hash `dae0e05e986e5fe0` matches `scoring.ppr_points` / `dae0e05e986e5fe0`.

## Tier 1 — charted true routes
**Not available in this repository.** No vendor file with per-player `is_true_route`, `route_type`, and `alignment` on every eligible receiver.

NGS cached tables have `avg_separation`, YACOE (~12% lagged player-seasons) and RYOE (~4%). Those are tracking-adjacent residuals on *targeted* or *rushing* players, not route vs. block on every snap. They are **not** Tier 1.

nflverse participation `route` is **the primary (targeted) receiver's route type** on that play (`CORNER`, `GO`, `SLANT`, …). It is not a roster of who ran a route vs blocked.

FTN charting (nflverse `load_ftn_charting`, 2022+) is play-level (screen, RPO, motion) and does **not** list route-runners vs pass-blockers.

Target schema when a charting vendor is licensed:

```
player_id, game_id, play_id, is_true_route, route_type, alignment, was_targeted
```

Route-type taxonomy (do not reverse-engineer from Tier 2/3):

- **Vertical:** go, fade, post, corner, seam
- **Intermediate:** dig, deep_over, cross, glance
- **Short/quick:** slant, drag, out, speed_out, whip, flat, option
- **Sideline timing:** hitch, curl, comeback
- **Designed touch:** bubble_screen, tunnel_screen, jet_touch
- **RB/TE mismatch:** wheel, angle_texas, leak
- **Non-route:** pass_block, chip_release, stay_in_protection

Required player-season aggregates once Tier 1 exists: route_share_by_type, target_rate_by_type, yprr_by_type, fp_per_route_by_type, red_zone_route_rate.

## Tier 2 — PBP / participation inferred routes

### Cached `pbp_slim`
63 columns. **No** `route`, `pass_block`, `was_pressure`, alignment, or offense-player list.
Present: `receiver_player_id` (targeted player only), `qb_dropback`, `pass`, `sack`.
**Cannot** build `is_route_inferred = eligible AND not pass-blocker` from `pbp_slim` alone.

### nflverse `load_participation()` (2016+)
`ingest.py` already called this inside `ingest_coverage_rates`, then **threw away** the player-play file after computing league single-high / two-high rates. Raw participation was not cached as a player-route table.

Participation columns that exist: `offense_players`, `offense_positions`, `was_pressure` (QB pressure, not assignment), `route` (targeted receiver only). **No pass-block assignment column.**

What we can build today (now ingested as `participation_dropbacks`): skill-position players on the field for a PBP dropback. Provenance:

- `route_measurement_tier`: `pbp_participation_on_field`
- `is_true_route_metric`: false
- `te_pass_block_excluded`: false
- `is_route_inferred`: on-field for a dropback at WR/TE/RB — **does not** distinguish blocking TEs/RBs from route-runners

This is still better than `snap% × team_dropbacks` because it is dropback-specific on-field presence, not overall offensive snap rate assumed constant across run and pass.

Ingest status: available=True n_player_seasons=5247 seasons=[2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025] error=None

### Per-season diagnostics

| season | participation_plays | dropbacks_in_pbp | dropbacks_matched | skill_on_field_rows | route_nonempty_rate | has_pass_block_col | missing_week_rate | missing_team_rate |
|---|---|---|---|---|---|---|---|---|
| 2016 | 48434 | 21271 | 21267 | 196145 | 1.0000 | False | 0.0000 | 0.0000 |
| 2017 | 47998 | 20589 | 20586 | 198605 | 1.0000 | False | 0.0000 | 0.0000 |
| 2018 | 47875 | 20926 | 20923 | 195956 | 1.0000 | False | 0.0000 | 0.0000 |
| 2019 | 48034 | 21191 | 21188 | 197448 | 1.0000 | False | 0.0000 | 0.0000 |
| 2020 | 48513 | 21067 | 21067 | 198523 | 1.0000 | False | 0.0000 | 0.0000 |
| 2021 | 50714 | 22075 | 22075 | 208555 | 1.0000 | False | 0.0000 | 0.0000 |
| 2022 | 50150 | 21373 | 21373 | 206332 | 1.0000 | False | 0.0000 | 0.0000 |
| 2023 | 46168 | 21885 | 21885 | 213674 | 0.4249 | False | 0.0000 | 0.0000 |
| 2024 | 45919 | 21455 | 21455 | 213424 | 0.4165 | False | 0.0000 | 0.0000 |
| 2025 | 45184 | 20989 | 20989 | 208622 | 0.4178 | False | 0.0000 | 0.0000 |

## Tier 3 — snap-percentage proxy (production today)
`route_participation = offense_snap_pct`. `tprr` / `yprr` divide by `snap% × team_dropbacks`.
Always labeled `snap_proxy`. TE/RB pass-blocking is **not** excluded.

## Tier 4
If snaps and participation are both missing, route fields stay **null**. Never zero-filled.

## Highest-leverage unused ingest
Participation was already downloaded for coverage rates and discarded. Caching player-season dropback-on-field rates is the zero-cost fix. It is **not** true route-vs-block for TE/RB.

The next paid investment, if any, is charted true routes with as-of/PIT archives — not more coach flags.

