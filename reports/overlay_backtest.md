# Overlay backtest (as-of availability)

Time-valid test of live injury overlays. Spec A is frozen. Production DraftScore uses the overlay only if this gate passes.

## Experiment manifest

| Field | Value |
|---|---|
| `artifact` | overlay_backtest |
| `league_size` | 8 |
| `slots_evaluated` | [1] |
| `target_slot` | 1 |
| `seasons` | 2018–2025 (n=8) |
| `opponent_population` | adp_greedy |
| `draft_picker` | engine_shipped |
| `candidate_window_config` | r1-3:+8; r4-7:+12 mis>=0.15 p>=0.4; r8:+16; turn late slack from SLOT_PROFILES |
| `playoff_format` | bracket_w15_sf_w16_17 |
| `weekly_outcome_mode` | realized |
| `mc_draws` | None |
| `random_seed` | None |
| `replacement_ppg_source` | leave_one_year_hist |
| `metric_definition` | title_rate |
| `tested_variable` | injury_overlay_policy |
| `production` | False |


**Gate:** production=`False` policy=`off`

no overlay policy beat no-overlay without high harmful fades (official games_mae=4.135085691072982 vs none=4.13122033740164)

nflverse weekly reports have no August dates; 08-15/08-25/09-01 snapshots are usually empty. week1_close (last published week-1 report) is the informative time-valid test.

## week1_close pooled (2018–2025)

| Policy | Games MAE | Points MAE | Harmful fade rate | Useful fade rate | Engine starter EV | Engine title |
|---|---:|---:|---:|---:|---:|---:|
| none | 4.131 | 66.721 | 0.000 | 0.000 | 118.1 | 0.143 |
| official | 4.135 | 66.789 | 0.143 | 0.048 | 118.1 | 0.143 |
| high_confidence | 4.135 | 66.789 | 0.143 | 0.048 | 118.1 | 0.143 |
| full | 4.136 | 66.793 | 0.176 | 0.105 | 118.1 | 0.143 |

Harmful fade = discounted player who still played ≥12 games and finished elite. Useful fade = discounted player who played <8 games.

Full curated rumor rows are research-only unless this gate names `full`.

