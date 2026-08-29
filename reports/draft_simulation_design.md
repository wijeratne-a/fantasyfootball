# Draft simulation design

**Date:** 2026-08-28  
**Code:** `src/ppr_engine/foundations/simulations.py`  
**Config:** `config/league_6team_26round_2qb.yaml`

## Product boundary

This engine is **not** `ppr-engine draft-live` / `six_team_draft.py`. It does not import that module, `pick_dispatch`, or `draft_score`.

## League

- 6 teams, 26 rounds  
- Starters: 2QB 3RB 3WR 2TE 3FLEX 2K 1DEF (sum **16**)  
- Brief requested 14 bench (26−12). Listed slots win: remaining picks = **10** (`effective_bench`)  
- Scoring lock id `ppr_8team_v1` / hash `dae0e05e986e5fe0` is a **documentation fact** (lock named for the original 8-team product). Hash is not changed. `LEAGUE_TEAMS` remains 8.

## Authorization

Recommended strategy requires `forecast_identity=prior_ppg_x_bins`. `ridge_x_bins` / `legacy` / `legacy_unverified` are rejected. Mode `simulation_fixture_only` may run synthetic pools but labels strategy not-authorized when identity is rejected or ADP is stale.

## ADP / FSE / intervals

- ADP age > 72h: block recommended strategy; fixture mode continues with a stale label.  
- FSE numeric columns stripped; labels display-only.  
- Uncalibrated P10/P90 are **never** sampled as outcome distributions. Ranking uses `fixture_value` / authorized point estimates.

## Mechanics

Snake draft; Monte Carlo with seed; opponent policies:

1. `adp_with_roster_need`  
2. `value_with_roster_need`  
3. `mixed_field`  
4. `historical_replay_fixture`

Lineup optimizer fills listed starter slots then FLEX from leftover RB/WR/TE using point estimates. Latency via `perf_counter`.
