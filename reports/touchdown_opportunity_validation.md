# Touchdown opportunity validation

**Date:** 2026-08-28  
**Tests:** `tests/foundations/test_touchdowns.py`

## Synthetic

Priors for target_season=2025 ignore 2025 rows. RB rush_td_per_carry matches 10/100 = 0.10. Manifest `changes_forecasts=false`.

## Cache priors (seasons < 2026)

| Position | n_player_weeks | rush_td_per_carry | rec_td_per_target | pass_td_per_attempt | rush_td_per_inside5 |
|---|---|---|---|---|---|
| QB | 9,875 | 0.0424 | 0.1118 (sparse) | 0.0442 | null (missingness_reason set) |
| RB | 23,449 | 0.0295 | 0.0274 | noisy | null |
| WR | 36,775 | 0.0332 | 0.0477 | noisy | null |
| TE | 18,404 | 0.0730 | 0.0547 | noisy | null |

QB rec_td_per_target and non-QB pass_td_per_attempt are sparse-denominator rates and must not be used as forecast writers.
