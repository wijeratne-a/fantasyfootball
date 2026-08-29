# Touchdown opportunity design

**Date:** 2026-08-28  
**Code:** `src/ppr_engine/foundations/touchdowns.py`  
**Status:** research-only. Does not change production forecasts.

## Target

Position-level TD / opportunity rates as priors for shrinkage. Fit **only on seasons `< Y`** for preseason of Y.

## Estimators

- rush_td_per_carry = sum(rushing_tds) / sum(carries)
- rec_td_per_target = sum(receiving_tds) / sum(targets)
- pass_td_per_attempt = sum(passing_tds) / sum(attempts)

Inside-5 TD rate is **not** estimated from `rushing_tds / inside5_carries` (that mixes TDs scored outside the 5). Field is null with `inside5_touchdowns_not_separated_in_player_weeks` until PBP-limited inside-5 TDs are wired.

Player-level empirical Bayes: `(tds + w * prior) / (opportunity + w)`, default w=20. Output labeled `research_only`.

## Non-goals

- Do not write `e_ppg` / `e_points`.
- Do not use uncalibrated P10/P90 as TD distributions.
- Do not treat ffopportunity `*_touchdown_exp` as a production feature (xFP already rejected as a predictive input).
