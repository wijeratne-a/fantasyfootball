# Rookie Forecasting Methodology

Generated 2026-08-28 07:06 UTC. `2026-08-28 07:06 UTC`.

**Direct:** There is **no** validated college-to-NFL model. College box scores are not ingested. `BLK-college-rookie-production` stays blocked.

## Architecture

Separate store: `src/ppr_engine/rookie_features.py`. Lineage: `output/rookie_feature_lineage.csv`. 2026 board: `output/rookie_forecast_board.csv`.

Rookies are not scored against veteran `prior_ppg`. The incumbent is walk-forward **position × draft-round mean of historical first-year NFL season PPR**.

Historical incumbent MAE: n=1463 MAE=50.18 (draft-round join on historical first-year rows is incomplete; closer to a position mean until the crosswalk is denser).

## What is observed vs inferred for 2026

Observed when GSIS matches: draft round/overall, NFL team, ADP. Inferred: role scenarios are **unweighted labels** (conservative / central / opportunity) with no post-Week-1 leakage. Missing: college market shares, competition adjustment, official 2026 depth-chart role.

Unmatched ADP names remain incomplete. Do not treat a positional fallback on the live ridge board as a player-specific forecast.

## Gate

A future college model must beat this draft-capital incumbent by position and draft-capital tier with CIs, remain walk-forward by class, and stay research-only until that gate. Neural nets are out of scope.
