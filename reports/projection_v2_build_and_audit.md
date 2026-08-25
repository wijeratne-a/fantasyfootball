# Projection V2 build and audit

*Generated 2026-08-22 03:16 UTC · model `projection_v2_2026.08.22_research` · scoring `dae0e05e986e5fe0`*

**Executive verdict: research-only. Do not promote.** The shipped research points board is now `projection-baseline` (shrunk prior PPG × e_games). See `reports/projection_baseline_and_v3.md`.

Projection V2 is a **parallel research layer**. It does not replace Spec A `p_model`,
production `e_ppg`, DraftScore, slot policy, or the live overlay gate.

## Targets and scoring

Target: `E[SeasonPPR] = E[PPG | active] × E[GamesActive]` using the configured full-PPR function.

- Spec: `ppr_8team_v1` · hash `dae0e05e986e5fe0`
- Pass TD 4.0, rec 1.0, rush/rec TD 6.0/6.0
- DST/K are not on the preseason skill board (stream weekly).

## Walk-forward player forecast (2011–2025, leave-one-year)

| Model | n | Season PPR MAE | RMSE | Bias | Spearman | PPG MAE | Games MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| v2 | 8872 | 49.42 | 64.47 | 2.78 | 0.57 | 3.69 | 4.10 |
| prod_e_ppg | 8872 | 49.71 | 64.61 | 2.86 | 0.57 | 3.74 | 4.10 |
| prior_x_egames | 6534 | 45.05 | 63.01 | -5.76 | 0.70 | — | — |
| prior_points | 6534 | 46.44 | 66.37 | 5.78 | 0.70 | — | — |
| adp_empirical | 8872 | 104.14 | 117.58 | 82.31 | 0.09 | — | — |
| pos_mean | 8872 | 66.58 | 83.13 | -0.13 | 0.12 | — | — |
| age_mean | 8872 | 65.58 | 82.44 | 0.17 | 0.19 | — | — |

By position (V2 vs production e_ppg MAE):

| Pos | V2 MAE | Prod e_ppg MAE | ADP MAE | V2 Spearman |
|---|---:|---:|---:|---:|
| QB | 72.71 | 73.22 | 141.95 | 0.60 |
| RB | 49.60 | 49.79 | 93.57 | 0.55 |
| WR | 49.37 | 49.85 | 102.88 | 0.59 |
| TE | 35.20 | 35.14 | 97.65 | 0.57 |

OOS 10–90 interval coverage: **0.800** (target ~0.80).

## Live data sources

| Source | Recommended use | Why |
|---|---|---|
| nflverse injuries (historical) | research | Weekly reports → injury_out_weeks. Current-year feed incomplete. |
| data/injury_overrides.csv | annotation_only | Manual, timestamped. Failed overlay gate. Not a DraftScore input. |
| snap_counts → route_participation | proxy_only | Not true routes. Named as proxy in V2 features. |
| coach_flags / new_hc / new_oc / new_qb | tested_as_flags | Binary continuity flags, not coach-tendency shrinkage. |
| schedules / dvp_by_defense / upcoming_sos | research | Not used as a dominant season-points feature in V2. |
| ol_upgrade_proxy | weak_proxy | No pass-block/run-block win rates. Do not treat as OL rank. |
| vacated_volume | research | Vacated shares are not reconciled team budgets in production. |
| FFC ADP snapshots | production_cost | Used for cost/availability and ADP baseline, not the raw V2 target. |

Official PUP/IR/out/suspension are **manual-review / BLOCKED at pick time**, not V2 haircuts.
A point-in-time injury overlay backtest is still required before availability features go live.

## Context features — observed role

- Coaching: binary `new_hc` / `new_oc` / `new_qb` only. No coach-history shrinkage table.
- Routes: **snap proxies**. Not combined with charted routes.
- OL/DL: `ol_upgrade_proxy` only. No win-rate grades.
- Schedule / coverage: reserved for weekly sim; not a season-points driver here.
- Transactions: vacated shares exist; team budgets are a reconciliation check, not a volume model.

## Draft / championship comparison

Paired **slot-1 snake vs ADP-greedy others**, scored as realized season-PPR sum of the 15 picks,
is **not** a title test. Full Monte Carlo (swap only `e_ppg`, 2011–2025, 400 draws) is in
`reports/projection_championship.md`.

| Picker | Mean realized season-PPR (slot 1) | MC P(title) overall | Slot-1 MC P(title) |
|---|---:|---:|---:|
| adp | 2739.9 | 12.5% | 13.7% |
| prod_e_ppg | 3262.9 | 11.9% | 19.6% |
| baseline prior PPG | — | 13.5% | 20.3% |
| v2 | 3306.5 | 12.4% | 16.8% |

V2's extra realized points do not raise title probability. At slot 1 V2 is the worst engine arm.
Year-block CIs vs production include 0. **Do not promote.**

## Current-year raw expected-PPR (top 15)

| Rank | Player | Pos | ADP | E[PPG] | E[G] | E[PPR] | P10 | P90 | Conf |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | Josh Allen | QB | 33.5 | 16.49 | 11.80 | 194.5 | 103.6 | 320.6 | high |
| 2 | Matthew Stafford | QB | 77.3 | 15.84 | 12.11 | 191.9 | 101.0 | 317.9 | high |
| 3 | Puka Nacua | WR | 3.1 | 16.92 | 11.00 | 186.1 | 119.7 | 270.3 | high |
| 4 | Jalen Hurts | QB | 80.5 | 15.69 | 11.80 | 185.1 | 94.2 | 311.2 | high |
| 5 | Jared Goff | QB | 100.6 | 15.19 | 12.11 | 183.9 | 93.0 | 310.0 | high |
| 6 | Justin Herbert | QB | 106.2 | 15.57 | 11.80 | 183.7 | 92.7 | 309.7 | high |
| 7 | Drake Maye | QB | 51.6 | 15.47 | 11.86 | 183.5 | 92.6 | 309.6 | high |
| 8 | Bo Nix | QB | 114.0 | 15.34 | 11.86 | 182.0 | 91.1 | 308.1 | high |
| 9 | Trevor Lawrence | QB | 92.7 | 15.31 | 11.80 | 180.6 | 89.7 | 306.7 | high |
| 10 | Caleb Williams | QB | 88.9 | 15.13 | 11.86 | 179.5 | 88.6 | 305.6 | high |
| 11 | Dak Prescott | QB | 65.5 | 14.78 | 12.11 | 179.0 | 88.1 | 305.0 | high |
| 12 | Aaron Rodgers | QB | 167.8 | 14.59 | 12.11 | 176.7 | 85.8 | 302.7 | high |
| 13 | Baker Mayfield | QB | 129.8 | 14.95 | 11.80 | 176.3 | 85.4 | 302.4 | high |
| 14 | Patrick Mahomes | QB | 101.3 | 16.55 | 10.28 | 170.2 | 79.2 | 296.2 | high |
| 15 | Sam Darnold | QB | 141.8 | 14.18 | 11.80 | 167.3 | 76.4 | 293.4 | high |

Raw `E[Season PPR]` ranks QBs first because they accumulate more seasonal points. That is **not** a draft order. Use `starter_value` (VORP vs replacement) for lineup value. Top starter-value names: Puka Nacua, CMC, Trey McBride, JSN, Jonathan Taylor.

`prior_ppg × e_games` beats both V2 and production `e_ppg` on season-PPR MAE among veterans with a prior (n=6,534, MAE 45.05 vs V2 49.42). V2’s extra flags did not buy a meaningful forecast win.

## Promotion decision

Verdict remains **research-only**.

- Production queue / `ppr-engine pick` stays the draft-day path.
- Use the V2 raw-points board as a **research view** of who the points model likes.
- Do not override slot policy, reach windows, or official PUP/out blocks with V2 totals.

## Rollback

Delete `output/projection_v2_*.csv` and `reports/projection_v2_build_and_audit.md`.
Production files are untouched. No `overlay_gate` or `slot_policy` change.

## Limitations

1. No true-route ingest; TPRR/YPRR remain snap-derived.
2. No draft-weekend historical injury archive for official-only PIT overlays.
3. No coach-tendency shrinkage or OL pass/run split grades.
4. Intervals are residual quantiles, not a full hierarchical Bayesian model.
5. Championship evidence is a realized-points snake proxy, not MC titles vs human/adversarial fields.

