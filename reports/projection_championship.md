# Projection championship Monte Carlo

*Generated 2026-08-25 05:37 UTC · `projection_championship_2026.08.25_research` · scoring `dae0e05e986e5fe0`*

**Production stays unchanged.** This swaps only `e_ppg` / `e_ppg_z` on historical year boards.
P(elite), ADP, roster rules, candidate windows, and slot policy stay frozen.
V3 residuals are not a separate arm: no cohort cleared the residual gate, so V3 ≡ baseline.

**Verdict: `DO_NOT_MIX_INTO_DRAFTSCORE`.** baseline: year-block ΔP(title) vs production CI includes 0 or is negative. v2: year-block ΔP(title) vs production CI includes 0 or is negative.

## Protocol

8-team snake, 15 rounds, skill positions only. Playoff `bracket_w15_sf_w16_17`: SF weeks [15], championship weeks [16, 17]. Main opponents ADP-greedy, 400 weekly MC draws, seed 2026. Robustness opponents human / market / adversarial at 120 draws. Year-block bootstrap on season-mean P(title).

Arms:

- `production` — shipped `e_ppg` ridge (δ in DraftScore).
- `baseline` — shrunk prior PPG, production `e_ppg` fallback if no prior.
- `v2` — V2 ridge PPG, production fallback if missing.
- `adp` — ADP-greedy picker (not a points model).

## Overall (ADP-greedy opponents)

| Variant | P(title) | Δ vs ADP | 95% CI | Δ vs production | 95% CI | Starter EV | Mean reaches | Rosters ≠ prod |
|---|---:|---:|---|---:|---|---:|---:|---:|
| production | 0.119 | -0.005 | [-0.052, 0.047] | — | [—, —] | 116.0 | 0.53 | 0.00 |
| baseline | 0.135 | 0.010 | [-0.031, 0.061] | 0.016 | [-0.010, 0.043] | 117.1 | 0.49 | 0.87 |
| v2 | 0.124 | -0.001 | [-0.054, 0.060] | 0.005 | [-0.013, 0.020] | 116.6 | 0.54 | 0.71 |
| adp | 0.125 | 0.000 | [0.000, 0.000] | — | [—, —] | 116.6 | 0.00 | 1.00 |

## By slot vs ADP (year-block CI)

| Variant | Slot | P(title) | Δ vs ADP | 95% CI | Δ vs production | 95% CI | Reaches |
|---|---:|---:|---:|---|---:|---|---:|
| baseline | 1 | 0.203 | 0.066 | [-0.053, 0.173] | 0.007 | [-0.040, 0.069] | 0.20 |
| baseline | 2 | 0.185 | 0.084 | [-0.016, 0.184] | 0.052 | [-0.007, 0.126] | 0.20 |
| baseline | 3 | 0.181 | 0.084 | [-0.029, 0.187] | 0.051 | [-0.024, 0.134] | 0.13 |
| baseline | 4 | 0.112 | -0.043 | [-0.172, 0.048] | -0.002 | [-0.028, 0.033] | 0.13 |
| baseline | 5 | 0.122 | 0.057 | [-0.011, 0.135] | -0.002 | [-0.039, 0.032] | 0.13 |
| baseline | 6 | 0.095 | -0.032 | [-0.132, 0.062] | -0.003 | [-0.028, 0.020] | 0.93 |
| baseline | 7 | 0.081 | -0.044 | [-0.139, 0.046] | -0.005 | [-0.043, 0.026] | 1.07 |
| baseline | 8 | 0.101 | -0.088 | [-0.247, 0.046] | 0.027 | [0.001, 0.066] | 1.13 |
| production | 1 | 0.196 | 0.059 | [-0.056, 0.187] | — | [—, —] | 0.20 |
| production | 2 | 0.133 | 0.032 | [-0.037, 0.104] | — | [—, —] | 0.20 |
| production | 3 | 0.130 | 0.033 | [-0.082, 0.135] | — | [—, —] | 0.13 |
| production | 4 | 0.113 | -0.041 | [-0.158, 0.062] | — | [—, —] | 0.13 |
| production | 5 | 0.124 | 0.060 | [-0.008, 0.136] | — | [—, —] | 0.13 |
| production | 6 | 0.098 | -0.029 | [-0.130, 0.068] | — | [—, —] | 1.00 |
| production | 7 | 0.086 | -0.040 | [-0.164, 0.083] | — | [—, —] | 1.27 |
| production | 8 | 0.075 | -0.115 | [-0.256, 0.021] | — | [—, —] | 1.20 |
| v2 | 1 | 0.168 | 0.031 | [-0.111, 0.182] | -0.028 | [-0.081, 0.011] | 0.20 |
| v2 | 2 | 0.158 | 0.056 | [-0.042, 0.170] | 0.025 | [-0.024, 0.075] | 0.20 |
| v2 | 3 | 0.111 | 0.013 | [-0.097, 0.115] | -0.019 | [-0.040, 0.001] | 0.13 |
| v2 | 4 | 0.120 | -0.034 | [-0.151, 0.064] | 0.006 | [-0.014, 0.030] | 0.13 |
| v2 | 5 | 0.114 | 0.050 | [-0.012, 0.113] | -0.010 | [-0.033, 0.008] | 0.13 |
| v2 | 6 | 0.124 | -0.003 | [-0.121, 0.104] | 0.026 | [0.000, 0.054] | 1.07 |
| v2 | 7 | 0.105 | -0.021 | [-0.142, 0.100] | 0.019 | [0.003, 0.040] | 1.27 |
| v2 | 8 | 0.092 | -0.098 | [-0.231, 0.044] | 0.018 | [0.003, 0.040] | 1.20 |

## Opponent robustness

| Opponent | Variant | P(title) | Δ vs ADP | 95% CI | Δ vs production | 95% CI | Reaches |
|---|---|---:|---:|---|---:|---|---:|
| human | production | 0.117 | -0.003 | [-0.044, 0.042] | — | [—, —] | 0.52 |
| human | baseline | 0.117 | -0.003 | [-0.037, 0.035] | -0.000 | [-0.031, 0.026] | 0.44 |
| human | v2 | 0.105 | -0.015 | [-0.049, 0.020] | -0.012 | [-0.027, 0.000] | 0.52 |
| market | production | 0.120 | 0.027 | [-0.020, 0.072] | — | [—, —] | 0.52 |
| market | baseline | 0.115 | 0.022 | [-0.023, 0.074] | -0.005 | [-0.023, 0.015] | 0.46 |
| market | v2 | 0.117 | 0.025 | [-0.024, 0.083] | -0.002 | [-0.017, 0.015] | 0.52 |
| adversarial | production | 0.125 | -0.038 | [-0.125, 0.041] | — | [—, —] | 0.53 |
| adversarial | baseline | 0.123 | -0.040 | [-0.127, 0.035] | -0.002 | [-0.006, 0.002] | 0.45 |
| adversarial | v2 | 0.123 | -0.039 | [-0.124, 0.032] | -0.001 | [-0.007, 0.003] | 0.52 |

## Promotion rule (not met unless stated above)

A swapped `e_ppg` arm earns a *limited* DraftScore discussion only if:

1. Year-block ΔP(title) vs production has CI entirely above 0.
2. Mean reaches do not jump by more than 0.25 picks per team-season.
3. The edge is not unique to ADP-greedy opponents.

Failing MAE (V2 vs prior PPG) already blocks promotion. This file answers the remaining title question.

## What this is not

- Not a change to `projection_baseline_v3_2026.08.22_research` or `projection_v2_2026.08.22_research` production status.
- Not true-route TPRR/YPRR.
- Not V3 residual application (gates still closed).

Draft-day tool remains `ppr-engine pick`.

