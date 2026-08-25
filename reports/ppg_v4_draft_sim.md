# PPG v4 draft scores and championship simulations

Research-only `ppg_v4_2026.08.25_research`. Scoring `dae0e05e986e5fe0`. Generated 2026-08-25T06:28:45.271709+00:00.
Production DraftScore / Spec A / slot policy / `ppr-engine pick` were **not** modified.

**Verdict:** PPG-MAE passed; title CI vs production includes 0 or is negative — keep production e_ppg

## Is the engine accurate? (walk-forward PPG, 2011–2025)

Veterans with prior PPG (n=6,534). Target = actual PPG when active.

| Model | MAE | vs prior |
|---|---:|---|
| prior PPG | 3.064 | — |
| v4 blend | 2.846 | better by 0.218 |
| production e_ppg | 3.263 | worse by 0.199 |

Year-block ΔMAE (v4 blend − prior): -0.219  95% CI [-0.268, -0.167].

That is **PPG accuracy**, not championship probability. Production e_ppg loses this test.

## Championship MC (swap e_ppg only)

8-team snake, playoff `bracket_w15_sf_w16_17`, 400 weekly draws, seed 2026, 2011–2025. Spec A and ADP frozen.

| Variant | P(title) | Δ vs production | 95% CI vs production | Slot 1 P(title) | Mean reaches |
|---|---:|---:|---|---:|---:|
| production | 0.1194 | — | — | 0.196 | 0.53 |
| baseline | 0.1351 | 0.0157 | [-0.010, 0.043] | 0.203 | 0.49 |
| v4 | 0.1309 | 0.0115 | [-0.013, 0.048] | 0.195 | 0.47 |
| adp | 0.1246 | — | — | — | 0.00 |

Slot 1 (the user's seat): production 19.6%, baseline 20.3%, v4 19.5%, ADP 13.7%. v4 vs production at slot 1 is −0.1pp, CI [−5.7, +8.2].

Opponent robustness (120 draws, mean P(title)): v4 is 11.9% human / 11.3% market / 12.2% adversarial vs production 11.7 / 12.0 / 12.5. No opponent model separates v4 from production.

If the v4 vs production CI includes 0, v4 is not a proven title upgrade even though it wins PPG MAE. v4 would rewrite 89% of historical pick lists.

## 2026 board — every player

n=218. `v4_ppg` is the blended component forecast. Season points = v4_ppg × existing `e_games`.

Largest cuts vs production `e_ppg` (v4 lower):

| ADP | Name | Pos | Prior PPG | Prod e_ppg | v4 PPG | Δ vs prod |
|---:|---|---|---:|---:|---:|---:|
| 159.1 | Fernando Mendoza | QB | — | 14.462 | 5.867 | -8.595 |
| 74.5 | Carnell Tate | WR | — | 8.122 | 3.013 | -5.109 |
| 107.3 | Jordyn Tyson | WR | — | 8.122 | 3.013 | -5.109 |
| 114.9 | Makai Lemon | WR | — | 8.122 | 3.013 | -5.109 |
| 121.8 | KC Concepcion | WR | — | 8.122 | 3.013 | -5.109 |
| 140.5 | Denzel Boston | WR | — | 8.122 | 3.013 | -5.109 |
| 144.4 | De'Zhaun Stribling | WR | — | 8.122 | 3.013 | -5.109 |
| 148.8 | Cyrus Allen | WR | — | 8.122 | 3.013 | -5.109 |

Largest boosts vs production `e_ppg` (v4 higher):

| ADP | Name | Pos | Prior PPG | Prod e_ppg | v4 PPG | Δ vs prod |
|---:|---|---|---:|---:|---:|---:|
| 17.5 | Derrick Henry | RB | 16.088 | 11.996 | 14.867 | 2.871 |
| 77.3 | Matthew Stafford | QB | 20.258 | 17.529 | 20.195 | 2.666 |
| 100.6 | Jared Goff | QB | 16.886 | 14.518 | 16.809 | 2.291 |
| 28.7 | Trey McBride | TE | 18.582 | 15.167 | 17.458 | 2.291 |
| 7.4 | Jonathan Taylor | RB | 21.194 | 17.044 | 19.182 | 2.138 |
| 107.8 | Matthew Golden | WR | 5.000 | 5.978 | 8.050 | 2.072 |
| 6.5 | Christian McCaffrey | RB | 24.506 | 20.655 | 22.429 | 1.774 |
| 92.7 | Trevor Lawrence | QB | 19.540 | 17.206 | 18.694 | 1.488 |

Unmatched 2026 names with no 2025 history (n=27, including Jeremiyah Love, Carnell Tate, Fernando Mendoza, plus injured 2025 absences such as Brandon Aiyuk / Tank Dell) fall back to a positional volume mean (~2.5 PPG RB, ~3.0 PPG WR, ~5.9 PPG QB). Those are not draft rankings; production `e_ppg` on the same rows is the positional ridge (~7.5 RB / 8.1 WR / 14.5 QB).

## Last year (2025) on this same draft list

Players on the 2026 board who also had a 2025 holdout forecast: n=191.
MAE v4=3.120, prior=3.193, prod e_ppg=2.718.

On this star-heavy list, production e_ppg was the tighter 2025 fit. The walk-forward v4 win is measured on all veterans since 2011, including many low-usage players who are not on a draft board.

Full table: `output/ppg_v4_board_2026.csv`. Championship: `output/ppg_v4_championship_summary.csv`.

Do not use these numbers in `ppr-engine pick` unless a later promotion explicitly says so.

