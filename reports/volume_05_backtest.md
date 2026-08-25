# Volume 5 — Fifteen-year walk-forward backtest

*Generated 2026-08-17 03:22 UTC · window 2011–2025 · holdouts 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025*

## Verdict: **VALIDATED — IMPROVED**

The P(elite) + next-man + short-sample fixes beat the old checklist and/or ADP. P(elite) ERA top-N 46.3% vs role-only A 54.8% vs ADP 65.2%; same-K ERA 54.4% vs A 69.7%; Brier ERA 0.1486 vs A 0.1284 vs 5/5 0.1816 (lower is better); QB top-N ERA 50.6% vs A 55.6% Brier ERA 0.2295 vs A 0.1943; WR top-N ERA 41.9% vs A 54.2%; winning spec A.

Walk-forward on 2011–2025: spec ERA (within-season volume z-scores + lagged league single-high rate + scheme×role) vs spec A vs ADP. Single-high calendar era 2013–2018; two-high 2019–2023.

## Did the upgrades improve accuracy?

- Improved vs old checklist: **yes**
- Spec ERA beats role-only A (Brier and/or same-K): **no** — ship spec `A`
- QB improved (top-N and Brier): **no**
- WR ranking improved: **no**
- Brier (lower better): ERA `0.1486` vs A `0.1284` vs 5/5 `0.1816` vs ADP `0.1521`
- Same-K precision: ERA `54.4% prec / 23.1% rec (249/458 flags, 1080 elites)` vs A `69.7% prec / 29.5% rec (319/458 flags, 1080 elites)`
- Log-loss P(elite): `0.4677`

## Method

Walk-forward over 2011–2025 (15 outcome years). Train on every earlier season in the 2010–2025 matrix; score year T with T-1 features only. Spec ERA z-scores volume within season×position (16 vs 17 games, passing boom) and adds lagged league single-high rate (NGS coverage 2016+; calendar prior before that) plus scheme×role interactions (deep WR vs single-high, receiving RB / rushing QB vs two-high). Spec A is role + next-man without era adjustment. Elite = top-12 QB/TE or top-24 RB/WR by PPG, min 8 games.

- **5/5** means every fitted rule hit (or all N rules if the fold fit fewer than 5).
- **P(elite) top-N** takes the same count as ADP (top-12 QB/TE, top-24 RB/WR) by model probability.
- **P(elite) @ 5/5 count** takes as many names as the checklist flagged, but the highest P(elite).
- **ADP baseline** is the published 8-team PPR ADP top-12 (QB/TE) or top-24 (RB/WR) that year.
- **Sleeper** is now ADP > 80, P(elite) ≥ 0.4, and prior games ≥ 12.
- **Late unproven** is the old stamp (ADP > 80 and ≥4/5) that did not clear the new sleeper bar.
- Scoring uses year T−1 features only. Same-season target share is not allowed.

## Pooled 2011–2025 — ranking (same K as ADP)

| Slice | P(elite) top-N | 5/5 | ADP top-12/24 |
|---|---|---|---|
| Overall | 46.3% prec / 46.3% rec (500/1080 flags, 1080 elites) | 69.9% prec / 29.6% rec (320/458 flags, 1080 elites) | 65.2% prec / 65.0% rec (702/1076 flags, 1080 elites) |
| QB | 50.6% prec / 50.6% rec (91/180 flags, 180 elites) | 78.6% prec / 6.1% rec (11/14 flags, 180 elites) | 63.3% prec / 63.3% rec (114/180 flags, 180 elites) |
| RB | 53.6% prec / 53.6% rec (193/360 flags, 360 elites) | 76.0% prec / 32.5% rec (117/154 flags, 360 elites) | 67.5% prec / 67.5% rec (243/360 flags, 360 elites) |
| WR | 41.9% prec / 41.9% rec (151/360 flags, 360 elites) | 63.5% prec / 36.7% rec (132/208 flags, 360 elites) | 64.4% prec / 64.4% rec (232/360 flags, 360 elites) |
| TE | 36.1% prec / 36.1% rec (65/180 flags, 180 elites) | 73.2% prec / 33.3% rec (60/82 flags, 180 elites) | 64.2% prec / 62.8% rec (113/176 flags, 180 elites) |

## Pooled — same flag count as 5/5

| Slice | P(elite) @ 5/5 count | 5/5 | ≥4/5 | New sleeper | Late unproven (old stamp) |
|---|---|---|---|---|---|
| Overall | 54.4% prec / 23.1% rec (249/458 flags, 1080 elites) | 69.9% prec / 29.6% rec (320/458 flags, 1080 elites) | 60.9% prec / 39.7% rec (429/704 flags, 1080 elites) | 30.7% prec / 4.0% rec (43/140 flags, 1080 elites) | 24.0% prec / 2.2% rec (24/100 flags, 1080 elites) |
| QB | 64.3% prec / 5.0% rec (9/14 flags, 180 elites) | 78.6% prec / 6.1% rec (11/14 flags, 180 elites) | 55.6% prec / 16.7% rec (30/54 flags, 180 elites) | 31.7% prec / 7.2% rec (13/41 flags, 180 elites) | 9.1% prec / 0.6% rec (1/11 flags, 180 elites) |
| RB | 69.5% prec / 29.7% rec (107/154 flags, 360 elites) | 76.0% prec / 32.5% rec (117/154 flags, 360 elites) | 64.9% prec / 43.6% rec (157/242 flags, 360 elites) | 25.0% prec / 2.8% rec (10/40 flags, 360 elites) | 30.4% prec / 1.9% rec (7/23 flags, 360 elites) |
| WR | 45.7% prec / 26.4% rec (95/208 flags, 360 elites) | 63.5% prec / 36.7% rec (132/208 flags, 360 elites) | 58.2% prec / 45.6% rec (164/282 flags, 360 elites) | 27.8% prec / 1.4% rec (5/18 flags, 360 elites) | 12.9% prec / 1.1% rec (4/31 flags, 360 elites) |
| TE | 46.3% prec / 21.1% rec (38/82 flags, 180 elites) | 73.2% prec / 33.3% rec (60/82 flags, 180 elites) | 61.9% prec / 43.3% rec (78/126 flags, 180 elites) | 36.6% prec / 8.3% rec (15/41 flags, 180 elites) | 34.3% prec / 6.7% rec (12/35 flags, 180 elites) |

## By scheme era

Single-high calendar years 2013–2018 (Cover-3 peak). Two-high 2019–2023 (Fangio / quarters). Mixed = the rest, including 2024–2025.

| Era | P(elite) top-N | A top-N | ADP | Brier ERA | Brier A |
|---|---|---|---|---|---|
| Single-high | 52.1% prec / 52.1% rec (225/432 flags, 432 elites) | 55.1% prec / 55.1% rec (238/432 flags, 432 elites) | 62.0% prec / 62.0% rec (268/432 flags, 432 elites) | 0.1418 | 0.1328 |
| Two-high | 43.6% prec / 43.6% rec (157/360 flags, 360 elites) | 59.2% prec / 59.2% rec (213/360 flags, 360 elites) | 69.4% prec / 69.4% rec (250/360 flags, 360 elites) | 0.1474 | 0.1174 |
| Mixed | 41.0% prec / 41.0% rec (118/288 flags, 288 elites) | 49.0% prec / 49.0% rec (141/288 flags, 288 elites) | 64.8% prec / 63.9% rec (184/284 flags, 288 elites) | 0.1602 | 0.136 |

## By holdout year

### 2011 (trained on 2010)

Train eligible n=321; holdout eligible n=324; blueprint min complete-cases = 12.

| Slice | P(elite) top-N | 5/5 | ADP top-12/24 |
|---|---|---|---|
| Overall | 34.7% prec / 34.7% rec (25/72 flags, 72 elites) | 100.0% prec / 1.4% rec (1/1 flags, 72 elites) | 68.1% prec / 68.1% rec (49/72 flags, 72 elites) |
| QB | 33.3% prec / 33.3% rec (4/12 flags, 12 elites) | — prec / 0.0% rec (0/0 flags, 12 elites) | 75.0% prec / 75.0% rec (9/12 flags, 12 elites) |
| RB | 37.5% prec / 37.5% rec (9/24 flags, 24 elites) | 100.0% prec / 4.2% rec (1/1 flags, 24 elites) | 66.7% prec / 66.7% rec (16/24 flags, 24 elites) |
| WR | 33.3% prec / 33.3% rec (8/24 flags, 24 elites) | — prec / 0.0% rec (0/0 flags, 24 elites) | 66.7% prec / 66.7% rec (16/24 flags, 24 elites) |
| TE | 33.3% prec / 33.3% rec (4/12 flags, 12 elites) | — prec / 0.0% rec (0/0 flags, 12 elites) | 66.7% prec / 66.7% rec (8/12 flags, 12 elites) |

Rules this fold:

- **QB:** Career year ≥ 7.0; Draft overall pick ≤ 17.0; Career year 2 or 3 (flag); Acquired via trade this offseason (flag); Thin WR room (≤1 WR at 15%+ targets) (flag)
- **RB:** Career year 2 or 3 (flag); Draft overall pick ≤ 37.0; Career year ≤ 3.0; Thin WR room (≤1 WR at 15%+ targets) (flag)
- **WR:** Draft overall pick ≤ 39.5; Career year 2 or 3 (flag); Thin WR room (≤1 WR at 15%+ targets) (flag); Career year ≥ 4.0
- **TE:** Draft overall pick ≤ 30.0; Acquired via trade this offseason (flag); Thin WR room (≤1 WR at 15%+ targets) (flag); Career year ≥ 4.4; Career year 2 or 3 (flag)

### 2012 (trained on 2010, 2011)

Train eligible n=645; holdout eligible n=336; blueprint min complete-cases = 20.

| Slice | P(elite) top-N | 5/5 | ADP top-12/24 |
|---|---|---|---|
| Overall | 55.6% prec / 55.6% rec (40/72 flags, 72 elites) | 65.5% prec / 26.4% rec (19/29 flags, 72 elites) | 63.2% prec / 59.7% rec (43/68 flags, 72 elites) |
| QB | 58.3% prec / 58.3% rec (7/12 flags, 12 elites) | 100.0% prec / 25.0% rec (3/3 flags, 12 elites) | 66.7% prec / 66.7% rec (8/12 flags, 12 elites) |
| RB | 58.3% prec / 58.3% rec (14/24 flags, 24 elites) | 87.5% prec / 29.2% rec (7/8 flags, 24 elites) | 62.5% prec / 62.5% rec (15/24 flags, 24 elites) |
| WR | 58.3% prec / 58.3% rec (14/24 flags, 24 elites) | 45.5% prec / 20.8% rec (5/11 flags, 24 elites) | 58.3% prec / 58.3% rec (14/24 flags, 24 elites) |
| TE | 41.7% prec / 41.7% rec (5/12 flags, 12 elites) | 57.1% prec / 33.3% rec (4/7 flags, 12 elites) | 75.0% prec / 50.0% rec (6/8 flags, 12 elites) |

Rules this fold:

- **QB:** Prior-year rushing yards ≥ 38.0; Prior-year team pass EPA ≥ 0.1248; Starter QB prior-year pass EPA ≥ 0.1248; Prior-year xFP/G ≥ 16.3331; Prior-year team pace ≥ 66.125
- **RB:** Prior-year target share ≥ 0.0627; Prior-year inside-5 carry share ≥ 0.4492; Prior-year backfield touch share ≥ 0.2512; Prior-year xFP/G ≥ 12.6198; Prior-year carries ≥ 198.6
- **WR:** Prior-year xFP/G ≥ 13.135; Prior-year routes/targets per dropback ≥ 0.1753; Prior-year target share ≥ 0.2088; Prior-year air yards share ≥ 0.2932; Prior-year backfield touch share ≥ 0.1299
- **TE:** Prior-year RZ20 targets ≥ 12.4; Prior-year RZ10 targets ≥ 7.4; Prior-year RZ5 targets ≥ 4.0; Prior-year xFP/G ≥ 9.715; Prior-year receptions ≥ 43.2

### 2013 (trained on 2010, 2011, 2012)

Train eligible n=981; holdout eligible n=316; blueprint min complete-cases = 20.

| Slice | P(elite) top-N | 5/5 | ADP top-12/24 |
|---|---|---|---|
| Overall | 55.6% prec / 55.6% rec (40/72 flags, 72 elites) | 65.5% prec / 26.4% rec (19/29 flags, 72 elites) | 65.3% prec / 65.3% rec (47/72 flags, 72 elites) |
| QB | 58.3% prec / 58.3% rec (7/12 flags, 12 elites) | 50.0% prec / 8.3% rec (1/2 flags, 12 elites) | 58.3% prec / 58.3% rec (7/12 flags, 12 elites) |
| RB | 58.3% prec / 58.3% rec (14/24 flags, 24 elites) | 75.0% prec / 25.0% rec (6/8 flags, 24 elites) | 62.5% prec / 62.5% rec (15/24 flags, 24 elites) |
| WR | 58.3% prec / 58.3% rec (14/24 flags, 24 elites) | 71.4% prec / 41.7% rec (10/14 flags, 24 elites) | 70.8% prec / 70.8% rec (17/24 flags, 24 elites) |
| TE | 41.7% prec / 41.7% rec (5/12 flags, 12 elites) | 40.0% prec / 16.7% rec (2/5 flags, 12 elites) | 66.7% prec / 66.7% rec (8/12 flags, 12 elites) |

Rules this fold:

- **QB:** Prior-year rushing yards ≥ 70.0; Starter QB prior-year pass EPA ≥ 0.1259; Prior-year xFP/G ≥ 17.3276; Prior-year team pass EPA ≥ 0.1259; Prior-year team PROE ≥ 1.2195
- **RB:** Prior-year backfield touch share ≥ 0.2356; Prior-year carries ≥ 191.8; Prior-year rushing yards ≥ 803.2; Prior-year xFP/G ≥ 12.876; Prior-year target share ≥ 0.0664
- **WR:** Prior-year target share ≥ 0.203; Prior-year xFP/G ≥ 13.1265; Prior-year receptions ≥ 61.8; Prior-year RZ20 targets ≥ 12.6; Prior-year routes/targets per dropback ≥ 0.1736
- **TE:** Prior-year RZ5 targets ≥ 3.2; Prior-year RZ10 targets ≥ 7.0; Prior-year RZ20 targets ≥ 12.0; Prior-year xFP/G ≥ 9.5781; Prior-year receptions ≥ 46.0

### 2014 (trained on 2010, 2011, 2012, 2013)

Train eligible n=1297; holdout eligible n=327; blueprint min complete-cases = 20.

| Slice | P(elite) top-N | 5/5 | ADP top-12/24 |
|---|---|---|---|
| Overall | 55.6% prec / 55.6% rec (40/72 flags, 72 elites) | 69.2% prec / 37.5% rec (27/39 flags, 72 elites) | 56.9% prec / 56.9% rec (41/72 flags, 72 elites) |
| QB | 58.3% prec / 58.3% rec (7/12 flags, 12 elites) | 100.0% prec / 8.3% rec (1/1 flags, 12 elites) | 66.7% prec / 66.7% rec (8/12 flags, 12 elites) |
| RB | 54.2% prec / 54.2% rec (13/24 flags, 24 elites) | 80.0% prec / 33.3% rec (8/10 flags, 24 elites) | 58.3% prec / 58.3% rec (14/24 flags, 24 elites) |
| WR | 54.2% prec / 54.2% rec (13/24 flags, 24 elites) | 60.0% prec / 50.0% rec (12/20 flags, 24 elites) | 54.2% prec / 54.2% rec (13/24 flags, 24 elites) |
| TE | 58.3% prec / 58.3% rec (7/12 flags, 12 elites) | 75.0% prec / 50.0% rec (6/8 flags, 12 elites) | 50.0% prec / 50.0% rec (6/12 flags, 12 elites) |

Rules this fold:

- **QB:** Prior-year rushing yards ≥ 62.8; Prior-year xFP/G ≥ 17.6251; Prior-year team PROE ≥ 1.5751; Starter QB prior-year pass EPA ≥ 0.1108; Prior-year team pace ≥ 66.075
- **RB:** Prior-year rushing yards ≥ 748.6; Prior-year backfield touch share ≥ 0.2206; Prior-year carries ≥ 182.8; Prior-year xFP/G ≥ 12.7962; Prior-year target share ≥ 0.0751
- **WR:** Prior-year target share ≥ 0.2; Prior-year xFP/G ≥ 13.568; Prior-year receptions ≥ 63.8; Prior-year targets ≥ 105.6; Prior-year RZ20 targets ≥ 11.8
- **TE:** Prior-year xFP/G ≥ 9.6143; Prior-year receptions ≥ 45.8; Prior-year air yards share ≥ 0.1397; Prior-year targets ≥ 75.8; Prior-year RZ20 targets ≥ 12.0

### 2015 (trained on 2010, 2011, 2012, 2013, 2014)

Train eligible n=1624; holdout eligible n=330; blueprint min complete-cases = 20.

| Slice | P(elite) top-N | 5/5 | ADP top-12/24 |
|---|---|---|---|
| Overall | 52.8% prec / 52.8% rec (38/72 flags, 72 elites) | 64.3% prec / 25.0% rec (18/28 flags, 72 elites) | 61.1% prec / 61.1% rec (44/72 flags, 72 elites) |
| QB | 58.3% prec / 58.3% rec (7/12 flags, 12 elites) | 100.0% prec / 8.3% rec (1/1 flags, 12 elites) | 50.0% prec / 50.0% rec (6/12 flags, 12 elites) |
| RB | 45.8% prec / 45.8% rec (11/24 flags, 24 elites) | 66.7% prec / 16.7% rec (4/6 flags, 24 elites) | 62.5% prec / 62.5% rec (15/24 flags, 24 elites) |
| WR | 62.5% prec / 62.5% rec (15/24 flags, 24 elites) | 66.7% prec / 50.0% rec (12/18 flags, 24 elites) | 66.7% prec / 66.7% rec (16/24 flags, 24 elites) |
| TE | 41.7% prec / 41.7% rec (5/12 flags, 12 elites) | 33.3% prec / 8.3% rec (1/3 flags, 12 elites) | 58.3% prec / 58.3% rec (7/12 flags, 12 elites) |

Rules this fold:

- **QB:** Prior-year rushing yards ≥ 61.0; Prior-year xFP/G ≥ 18.1975; Prior-year team PROE ≥ 2.2126; Prior-year route/snap participation ≥ 0.9863; Prior-year offense snap % ≥ 0.9863
- **RB:** Prior-year target share ≥ 0.0749; Prior-year rushing yards ≥ 707.4; Prior-year xFP/G ≥ 12.8293; Prior-year carries ≥ 170.2; Prior-year backfield touch share ≥ 0.2236
- **WR:** Prior-year xFP/G ≥ 13.7126; Prior-year receptions ≥ 65.0; Prior-year targets ≥ 109.0; Prior-year routes/targets per dropback ≥ 0.1741; Prior-year target share ≥ 0.2026
- **TE:** Prior-year xFP/G ≥ 10.0191; Prior-year receptions ≥ 51.2; Prior-year route/snap participation ≥ 0.83; Prior-year RZ20 targets ≥ 12.2; Prior-year offense snap % ≥ 0.83

### 2016 (trained on 2010, 2011, 2012, 2013, 2014, 2015)

Train eligible n=1954; holdout eligible n=322; blueprint min complete-cases = 20.

| Slice | P(elite) top-N | 5/5 | ADP top-12/24 |
|---|---|---|---|
| Overall | 56.9% prec / 56.9% rec (41/72 flags, 72 elites) | 74.2% prec / 31.9% rec (23/31 flags, 72 elites) | 58.3% prec / 58.3% rec (42/72 flags, 72 elites) |
| QB | 41.7% prec / 41.7% rec (5/12 flags, 12 elites) | — prec / 0.0% rec (0/0 flags, 12 elites) | 50.0% prec / 50.0% rec (6/12 flags, 12 elites) |
| RB | 62.5% prec / 62.5% rec (15/24 flags, 24 elites) | 77.8% prec / 29.2% rec (7/9 flags, 24 elites) | 66.7% prec / 66.7% rec (16/24 flags, 24 elites) |
| WR | 58.3% prec / 58.3% rec (14/24 flags, 24 elites) | 68.8% prec / 45.8% rec (11/16 flags, 24 elites) | 54.2% prec / 54.2% rec (13/24 flags, 24 elites) |
| TE | 58.3% prec / 58.3% rec (7/12 flags, 12 elites) | 83.3% prec / 41.7% rec (5/6 flags, 12 elites) | 58.3% prec / 58.3% rec (7/12 flags, 12 elites) |

Rules this fold:

- **QB:** Prior-year rushing yards ≥ 59.2; Prior-year routes/targets per dropback ≤ 0.0014; Prior-year xFP/G ≥ 18.1525; Prior-year team PROE ≥ 1.6062; Prior-year target share ≤ 0.0018
- **RB:** Prior-year target share ≥ 0.0627; Prior-year xFP/G ≥ 12.4053; Prior-year rushing yards ≥ 676.0; Prior-year backfield touch share ≥ 0.2186; Prior-year carries ≥ 164.4
- **WR:** Prior-year target share ≥ 0.2085; Prior-year receptions ≥ 66.0; Prior-year xFP/G ≥ 13.646; Prior-year targets ≥ 110.0; Prior-year routes/targets per dropback ≥ 0.1744
- **TE:** Prior-year route/snap participation ≥ 0.7215; Prior-year YPRR (proxy) ≥ 1.2906; Prior-year TPRR (proxy) ≥ 0.1757; Prior-year xFP/G ≥ 9.8387; Prior-year receptions ≥ 52.0

### 2017 (trained on 2010, 2011, 2012, 2013, 2014, 2015, 2016)

Train eligible n=2276; holdout eligible n=326; blueprint min complete-cases = 20.

| Slice | P(elite) top-N | 5/5 | ADP top-12/24 |
|---|---|---|---|
| Overall | 56.9% prec / 56.9% rec (41/72 flags, 72 elites) | 75.8% prec / 34.7% rec (25/33 flags, 72 elites) | 65.3% prec / 65.3% rec (47/72 flags, 72 elites) |
| QB | 75.0% prec / 75.0% rec (9/12 flags, 12 elites) | — prec / 0.0% rec (0/0 flags, 12 elites) | 66.7% prec / 66.7% rec (8/12 flags, 12 elites) |
| RB | 58.3% prec / 58.3% rec (14/24 flags, 24 elites) | 80.0% prec / 50.0% rec (12/15 flags, 24 elites) | 62.5% prec / 62.5% rec (15/24 flags, 24 elites) |
| WR | 54.2% prec / 54.2% rec (13/24 flags, 24 elites) | 64.3% prec / 37.5% rec (9/14 flags, 24 elites) | 62.5% prec / 62.5% rec (15/24 flags, 24 elites) |
| TE | 41.7% prec / 41.7% rec (5/12 flags, 12 elites) | 100.0% prec / 33.3% rec (4/4 flags, 12 elites) | 75.0% prec / 75.0% rec (9/12 flags, 12 elites) |

Rules this fold:

- **QB:** Prior-year rushing yards ≥ 60.6; Prior-year routes/targets per dropback ≤ 0.0014; Prior-year YAC/rec ≥ 2.0; Prior-year xFP/G ≥ 17.8433; Prior-year team PROE ≥ 1.6562
- **RB:** Prior-year target share ≥ 0.0623; Prior-year xFP/G ≥ 11.855; Prior-year backfield touch share ≥ 0.2125; Prior-year rushing yards ≥ 675.0; Prior-year carries ≥ 164.0
- **WR:** Prior-year target share ≥ 0.2083; Prior-year receptions ≥ 66.8; Prior-year xFP/G ≥ 13.7049; Prior-year targets ≥ 111.6; Prior-year routes/targets per dropback ≥ 0.1743
- **TE:** Prior-year route/snap participation ≥ 0.722; Prior-year TPRR (proxy) ≥ 0.1694; Prior-year receptions ≥ 52.0; Prior-year YPRR (proxy) ≥ 1.2788; Prior-year xFP/G ≥ 10.0991

### 2018 (trained on 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017)

Train eligible n=2602; holdout eligible n=319; blueprint min complete-cases = 20.

| Slice | P(elite) top-N | 5/5 | ADP top-12/24 |
|---|---|---|---|
| Overall | 34.7% prec / 34.7% rec (25/72 flags, 72 elites) | 77.3% prec / 23.6% rec (17/22 flags, 72 elites) | 65.3% prec / 65.3% rec (47/72 flags, 72 elites) |
| QB | 25.0% prec / 25.0% rec (3/12 flags, 12 elites) | — prec / 0.0% rec (0/0 flags, 12 elites) | 58.3% prec / 58.3% rec (7/12 flags, 12 elites) |
| RB | 45.8% prec / 45.8% rec (11/24 flags, 24 elites) | 62.5% prec / 20.8% rec (5/8 flags, 24 elites) | 62.5% prec / 62.5% rec (15/24 flags, 24 elites) |
| WR | 29.2% prec / 29.2% rec (7/24 flags, 24 elites) | 80.0% prec / 33.3% rec (8/10 flags, 24 elites) | 66.7% prec / 66.7% rec (16/24 flags, 24 elites) |
| TE | 33.3% prec / 33.3% rec (4/12 flags, 12 elites) | 100.0% prec / 33.3% rec (4/4 flags, 12 elites) | 75.0% prec / 75.0% rec (9/12 flags, 12 elites) |

Rules this fold:

- **QB:** Prior-year rushing yards ≥ 63.4; Prior-year YAC/rec ≥ 3.0; Prior-year xFP/G ≥ 17.986; Prior-year team PROE ≥ 1.2535; Prior-year team pass EPA ≥ 0.0709
- **RB:** Prior-year target share ≥ 0.0678; Prior-year xFP/G ≥ 12.4292; Prior-year rushing yards ≥ 675.0; Prior-year backfield touch share ≥ 0.2172; Prior-year carries ≥ 164.0
- **WR:** Prior-year target share ≥ 0.2025; Prior-year xFP/G ≥ 13.6769; Prior-year receptions ≥ 68.0; Prior-year targets ≥ 112.0; Prior-year routes/targets per dropback ≥ 0.1716
- **TE:** Prior-year route/snap participation ≥ 0.7218; Prior-year target share ≥ 0.1563; Prior-year receptions ≥ 55.0; Prior-year air yards share ≥ 0.1483; Prior-year xFP/G ≥ 10.0191

### 2019 (trained on 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018)

Train eligible n=2921; holdout eligible n=321; blueprint min complete-cases = 20.

| Slice | P(elite) top-N | 5/5 | ADP top-12/24 |
|---|---|---|---|
| Overall | 52.8% prec / 52.8% rec (38/72 flags, 72 elites) | 74.2% prec / 31.9% rec (23/31 flags, 72 elites) | 68.1% prec / 68.1% rec (49/72 flags, 72 elites) |
| QB | 41.7% prec / 41.7% rec (5/12 flags, 12 elites) | 50.0% prec / 8.3% rec (1/2 flags, 12 elites) | 66.7% prec / 66.7% rec (8/12 flags, 12 elites) |
| RB | 62.5% prec / 62.5% rec (15/24 flags, 24 elites) | 88.9% prec / 33.3% rec (8/9 flags, 24 elites) | 75.0% prec / 75.0% rec (18/24 flags, 24 elites) |
| WR | 54.2% prec / 54.2% rec (13/24 flags, 24 elites) | 62.5% prec / 41.7% rec (10/16 flags, 24 elites) | 62.5% prec / 62.5% rec (15/24 flags, 24 elites) |
| TE | 41.7% prec / 41.7% rec (5/12 flags, 12 elites) | 100.0% prec / 33.3% rec (4/4 flags, 12 elites) | 66.7% prec / 66.7% rec (8/12 flags, 12 elites) |

Rules this fold:

- **QB:** Prior-year rushing yards ≥ 63.8; Prior-year YAC/rec ≥ 3.0; Prior-year xFP/G ≥ 17.818; Prior-year team PROE ≥ 1.1113; Prior-year team pass EPA ≥ 0.0712
- **RB:** Prior-year target share ≥ 0.0697; Prior-year xFP/G ≥ 12.3971; Prior-year backfield touch share ≥ 0.2115; Prior-year rushing yards ≥ 652.0; Prior-year route/snap participation ≥ 0.4945
- **WR:** Prior-year target share ≥ 0.1987; Prior-year xFP/G ≥ 13.6649; Prior-year receptions ≥ 66.0; Prior-year targets ≥ 109.0; Prior-year routes/targets per dropback ≥ 0.1696
- **TE:** Prior-year route/snap participation ≥ 0.7218; Prior-year target share ≥ 0.1527; Prior-year backfield touch share ≥ 0.0848; Prior-year receptions ≥ 54.0; Prior-year targets ≥ 81.0

### 2020 (trained on 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019)

Train eligible n=3242; holdout eligible n=334; blueprint min complete-cases = 20.

| Slice | P(elite) top-N | 5/5 | ADP top-12/24 |
|---|---|---|---|
| Overall | 37.5% prec / 37.5% rec (27/72 flags, 72 elites) | 67.7% prec / 29.2% rec (21/31 flags, 72 elites) | 66.7% prec / 66.7% rec (48/72 flags, 72 elites) |
| QB | 50.0% prec / 50.0% rec (6/12 flags, 12 elites) | 100.0% prec / 8.3% rec (1/1 flags, 12 elites) | 66.7% prec / 66.7% rec (8/12 flags, 12 elites) |
| RB | 62.5% prec / 62.5% rec (15/24 flags, 24 elites) | 76.9% prec / 41.7% rec (10/13 flags, 24 elites) | 66.7% prec / 66.7% rec (16/24 flags, 24 elites) |
| WR | 12.5% prec / 12.5% rec (3/24 flags, 24 elites) | 58.3% prec / 29.2% rec (7/12 flags, 24 elites) | 75.0% prec / 75.0% rec (18/24 flags, 24 elites) |
| TE | 25.0% prec / 25.0% rec (3/12 flags, 12 elites) | 60.0% prec / 25.0% rec (3/5 flags, 12 elites) | 50.0% prec / 50.0% rec (6/12 flags, 12 elites) |

Rules this fold:

- **QB:** Prior-year rushing yards ≥ 70.2; Prior-year xFP/G ≥ 17.7778; Prior-year RZ20 targets ≥ 0.0; Prior-year YAC/rec ≥ 2.8; Prior-year team pass EPA ≥ 0.0701
- **RB:** Prior-year target share ≥ 0.0693; Prior-year xFP/G ≥ 12.7605; Prior-year backfield touch share ≥ 0.2155; Prior-year route/snap participation ≥ 0.5001; Prior-year offense snap % ≥ 0.5001
- **WR:** Prior-year receptions ≥ 65.0; Prior-year xFP/G ≥ 13.638; Prior-year targets ≥ 107.0; Prior-year routes/targets per dropback ≥ 0.1674; Prior-year target share ≥ 0.196
- **TE:** Prior-year route/snap participation ≥ 0.7181; Prior-year target share ≥ 0.1485; Prior-year backfield touch share ≥ 0.0834; Prior-year receptions ≥ 52.4; Prior-year targets ≥ 80.4

### 2021 (trained on 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020)

Train eligible n=3576; holdout eligible n=332; blueprint min complete-cases = 20.

| Slice | P(elite) top-N | 5/5 | ADP top-12/24 |
|---|---|---|---|
| Overall | 38.9% prec / 38.9% rec (28/72 flags, 72 elites) | 72.2% prec / 36.1% rec (26/36 flags, 72 elites) | 72.2% prec / 72.2% rec (52/72 flags, 72 elites) |
| QB | 50.0% prec / 50.0% rec (6/12 flags, 12 elites) | 100.0% prec / 8.3% rec (1/1 flags, 12 elites) | 83.3% prec / 83.3% rec (10/12 flags, 12 elites) |
| RB | 62.5% prec / 62.5% rec (15/24 flags, 24 elites) | 72.7% prec / 33.3% rec (8/11 flags, 24 elites) | 79.2% prec / 79.2% rec (19/24 flags, 24 elites) |
| WR | 29.2% prec / 29.2% rec (7/24 flags, 24 elites) | 68.4% prec / 54.2% rec (13/19 flags, 24 elites) | 66.7% prec / 66.7% rec (16/24 flags, 24 elites) |
| TE | 0.0% prec / 0.0% rec (0/12 flags, 12 elites) | 80.0% prec / 33.3% rec (4/5 flags, 12 elites) | 58.3% prec / 58.3% rec (7/12 flags, 12 elites) |

Rules this fold:

- **QB:** Prior-year rushing yards ≥ 75.2; Prior-year xFP/G ≥ 17.8756; Prior-year YAC/rec ≥ 3.0; Prior-year RZ20 targets ≥ 0.0; Prior-year team pass EPA ≥ 0.0711
- **RB:** Prior-year target share ≥ 0.0698; Prior-year xFP/G ≥ 12.8275; Prior-year rushing yards ≥ 659.0; Prior-year backfield touch share ≥ 0.2183; Prior-year route/snap participation ≥ 0.5145
- **WR:** Prior-year xFP/G ≥ 13.5444; Prior-year receptions ≥ 65.0; Prior-year targets ≥ 105.6; Prior-year routes/targets per dropback ≥ 0.1635; Prior-year target share ≥ 0.1955
- **TE:** Prior-year route/snap participation ≥ 0.7134; Prior-year target share ≥ 0.1438; Prior-year air yards share ≥ 0.1393; Prior-year receptions ≥ 52.0; Prior-year routes/targets per dropback ≥ 0.1209

### 2022 (trained on 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021)

Train eligible n=3908; holdout eligible n=341; blueprint min complete-cases = 20.

| Slice | P(elite) top-N | 5/5 | ADP top-12/24 |
|---|---|---|---|
| Overall | 48.6% prec / 48.6% rec (35/72 flags, 72 elites) | 70.3% prec / 36.1% rec (26/37 flags, 72 elites) | 70.8% prec / 70.8% rec (51/72 flags, 72 elites) |
| QB | 58.3% prec / 58.3% rec (7/12 flags, 12 elites) | — prec / 0.0% rec (0/0 flags, 12 elites) | 58.3% prec / 58.3% rec (7/12 flags, 12 elites) |
| RB | 66.7% prec / 66.7% rec (16/24 flags, 24 elites) | 76.9% prec / 41.7% rec (10/13 flags, 24 elites) | 75.0% prec / 75.0% rec (18/24 flags, 24 elites) |
| WR | 25.0% prec / 25.0% rec (6/24 flags, 24 elites) | 56.2% prec / 37.5% rec (9/16 flags, 24 elites) | 70.8% prec / 70.8% rec (17/24 flags, 24 elites) |
| TE | 50.0% prec / 50.0% rec (6/12 flags, 12 elites) | 87.5% prec / 58.3% rec (7/8 flags, 12 elites) | 75.0% prec / 75.0% rec (9/12 flags, 12 elites) |

Rules this fold:

- **QB:** Prior-year rushing yards ≥ 88.8; Prior-year xFP/G ≥ 18.2245; Prior-year RZ20 targets ≥ 0.0; Prior-year YAC/rec ≥ 2.8; Prior-year team pass EPA ≥ 0.0791
- **RB:** Prior-year target share ≥ 0.0707; Prior-year xFP/G ≥ 13.0197; Prior-year rushing yards ≥ 667.8; Prior-year backfield touch share ≥ 0.2177; Prior-year route/snap participation ≥ 0.5145
- **WR:** Prior-year target share ≥ 0.1962; Prior-year xFP/G ≥ 13.6619; Prior-year receptions ≥ 65.0; Prior-year targets ≥ 107.0; Prior-year routes/targets per dropback ≥ 0.1648
- **TE:** Prior-year route/snap participation ≥ 0.7215; Prior-year target share ≥ 0.1434; Prior-year air yards share ≥ 0.1389; Prior-year xFP/G ≥ 9.8323; Prior-year routes/targets per dropback ≥ 0.1203

### 2023 (trained on 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022)

Train eligible n=4249; holdout eligible n=346; blueprint min complete-cases = 20.

| Slice | P(elite) top-N | 5/5 | ADP top-12/24 |
|---|---|---|---|
| Overall | 40.3% prec / 40.3% rec (29/72 flags, 72 elites) | 71.0% prec / 37.5% rec (27/38 flags, 72 elites) | 69.4% prec / 69.4% rec (50/72 flags, 72 elites) |
| QB | 50.0% prec / 50.0% rec (6/12 flags, 12 elites) | 100.0% prec / 8.3% rec (1/1 flags, 12 elites) | 66.7% prec / 66.7% rec (8/12 flags, 12 elites) |
| RB | 58.3% prec / 58.3% rec (14/24 flags, 24 elites) | 64.3% prec / 37.5% rec (9/14 flags, 24 elites) | 70.8% prec / 70.8% rec (17/24 flags, 24 elites) |
| WR | 25.0% prec / 25.0% rec (6/24 flags, 24 elites) | 73.3% prec / 45.8% rec (11/15 flags, 24 elites) | 70.8% prec / 70.8% rec (17/24 flags, 24 elites) |
| TE | 25.0% prec / 25.0% rec (3/12 flags, 12 elites) | 75.0% prec / 50.0% rec (6/8 flags, 12 elites) | 66.7% prec / 66.7% rec (8/12 flags, 12 elites) |

Rules this fold:

- **QB:** Prior-year rushing yards ≥ 101.0; Prior-year xFP/G ≥ 18.266; Prior-year YAC/rec ≥ 3.0; Prior-year RZ20 targets ≥ 0.0; Prior-year carries ≥ 32.2
- **RB:** Prior-year target share ≥ 0.0724; Prior-year backfield touch share ≥ 0.2187; Prior-year rushing yards ≥ 688.8; Prior-year xFP/G ≥ 13.0499; Prior-year route/snap participation ≥ 0.5217
- **WR:** Prior-year target share ≥ 0.197; Prior-year xFP/G ≥ 13.6709; Prior-year receptions ≥ 66.6; Prior-year targets ≥ 108.0; Prior-year routes/targets per dropback ≥ 0.1651
- **TE:** Prior-year route/snap participation ≥ 0.7283; Prior-year target share ≥ 0.1435; Prior-year backfield touch share ≥ 0.083; Prior-year receptions ≥ 53.4; Prior-year targets ≥ 79.4

### 2024 (trained on 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023)

Train eligible n=4595; holdout eligible n=336; blueprint min complete-cases = 20.

| Slice | P(elite) top-N | 5/5 | ADP top-12/24 |
|---|---|---|---|
| Overall | 33.3% prec / 33.3% rec (24/72 flags, 72 elites) | 66.7% prec / 36.1% rec (26/39 flags, 72 elites) | 65.3% prec / 65.3% rec (47/72 flags, 72 elites) |
| QB | 50.0% prec / 50.0% rec (6/12 flags, 12 elites) | 0.0% prec / 0.0% rec (0/1 flags, 12 elites) | 58.3% prec / 58.3% rec (7/12 flags, 12 elites) |
| RB | 33.3% prec / 33.3% rec (8/24 flags, 24 elites) | 92.3% prec / 50.0% rec (12/13 flags, 24 elites) | 75.0% prec / 75.0% rec (18/24 flags, 24 elites) |
| WR | 33.3% prec / 33.3% rec (8/24 flags, 24 elites) | 60.0% prec / 37.5% rec (9/15 flags, 24 elites) | 62.5% prec / 62.5% rec (15/24 flags, 24 elites) |
| TE | 16.7% prec / 16.7% rec (2/12 flags, 12 elites) | 50.0% prec / 41.7% rec (5/10 flags, 12 elites) | 58.3% prec / 58.3% rec (7/12 flags, 12 elites) |

Rules this fold:

- **QB:** Prior-year rushing yards ≥ 110.8; Prior-year xFP/G ≥ 18.379; Prior-year YAC/rec ≥ 3.0; Prior-year carries ≥ 33.0; Prior-year RZ20 targets ≥ 0.0
- **RB:** Prior-year target share ≥ 0.0731; Prior-year xFP/G ≥ 13.0605; Prior-year backfield touch share ≥ 0.2212; Prior-year rushing yards ≥ 703.6; Prior-year route/snap participation ≥ 0.5243
- **WR:** Prior-year targets ≥ 109.0; Prior-year xFP/G ≥ 13.7111; Prior-year receptions ≥ 68.0; Prior-year routes/targets per dropback ≥ 0.1661; Prior-year target share ≥ 0.199
- **TE:** Prior-year route/snap participation ≥ 0.7355; Prior-year target share ≥ 0.1451; Prior-year backfield touch share ≥ 0.0832; Prior-year receptions ≥ 54.0; Prior-year targets ≥ 79.8

### 2025 (trained on 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024)

Train eligible n=4931; holdout eligible n=334; blueprint min complete-cases = 20.

| Slice | P(elite) top-N | 5/5 | ADP top-12/24 |
|---|---|---|---|
| Overall | 40.3% prec / 40.3% rec (29/72 flags, 72 elites) | 64.7% prec / 30.6% rec (22/34 flags, 72 elites) | 62.5% prec / 62.5% rec (45/72 flags, 72 elites) |
| QB | 50.0% prec / 50.0% rec (6/12 flags, 12 elites) | 100.0% prec / 8.3% rec (1/1 flags, 12 elites) | 58.3% prec / 58.3% rec (7/12 flags, 12 elites) |
| RB | 37.5% prec / 37.5% rec (9/24 flags, 24 elites) | 62.5% prec / 41.7% rec (10/16 flags, 24 elites) | 66.7% prec / 66.7% rec (16/24 flags, 24 elites) |
| WR | 41.7% prec / 41.7% rec (10/24 flags, 24 elites) | 50.0% prec / 25.0% rec (6/12 flags, 24 elites) | 58.3% prec / 58.3% rec (14/24 flags, 24 elites) |
| TE | 33.3% prec / 33.3% rec (4/12 flags, 12 elites) | 100.0% prec / 41.7% rec (5/5 flags, 12 elites) | 66.7% prec / 66.7% rec (8/12 flags, 12 elites) |

Rules this fold:

- **QB:** Prior-year rushing yards ≥ 113.8; Prior-year xFP/G ≥ 18.4872; Prior-year carries ≥ 33.0; Prior-year YAC/rec ≥ 3.0; Prior-year RZ20 targets ≥ 0.0
- **RB:** Prior-year target share ≥ 0.0745; Prior-year route/snap participation ≥ 0.5298; Prior-year offense snap % ≥ 0.5298; Prior-year rushing yards ≥ 719.8; Prior-year backfield touch share ≥ 0.2247
- **WR:** Prior-year receptions ≥ 68.0; Prior-year xFP/G ≥ 13.7039; Prior-year routes/targets per dropback ≥ 0.1661; Prior-year targets ≥ 109.0; Prior-year target share ≥ 0.1988
- **TE:** Prior-year route/snap participation ≥ 0.7355; Prior-year target share ≥ 0.1441; Prior-year xFP/G ≥ 9.9185; Prior-year air yards share ≥ 0.1381; Prior-year routes/targets per dropback ≥ 0.1214

## Feature honesty (published signals, holdout year only)

In-sample scores on the train fold vs point-biserial on year T only. If the train score was high (≥8/10) and holdout r is ~0, the signal is labeled **overfit**.

| Year | Pos | Signal | Train r (score) | Holdout r | n holdout | Overfit? |
|---|---|---|---|---|---:|---|
| 2011 | QB | Prior-year 400+ rush yards (QB) | — | 0.246 | 31 | no |
| 2011 | RB | Prior-year offense snap % | — | — | 0 | no |
| 2011 | RB | Prior-year backfield touch share | — | 0.623 | 78 | no |
| 2011 | RB | Next-man touches (vacated × prior backfield share) | — | 0.227 | 95 | no |
| 2011 | WR | Prior-year target share | — | 0.474 | 109 | no |
| 2011 | WR | Next-man targets (vacated × prior target share) | — | 0.341 | 131 | no |
| 2011 | TE | Prior-year target share | — | 0.369 | 53 | no |
| 2011 | TE | Next-man targets (vacated × prior target share) | — | -0.101 | 61 | no |
| 2012 | QB | Prior-year 400+ rush yards (QB) | 0.246 (4.9/10) | 0.044 | 29 | no |
| 2012 | RB | Prior-year offense snap % | — | — | 0 | no |
| 2012 | RB | Prior-year backfield touch share | 0.623 (10.0/10) | 0.538 | 80 | no |
| 2012 | RB | Next-man touches (vacated × prior backfield share) | 0.155 (3.1/10) | 0.120 | 106 | no |
| 2012 | WR | Prior-year target share | 0.474 (9.5/10) | 0.381 | 105 | no |
| 2012 | WR | Next-man targets (vacated × prior target share) | 0.216 (4.3/10) | 0.372 | 133 | no |
| 2012 | TE | Prior-year target share | 0.369 (7.4/10) | 0.492 | 52 | no |
| 2012 | TE | Next-man targets (vacated × prior target share) | -0.068 (1.4/10) | 0.236 | 61 | no |
| 2013 | QB | Prior-year 400+ rush yards (QB) | 0.105 (2.1/10) | -0.095 | 30 | no |
| 2013 | RB | Prior-year offense snap % | — | — | 0 | no |
| 2013 | RB | Prior-year backfield touch share | 0.586 (10.0/10) | 0.520 | 80 | no |
| 2013 | RB | Next-man touches (vacated × prior backfield share) | 0.140 (2.8/10) | 0.231 | 99 | no |
| 2013 | WR | Prior-year target share | 0.427 (8.5/10) | 0.506 | 103 | no |
| 2013 | WR | Next-man targets (vacated × prior target share) | 0.269 (5.4/10) | 0.167 | 123 | no |
| 2013 | TE | Prior-year target share | 0.431 (8.6/10) | 0.387 | 42 | no |
| 2013 | TE | Next-man targets (vacated × prior target share) | 0.035 (0.7/10) | 0.162 | 59 | no |
| 2014 | QB | Prior-year 400+ rush yards (QB) | 0.028 (0.6/10) | -0.027 | 28 | no |
| 2014 | RB | Prior-year offense snap % | — | 0.404 | 82 | no |
| 2014 | RB | Prior-year backfield touch share | 0.564 (10.0/10) | 0.443 | 83 | no |
| 2014 | RB | Next-man touches (vacated × prior backfield share) | 0.165 (3.3/10) | 0.302 | 104 | no |
| 2014 | WR | Prior-year target share | 0.454 (9.1/10) | 0.466 | 97 | no |
| 2014 | WR | Next-man targets (vacated × prior target share) | 0.239 (4.8/10) | 0.211 | 126 | no |
| 2014 | TE | Prior-year target share | 0.418 (8.4/10) | 0.589 | 54 | no |
| 2014 | TE | Next-man targets (vacated × prior target share) | 0.071 (1.4/10) | -0.069 | 63 | no |
| 2015 | QB | Prior-year 400+ rush yards (QB) | 0.021 (0.4/10) | 0.293 | 32 | no |
| 2015 | RB | Prior-year offense snap % | 0.404 (8.1/10) | 0.412 | 76 | no |
| 2015 | RB | Prior-year backfield touch share | 0.532 (10.0/10) | 0.328 | 75 | no |
| 2015 | RB | Next-man touches (vacated × prior backfield share) | 0.194 (3.9/10) | 0.316 | 94 | no |
| 2015 | WR | Prior-year target share | 0.455 (9.1/10) | 0.488 | 102 | no |
| 2015 | WR | Next-man targets (vacated × prior target share) | 0.229 (4.6/10) | 0.228 | 134 | no |
| 2015 | TE | Prior-year target share | 0.461 (9.2/10) | 0.435 | 60 | no |
| 2015 | TE | Next-man targets (vacated × prior target share) | 0.050 (1.0/10) | 0.256 | 67 | no |
| 2016 | QB | Prior-year 400+ rush yards (QB) | 0.082 (1.6/10) | -0.119 | 28 | no |
| 2016 | RB | Prior-year offense snap % | 0.407 (8.1/10) | 0.533 | 73 | no |
| 2016 | RB | Prior-year backfield touch share | 0.496 (9.9/10) | 0.494 | 73 | no |
| 2016 | RB | Next-man touches (vacated × prior backfield share) | 0.217 (4.3/10) | 0.206 | 91 | no |
| 2016 | WR | Prior-year target share | 0.462 (9.2/10) | 0.485 | 105 | no |
| 2016 | WR | Next-man targets (vacated × prior target share) | 0.225 (4.5/10) | 0.300 | 132 | no |
| 2016 | TE | Prior-year target share | 0.456 (9.1/10) | 0.612 | 56 | no |
| 2016 | TE | Next-man targets (vacated × prior target share) | 0.086 (1.7/10) | 0.199 | 68 | no |
| 2017 | QB | Prior-year 400+ rush yards (QB) | 0.048 (1.0/10) | -0.167 | 28 | no |
| 2017 | RB | Prior-year offense snap % | 0.444 (8.9/10) | 0.516 | 72 | no |
| 2017 | RB | Prior-year backfield touch share | 0.493 (9.9/10) | 0.585 | 73 | no |
| 2017 | RB | Next-man touches (vacated × prior backfield share) | 0.216 (4.3/10) | 0.250 | 94 | no |
| 2017 | WR | Prior-year target share | 0.466 (9.3/10) | 0.488 | 110 | no |
| 2017 | WR | Next-man targets (vacated × prior target share) | 0.234 (4.7/10) | 0.158 | 132 | no |
| 2017 | TE | Prior-year target share | 0.484 (9.7/10) | 0.647 | 59 | no |
| 2017 | TE | Next-man targets (vacated × prior target share) | 0.100 (2.0/10) | 0.117 | 70 | no |
| 2018 | QB | Prior-year 400+ rush yards (QB) | 0.025 (0.5/10) | 0.341 | 27 | no |
| 2018 | RB | Prior-year offense snap % | 0.461 (9.2/10) | 0.455 | 71 | no |
| 2018 | RB | Prior-year backfield touch share | 0.506 (10.0/10) | 0.255 | 71 | no |
| 2018 | RB | Next-man touches (vacated × prior backfield share) | 0.220 (4.4/10) | 0.071 | 92 | no |
| 2018 | WR | Prior-year target share | 0.469 (9.4/10) | 0.500 | 104 | no |
| 2018 | WR | Next-man targets (vacated × prior target share) | 0.220 (4.4/10) | 0.243 | 129 | no |
| 2018 | TE | Prior-year target share | 0.507 (10.0/10) | 0.608 | 49 | no |
| 2018 | TE | Next-man targets (vacated × prior target share) | 0.101 (2.0/10) | 0.139 | 62 | no |
| 2019 | QB | Prior-year 400+ rush yards (QB) | 0.056 (1.1/10) | 0.306 | 29 | no |
| 2019 | RB | Prior-year offense snap % | 0.459 (9.2/10) | 0.605 | 72 | no |
| 2019 | RB | Prior-year backfield touch share | 0.478 (9.6/10) | 0.548 | 72 | no |
| 2019 | RB | Next-man touches (vacated × prior backfield share) | 0.202 (4.0/10) | 0.142 | 90 | no |
| 2019 | WR | Prior-year target share | 0.472 (9.4/10) | 0.480 | 110 | no |
| 2019 | WR | Next-man targets (vacated × prior target share) | 0.220 (4.4/10) | 0.445 | 132 | no |
| 2019 | TE | Prior-year target share | 0.515 (10.0/10) | 0.453 | 57 | no |
| 2019 | TE | Next-man targets (vacated × prior target share) | 0.105 (2.1/10) | 0.066 | 64 | no |
| 2020 | QB | Prior-year 400+ rush yards (QB) | 0.087 (1.7/10) | 0.519 | 31 | no |
| 2020 | RB | Prior-year offense snap % | 0.484 (9.7/10) | 0.503 | 77 | no |
| 2020 | RB | Prior-year backfield touch share | 0.485 (9.7/10) | 0.496 | 77 | no |
| 2020 | RB | Next-man touches (vacated × prior backfield share) | 0.195 (3.9/10) | -0.036 | 95 | no |
| 2020 | WR | Prior-year target share | 0.472 (9.4/10) | 0.433 | 103 | no |
| 2020 | WR | Next-man targets (vacated × prior target share) | 0.240 (4.8/10) | 0.356 | 135 | no |
| 2020 | TE | Prior-year target share | 0.508 (10.0/10) | 0.492 | 61 | no |
| 2020 | TE | Next-man targets (vacated × prior target share) | 0.101 (2.0/10) | 0.098 | 68 | no |
| 2021 | QB | Prior-year 400+ rush yards (QB) | 0.135 (2.7/10) | 0.162 | 28 | no |
| 2021 | RB | Prior-year offense snap % | 0.487 (9.7/10) | 0.501 | 76 | no |
| 2021 | RB | Prior-year backfield touch share | 0.486 (9.7/10) | 0.561 | 77 | no |
| 2021 | RB | Next-man touches (vacated × prior backfield share) | 0.167 (3.3/10) | 0.184 | 94 | no |
| 2021 | WR | Prior-year target share | 0.469 (9.4/10) | 0.540 | 113 | no |
| 2021 | WR | Next-man targets (vacated × prior target share) | 0.247 (4.9/10) | 0.115 | 138 | no |
| 2021 | TE | Prior-year target share | 0.506 (10.0/10) | 0.555 | 58 | no |
| 2021 | TE | Next-man targets (vacated × prior target share) | 0.101 (2.0/10) | 0.219 | 67 | no |
| 2022 | QB | Prior-year 400+ rush yards (QB) | 0.139 (2.8/10) | 0.559 | 33 | no |
| 2022 | RB | Prior-year offense snap % | 0.488 (9.8/10) | 0.572 | 71 | no |
| 2022 | RB | Prior-year backfield touch share | 0.492 (9.8/10) | 0.593 | 72 | no |
| 2022 | RB | Next-man touches (vacated × prior backfield share) | 0.168 (3.4/10) | 0.168 | 94 | no |
| 2022 | WR | Prior-year target share | 0.475 (9.5/10) | 0.555 | 114 | no |
| 2022 | WR | Next-man targets (vacated × prior target share) | 0.235 (4.7/10) | 0.282 | 139 | no |
| 2022 | TE | Prior-year target share | 0.511 (10.0/10) | 0.624 | 61 | no |
| 2022 | TE | Next-man targets (vacated × prior target share) | 0.110 (2.2/10) | 0.098 | 73 | no |
| 2023 | QB | Prior-year 400+ rush yards (QB) | 0.182 (3.6/10) | 0.591 | 31 | no |
| 2023 | RB | Prior-year offense snap % | 0.496 (9.9/10) | 0.470 | 71 | no |
| 2023 | RB | Prior-year backfield touch share | 0.499 (10.0/10) | 0.503 | 73 | no |
| 2023 | RB | Next-man touches (vacated × prior backfield share) | 0.168 (3.4/10) | 0.182 | 85 | no |
| 2023 | WR | Prior-year target share | 0.482 (9.6/10) | 0.619 | 121 | no |
| 2023 | WR | Next-man targets (vacated × prior target share) | 0.237 (4.7/10) | 0.266 | 154 | no |
| 2023 | TE | Prior-year target share | 0.521 (10.0/10) | 0.554 | 59 | no |
| 2023 | TE | Next-man targets (vacated × prior target share) | 0.106 (2.1/10) | 0.306 | 70 | no |
| 2024 | QB | Prior-year 400+ rush yards (QB) | 0.218 (4.4/10) | 0.365 | 34 | no |
| 2024 | RB | Prior-year offense snap % | 0.494 (9.9/10) | 0.534 | 76 | no |
| 2024 | RB | Prior-year backfield touch share | 0.499 (10.0/10) | 0.511 | 76 | no |
| 2024 | RB | Next-man touches (vacated × prior backfield share) | 0.170 (3.4/10) | 0.242 | 92 | no |
| 2024 | WR | Prior-year target share | 0.493 (9.9/10) | 0.540 | 111 | no |
| 2024 | WR | Next-man targets (vacated × prior target share) | 0.237 (4.7/10) | 0.150 | 136 | no |
| 2024 | TE | Prior-year target share | 0.523 (10.0/10) | 0.486 | 63 | no |
| 2024 | TE | Next-man targets (vacated × prior target share) | 0.121 (2.4/10) | 0.125 | 69 | no |
| 2025 | QB | Prior-year 400+ rush yards (QB) | 0.229 (4.6/10) | 0.490 | 31 | no |
| 2025 | RB | Prior-year offense snap % | 0.498 (10.0/10) | 0.579 | 66 | no |
| 2025 | RB | Prior-year backfield touch share | 0.500 (10.0/10) | 0.602 | 68 | no |
| 2025 | RB | Next-man touches (vacated × prior backfield share) | 0.174 (3.5/10) | 0.243 | 88 | no |
| 2025 | WR | Prior-year target share | 0.496 (9.9/10) | 0.417 | 109 | no |
| 2025 | WR | Next-man targets (vacated × prior target share) | 0.229 (4.6/10) | 0.242 | 134 | no |
| 2025 | TE | Prior-year target share | 0.520 (10.0/10) | 0.563 | 62 | no |
| 2025 | TE | Next-man targets (vacated × prior target share) | 0.121 (2.4/10) | -0.080 | 75 | no |

0 of 120 published-signal × year cells flipped to overfit.

Signals that kept a non-zero holdout r (not labeled overfit):

- QB Prior-year 400+ rush yards (QB)
- RB Prior-year backfield touch share
- RB Next-man touches (vacated × prior backfield share)
- WR Prior-year target share
- WR Next-man targets (vacated × prior target share)
- TE Prior-year target share
- TE Next-man targets (vacated × prior target share)
- RB Prior-year offense snap %

## Sleeper rule — new bar vs old stamp

New sleeper = ADP > 80, P(elite) ≥ 0.4, prior games ≥ 12. Late unproven = the old late + ≥4/5 stamp that did not clear that bar.

| Year | Player | Pos | ADP | P(elite) | Hits | Elite? | PPG |
|---|---|---|---:|---:|---:|---|---:|
| 2012 | Philip Rivers | QB | 82.7 | 0.43 | 4/5 | TRAP | 12.1 |
| 2012 | Joe Flacco | QB |  | 0.49 | 3/5 | TRAP | 14.2 |
| 2012 | Jonathan Stewart | RB | 85.7 | 0.42 | 1/5 | TRAP | 8.7 |
| 2012 | Willis McGahee | RB |  | 0.52 | 3/5 | yes | 13.1 |
| 2012 | Michael Turner | RB |  | 0.70 | 4/5 | TRAP | 10.9 |
| 2012 | Frank Gore | RB |  | 0.69 | 5/5 | yes | 13.9 |
| 2012 | Adrian Peterson | RB |  | 0.47 | 4/5 | yes | 21.5 |
| 2012 | Marshawn Lynch | RB |  | 0.79 | 5/5 | yes | 16.6 |
| 2012 | Mike Tolbert | RB |  | 0.42 | 3/5 | TRAP | 7.1 |
| 2012 | Chris Wells | RB |  | 0.52 | 3/5 | TRAP | 6.6 |
| 2012 | Tony Gonzalez | TE | 87.6 | 0.66 | 4/5 | yes | 14.6 |
| 2012 | Jermaine Gresham | TE | 119.9 | 0.45 | 4/5 | yes | 10.2 |
| 2012 | Brent Celek | TE | 152.0 | 0.55 | 5/5 | TRAP | 8.5 |
| 2012 | Antonio Gates | TE |  | 0.52 | 3/5 | TRAP | 9.7 |
| 2012 | Benjamin Watson | TE |  | 0.40 | 0/5 | TRAP | 7.3 |
| 2012 | Vernon Davis | TE |  | 0.49 | 2/5 | TRAP | 8.4 |
| 2012 | Marcedes Lewis | TE |  | 0.41 | 3/5 | TRAP | 8.7 |
| 2012 | Owen Daniels | TE |  | 0.48 | 2/5 | yes | 11.3 |
| 2012 | Dustin Keller | TE |  | 0.53 | 5/5 | TRAP | 9.0 |
| 2012 | Jermichael Finley | TE |  | 0.52 | 5/5 | TRAP | 8.5 |
| 2012 | Brandon Pettigrew | TE |  | 0.74 | 4/5 | TRAP | 9.7 |
| 2012 | Jared Cook | TE |  | 0.41 | 2/5 | TRAP | 8.9 |
| 2012 | Ed Dickson | TE |  | 0.50 | 3/5 | TRAP | 4.0 |
| 2012 | Jimmy Graham | TE |  | 0.81 | 5/5 | yes | 15.8 |
| 2012 | Aaron Hernandez | TE |  | 0.68 | 5/5 | yes | 13.0 |
| 2012 | Reggie Wayne | WR | 85.6 | 0.84 | 4/5 | yes | 16.7 |
| 2012 | Pierre Garcon | WR | 86.5 | 0.94 | 4/5 | TRAP | 13.2 |
| 2012 | Santana Moss | WR |  | 0.41 | 0/5 | TRAP | 9.0 |
| 2012 | Michael Crabtree | WR |  | 0.67 | 4/5 | yes | 15.6 |
| 2012 | Mike Williams | WR |  | 0.42 | 5/5 | yes | 13.6 |
| 2013 | Tony Romo | QB | 81.9 | 0.41 | 2/5 | yes | 17.3 |
| 2013 | Eli Manning | QB | 103.7 | 0.41 | 2/5 | TRAP | 10.4 |
| 2013 | Matt Schaub | QB | 136.4 | 0.41 | 3/5 | TRAP | 10.3 |
| 2013 | Joe Flacco | QB | 137.4 | 0.72 | 2/5 | TRAP | 12.7 |
| 2013 | Shonn Greene | RB | 134.3 | 0.60 | 3/5 | TRAP | 5.8 |
| 2013 | Greg Olsen | TE | 95.0 | 0.51 | 4/5 | yes | 11.9 |
| 2013 | Brandon Pettigrew | TE | 148.9 | 0.48 | 3/5 | TRAP | 6.5 |
| 2013 | Heath Miller | TE | 152.2 | 0.50 | 5/5 | TRAP | 8.5 |
| 2013 | Jermaine Gresham | TE |  | 0.46 | 3/5 | TRAP | 7.4 |
| 2013 | Steve Johnson | WR | 95.3 | 0.84 | 5/5 | TRAP | 10.7 |
| 2013 | Brian Hartline | WR | 155.8 | 0.77 | 4/5 | TRAP | 12.6 |
| 2013 | Donnie Avery | WR |  | 0.44 | 3/5 | TRAP | 7.2 |
| 2014 | Cam Newton | QB | 94.5 | 0.47 | 2/5 | yes | 17.1 |
| 2014 | Colin Kaepernick | QB | 103.6 | 0.45 | 3/5 | TRAP | 15.0 |
| 2014 | Robert Griffin III | QB | 109.9 | 0.45 | 3/5 | TRAP | 8.8 |
| 2014 | Andy Dalton | QB | 122.6 | 0.58 | 4/5 | TRAP | 13.9 |
| 2014 | Alex Smith | QB |  | 0.41 | 3/5 | TRAP | 14.5 |
| 2014 | Fred Jackson | RB | 80.9 | 0.48 | 5/5 | yes | 13.5 |
| 2014 | Greg Olsen | TE | 88.2 | 0.61 | 5/5 | yes | 13.8 |
| 2014 | Martellus Bennett | TE | 117.4 | 0.48 | 4/5 | yes | 13.8 |
| 2014 | Charles Clay | TE | 130.1 | 0.52 | 4/5 | TRAP | 9.8 |
| 2014 | Antonio Gates | TE | 154.1 | 0.62 | 5/5 | yes | 13.9 |
| 2014 | Delanie Walker | TE |  | 0.43 | 5/5 | yes | 11.7 |
| 2014 | Scott Chandler | TE |  | 0.41 | 3/5 | TRAP | 7.2 |
| 2014 | Jared Cook | TE |  | 0.44 | 4/5 | TRAP | 8.3 |
| 2014 | Garrett Graham | TE |  | 0.44 | 4/5 | TRAP | 4.4 |
| 2014 | Coby Fleener | TE |  | 0.44 | 5/5 | yes | 11.0 |
| 2014 | Eric Decker | WR | 83.3 | 0.47 | 5/5 | TRAP | 13.3 |
| 2014 | Anquan Boldin | WR | 115.3 | 0.75 | 5/5 | yes | 13.7 |
| 2014 | Steve Smith | WR | 121.0 | 0.42 | 4/5 | TRAP | 13.6 |
| 2014 | Cecil Shorts | WR | 124.2 | 0.46 | 5/5 | TRAP | 8.9 |
| 2015 | Ryan Tannehill | QB | 89.1 | 0.44 | 3/5 | TRAP | 15.8 |
| 2015 | Matthew Stafford | QB | 94.6 | 0.53 | 5/5 | yes | 17.9 |
| 2015 | Eli Manning | QB | 105.9 | 0.55 | 1/5 | TRAP | 17.5 |
| 2015 | Philip Rivers | QB | 113.3 | 0.42 | 1/5 | TRAP | 17.5 |
| 2015 | Cam Newton | QB | 119.1 | 0.58 | 2/5 | yes | 23.8 |
| 2015 | Joe Flacco | QB | 146.0 | 0.65 | 4/5 | TRAP | 15.8 |
| 2015 | Jay Cutler | QB | 155.7 | 0.44 | 2/5 | TRAP | 14.4 |
| 2015 | Joique Bell | RB | 80.5 | 0.64 | 5/5 | TRAP | 8.1 |
| 2015 | Darren McFadden | RB | 84.6 | 0.54 | 2/5 | yes | 11.9 |
| 2015 | Fred Jackson | RB | 149.9 | 0.70 | 3/5 | TRAP | 5.0 |
| 2015 | Matt Asiata | RB |  | 0.54 | 3/5 | TRAP | 2.9 |
| 2015 | Jason Witten | TE | 83.7 | 0.66 | 4/5 | TRAP | 10.1 |
| 2015 | Delanie Walker | TE | 98.0 | 0.54 | 4/5 | yes | 16.3 |
| 2015 | Heath Miller | TE |  | 0.63 | 5/5 | TRAP | 8.5 |
| 2015 | Jermaine Gresham | TE |  | 0.45 | 4/5 | TRAP | 3.6 |
| 2015 | Mychal Rivera | TE |  | 0.46 | 1/5 | TRAP | 4.7 |
| 2015 | Anquan Boldin | WR | 97.3 | 0.75 | 5/5 | TRAP | 12.0 |
| 2015 | Eric Decker | WR | 105.3 | 0.44 | 4/5 | yes | 16.7 |
| 2016 | Carson Palmer | QB | 83.8 | 0.61 | 2/5 | TRAP | 15.7 |
| 2016 | Blake Bortles | QB | 86.1 | 0.52 | 3/5 | TRAP | 16.2 |
| 2016 | Eli Manning | QB | 93.3 | 0.41 | 2/5 | TRAP | 13.5 |
| 2016 | Matthew Stafford | QB | 118.6 | 0.45 | 4/5 | yes | 17.2 |
| 2016 | Jameis Winston | QB | 123.4 | 0.48 | 2/5 | TRAP | 15.3 |
| 2016 | Andy Dalton | QB | 132.7 | 0.53 | 1/5 | TRAP | 15.9 |
| 2016 | Matt Ryan | QB | 146.5 | 0.43 | 1/5 | yes | 21.5 |
| 2016 | Ryan Fitzpatrick | QB | 151.1 | 0.46 | 2/5 | TRAP | 9.4 |
| 2016 | Chris Ivory | RB | 84.1 | 0.51 | 4/5 | TRAP | 8.0 |
| 2016 | T.J. Yeldon | RB | 93.7 | 0.42 | 5/5 | TRAP | 9.0 |
| 2016 | Zach Ertz | TE | 88.2 | 0.53 | 4/5 | yes | 13.1 |
| 2016 | Jason Witten | TE | 151.2 | 0.42 | 3/5 | TRAP | 10.0 |
| 2016 | Jordan Matthews | TE |  | 0.68 | 2/5 | yes | 12.2 |
| 2016 | Anquan Boldin | WR |  | 0.44 | 3/5 | TRAP | 10.8 |
| 2017 | Jameis Winston | QB | 82.4 | 0.45 | 2/5 | TRAP | 14.4 |
| 2017 | Kirk Cousins | QB | 86.3 | 0.48 | 3/5 | yes | 16.7 |
| 2017 | Cam Newton | QB | 89.9 | 0.56 | 2/5 | yes | 18.6 |
| 2017 | Ben Roethlisberger | QB | 101.0 | 0.65 | 1/5 | yes | 17.3 |
| 2017 | Philip Rivers | QB | 108.7 | 0.42 | 0/5 | yes | 16.8 |
| 2017 | Dak Prescott | QB | 112.8 | 0.41 | 2/5 | yes | 15.9 |
| 2017 | Matthew Stafford | QB | 116.5 | 0.46 | 3/5 | yes | 16.2 |
| 2017 | Joe Flacco | QB |  | 0.40 | 1/5 | TRAP | 11.6 |
| 2017 | Blake Bortles | QB |  | 0.40 | 4/5 | TRAP | 15.2 |
| 2017 | Frank Gore | RB | 86.1 | 0.64 | 5/5 | yes | 10.9 |
| 2017 | LeGarrette Blount | RB | 91.9 | 0.44 | 4/5 | TRAP | 6.6 |
| 2017 | Matt Forte | RB | 132.6 | 0.54 | 5/5 | TRAP | 9.9 |
| 2017 | Latavius Murray | RB | 154.4 | 0.64 | 5/5 | TRAP | 9.8 |
| 2017 | Jerick McKinnon | RB |  | 0.52 | 2/5 | yes | 10.9 |
| 2017 | Kenny Britt | WR | 136.2 | 0.46 | 3/5 | TRAP | 4.8 |
| 2019 | Jared Goff | QB | 81.5 | 0.82 | 4/5 | TRAP | 14.8 |
| 2019 | Tom Brady | QB | 114.6 | 0.70 | 3/5 | TRAP | 16.4 |
| 2019 | Philip Rivers | QB | 116.1 | 0.47 | 2/5 | TRAP | 14.3 |
| 2019 | Dak Prescott | QB | 127.2 | 0.57 | 2/5 | yes | 20.9 |
| 2019 | Kirk Cousins | QB | 130.7 | 0.45 | 4/5 | TRAP | 15.9 |
| 2019 | Mitchell Trubisky | QB | 139.2 | 0.57 | 4/5 | TRAP | 13.3 |
| 2019 | Kenyan Drake | RB | 82.9 | 0.47 | 3/5 | yes | 15.2 |
| 2019 | LeSean McCoy | RB | 90.8 | 0.44 | 3/5 | TRAP | 8.8 |
| 2019 | Jordan Howard | RB | 103.7 | 0.59 | 4/5 | TRAP | 12.4 |
| 2019 | Peyton Barber | RB | 131.3 | 0.45 | 3/5 | TRAP | 7.2 |
| 2019 | Adrian Peterson | RB | 133.1 | 0.45 | 2/5 | TRAP | 9.5 |
| 2019 | Dion Lewis | RB | 142.9 | 0.52 | 3/5 | TRAP | 4.3 |
| 2019 | Austin Hooper | TE | 95.4 | 0.48 | 4/5 | yes | 14.7 |
| 2019 | Eric Ebron | TE | 117.5 | 0.69 | 4/5 | TRAP | 7.9 |
| 2019 | Trey Burton | TE | 152.4 | 0.41 | 2/5 | TRAP | 2.8 |
| 2019 | Kyle Rudolph | TE | 154.9 | 0.43 | 4/5 | TRAP | 7.6 |
| 2019 | Jimmy Graham | TE |  | 0.48 | 4/5 | TRAP | 6.3 |
| 2019 | Larry Fitzgerald | WR | 106.5 | 0.51 | 4/5 | TRAP | 11.0 |
| 2019 | Corey Davis | WR | 110.8 | 0.63 | 3/5 | TRAP | 7.7 |
| 2020 | Phillip Lindsay | RB | 83.8 | 0.48 | 4/5 | TRAP | 6.0 |
| 2020 | Adrian Peterson | RB | 118.4 | 0.41 | 1/5 | TRAP | 7.8 |
| 2021 | James Conner | RB | 96.2 | 0.51 | 3/5 | yes | 17.2 |
| 2021 | Kenyan Drake | RB | 102.9 | 0.58 | 4/5 | TRAP | 8.5 |
| 2021 | David Johnson | RB | 115.0 | 0.59 | 5/5 | TRAP | 6.1 |
| 2021 | J.D. McKissic | RB | 116.8 | 0.65 | 3/5 | TRAP | 11.6 |
| 2021 | Nyheim Hines | RB | 120.6 | 0.42 | 1/5 | TRAP | 6.6 |
| 2022 | Cordarrelle Patterson | RB | 91.4 | 0.47 | 2/5 | TRAP | 11.3 |
| 2022 | Darrell Henderson | RB | 111.9 | 0.42 | 3/5 | TRAP | 7.4 |
| 2022 | Antonio Gibson | RB | 114.7 | 0.71 | 5/5 | TRAP | 11.1 |
| 2023 | Devin Singletary | RB | 130.7 | 0.42 | 5/5 | TRAP | 9.8 |
| 2023 | Ezekiel Elliott | RB |  | 0.40 | 4/5 | TRAP | 10.1 |
| 2023 | Dalvin Cook | RB |  | 0.63 | 5/5 | TRAP | 2.6 |

New sleepers: 43 real, 97 traps (30.7% prec / 4.0% rec (43/140 flags, 1080 elites)).

Old stamp (late unproven): 24 real, 76 traps (24.0% prec / 2.2% rec (24/100 flags, 1080 elites)).

## What this means for the 2026 board

Spec ERA (z-scored volume + single-high rate + scheme×role) did **not** beat spec A on Brier or same-K precision. The 2026 board stays on role-only P(elite).

Artifacts: [`output/backtest.json`](../output/backtest.json), [`output/backtest_predictions.csv`](../output/backtest_predictions.csv).
