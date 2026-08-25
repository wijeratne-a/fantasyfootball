# Baseline projection board and V3 residual gates

*Generated 2026-08-22 03:22 UTC · `projection_baseline_v3_2026.08.22_research` · scoring `dae0e05e986e5fe0`*

**Production stays unchanged.** V2 remains a research failure. This board uses the
only method that currently wins veteran MAE: shrunk prior PPG × expected games.

## Baseline (shipped research board)

`expected_ppg_active = shrunk prior PPG`
`expected_games = existing e_games cell model`
`expected_season_ppr = expected_ppg_active × expected_games`
`projection_method = prior_ppg_x_expected_games`

Walk-forward ALL: baseline season-PPR MAE **48.51**,
Spearman **0.67**.
Zero-change (raw prior × e_games) PPG MAE **3.06**;
shrunk baseline PPG MAE **3.08**.

## V3 residual gates (must beat ΔPPG = 0)

| Cohort | n | Residual MAE V3 | Residual MAE 0 | PPG MAE base | PPG MAE V3 | Points MAE base | Points MAE V3 | Apply |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ALL | 6534 | 3.03 | 3.06 | 3.08 | 3.27 | 48.51 | 49.89 | no |
| rookie | 13 | 3.57 | 3.57 | 3.07 | 3.07 | 34.87 | 34.87 | no |
| year2_3_wr | 877 | 2.94 | 2.93 | 3.12 | 3.37 | 47.09 | 48.35 | no |
| contingent_rb | 1753 | 3.06 | 3.10 | 3.06 | 3.24 | 46.67 | 48.14 | no |
| rb_committee | 78 | 4.67 | 4.67 | 4.03 | 4.03 | 88.14 | 88.14 | no |
| veteran_injury_return | 120 | 3.29 | 3.47 | 3.01 | 3.05 | 60.89 | 60.43 | no |
| veteran_role_change | 2345 | 2.98 | 3.04 | 3.01 | 3.17 | 48.31 | 49.40 | no |
| veteran_stable | 673 | 2.73 | 2.80 | 2.65 | 2.96 | 59.37 | 62.96 | no |
| te_hierarchy | 329 | 2.16 | 2.11 | 2.09 | 2.24 | 27.14 | 27.60 | no |
| qb_component | 221 | 4.93 | 4.83 | 6.17 | 6.37 | 53.67 | 54.50 | no |
| other | 125 | 3.39 | 3.40 | 3.54 | 3.59 | 43.26 | 43.92 | no |

Cohorts allowed to adjust the current board: **none**.
A cohort applies only if it beats zero-change residual MAE *and* improves PPG MAE *and* season-PPR MAE.

## 2026 baseline raw points (players with a prior)

| Player | Pos | ADP | Method | E[PPG] | E[G] | E[PPR] |
|---|---|---:|---|---:|---:|---:|
| Josh Allen | QB | 33.5 | prior_ppg_x_expected_games | 19.04 | 11.80 | 224.6 |
| Matthew Stafford | QB | 77.3 | prior_ppg_x_expected_games | 17.71 | 12.11 | 214.5 |
| Drake Maye | QB | 51.6 | prior_ppg_x_expected_games | 17.77 | 11.86 | 210.8 |
| Trevor Lawrence | QB | 92.7 | prior_ppg_x_expected_games | 17.22 | 11.80 | 203.1 |
| Dak Prescott | QB | 65.5 | prior_ppg_x_expected_games | 16.32 | 12.11 | 197.7 |
| Caleb Williams | QB | 88.9 | prior_ppg_x_expected_games | 16.60 | 11.86 | 196.9 |
| Christian McCaffrey | RB | 6.5 | prior_ppg_x_expected_games | 18.54 | 10.60 | 196.4 |
| Puka Nacua | WR | 3.1 | prior_ppg_x_expected_games | 17.82 | 11.00 | 196.1 |
| Jalen Hurts | QB | 80.5 | prior_ppg_x_expected_games | 16.31 | 11.80 | 192.4 |
| Bo Nix | QB | 114.0 | prior_ppg_x_expected_games | 15.96 | 11.86 | 189.4 |
| Justin Herbert | QB | 106.2 | prior_ppg_x_expected_games | 15.88 | 11.80 | 187.3 |
| Jared Goff | QB | 100.6 | prior_ppg_x_expected_games | 15.41 | 12.11 | 186.7 |

## 2026 starter value (research)

| Player | Pos | ADP | Starter value | E[PPR] |
|---|---|---:|---:|---:|
| Christian McCaffrey | RB | 6.5 | 37.2 | 196.4 |
| Puka Nacua | WR | 3.1 | 27.0 | 196.1 |
| Jonathan Taylor | RB | 7.4 | 22.3 | 181.5 |
| Trey McBride | TE | 28.7 | 21.1 | 158.9 |
| Jahmyr Gibbs | RB | 1.7 | 19.5 | 178.7 |
| Bijan Robinson | RB | 1.8 | 19.4 | 178.6 |
| Jaxon Smith-Njigba | WR | 5.4 | 12.5 | 181.6 |
| De'Von Achane | RB | 10.2 | 7.9 | 167.1 |
| Ja'Marr Chase | WR | 3.9 | 7.6 | 176.6 |
| Amon-Ra St. Brown | WR | 6.3 | 6.2 | 175.3 |
| James Cook III | RB | 12.6 | -10.4 | 148.9 |
| Josh Allen | QB | 33.5 | -12.0 | 224.6 |

## What this is not

- Not a DraftScore input.
- Not a replacement for `ppr-engine pick`.
- Championship MC is done: `reports/projection_championship.md`. Verdict `DO_NOT_MIX_INTO_DRAFTSCORE`.
- Not true-route TPRR/YPRR. Those remain the next data bottleneck for WR/TE/rookie cohorts.

## Next tests

1. True routes on year-2/3 WR and TE only.
2. Residual V3 only on role-change + injury-return if those gates ever flip.

