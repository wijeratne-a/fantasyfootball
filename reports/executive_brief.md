# Executive Brief — PPR Historical Pattern Engine

*Generated 2026-08-16 19:44 UTC · seasons 2010–2025 · apply 2026*

This is the entry point to a five-volume, cited retrospective of elite full-PPR finishes (QB/TE top-12, RB/WR top-24, min 8 games) and an 8-team draft rubric. Scoring is **1.0 PPR, 4-point passing TDs, 6-point rushing/receiving TDs**. ADP and league-winners are **8-team PPR** (1QB / 2RB / 2WR / 2FLEX / 1TE); a league winner is an elite finish with ADP outside the top 80.

**Full package**

| File | Contents |
|---|---|
| [`volume_01_methods_and_sample.md`](./volume_01_methods_and_sample.md) | Scoring, sample n, proxies, limitations |
| [`volume_02_correlation_matrix.md`](./volume_02_correlation_matrix.md) | 0–10 variable audit by position |
| [`volume_03_positional_deep_dives.md`](./volume_03_positional_deep_dives.md) | QB / RB / WR / TE tests |
| [`volume_04_blueprint_traps_checklist.md`](./volume_04_blueprint_traps_checklist.md) | Non-negotiables, traps, 2026 draft checklist |
| [`volume_05_backtest.md`](./volume_05_backtest.md) | Walk-forward holdout vs ADP |
| [`volume_06_draft_score.md`](./volume_06_draft_score.md) | DraftScore snake sims vs ADP-only |
| [`audit.md`](./audit.md) | Bottleneck audit: math vs theory vs data vs evaluation |
| [`appendix_player_seasons.csv`](./appendix_player_seasons.csv) | Elite and league-winner player-seasons |
| [`appendix_evidence_bank.csv`](./appendix_evidence_bank.csv) | Source, tier, proxy flags |

## Sample, in one paragraph

**QB**: 560 eligible seasons, 192 elite, 100 league winners, ADP matched on 377; **RB**: 1513 eligible seasons, 384 elite, 103 league winners, ADP matched on 954; **WR**: 2134 eligible seasons, 384 elite, 94 league winners, ADP matched on 1075; **TE**: 1058 eligible seasons, 192 elite, 116 league winners, ADP matched on 303.

## What actually predicts (top signal per position)

- **QB:** Prior-year PPG (7.5/10, r=0.3773); Prior-year xFP/G (7.2/10, r=0.3615); Prior-year carries (5.8/10, r=0.292)
- **RB:** Prior-year rushing yards (10.0/10, r=0.5134); Prior-year backfield touch share (10.0/10, r=0.5068); Prior-year PPG (10.0/10, r=0.5778)
- **WR:** Prior-year receptions (10.0/10, r=0.5179); Prior-year xFP/G (10.0/10, r=0.544); Prior-year targets (10.0/10, r=0.5021)
- **TE:** Prior-year target share (10.0/10, r=0.5212); Prior-year backfield touch share (10.0/10, r=0.5139); Prior-year PPG (10.0/10, r=0.5501)

## What is mostly noise

Environment variables (prior-year DVP / implied totals / late-season DVP) cluster at the bottom of the 0–10 table — easy schedules without volume do not mint elite PPR seasons. See Volume 2.

## 8-team implications

Only 8 QBs are locked into starting lineups and flex spots absorb RB/WR replaceability. The engine still ranks **production** predictors, then translates them: wait-on-QB is viable unless the player has a rushing floor; TE remains a binary; league-winners are true late/undrafted hits (ADP > 80), not 12-team mid-rounders.

## 2026 P(elite) sleeper snapshot

| Player | Pos | ADP | P_model | P_market | Δ |
|---|---|---|---|---|---|
| Patrick Mahomes | QB | 99.0 | 0.67 | 0.48 | +0.18 |
| Travis Kelce | TE | 107.5 | 0.64 | 0.50 | +0.14 |
| Harold Fannin Jr. | TE | 80.8 | 0.64 | 0.57 | +0.07 |
| Justin Herbert | QB | 104.3 | 0.63 | 0.44 | +0.19 |
| Matthew Stafford | QB | 83.2 | 0.59 | 0.55 | +0.05 |
| Dalton Schultz | TE | 155.7 | 0.58 | 0.36 | +0.23 |
| Trevor Lawrence | QB | 90.8 | 0.58 | 0.48 | +0.09 |
| Juwan Johnson | TE | 159.0 | 0.54 | 0.33 | +0.21 |
| Caleb Williams | QB | 101.1 | 0.54 | 0.48 | +0.05 |
| Dallas Goedert | TE | 113.1 | 0.50 | 0.47 | +0.03 |
| Jaxson Dart | QB | 105.2 | 0.49 | 0.37 | +0.13 |
| Bo Nix | QB | 119.7 | 0.49 | 0.34 | +0.15 |

## Limitations (read Volume 1 before trusting a 10/10)

- No PFF pass/run-block win rates, missed tackles forced, or official xFP/FPOE.
- TPRR / YPRR / route participation are snap-based proxies.
- Offensive coordinator changes are often missing from the public coaches file.
- n is small (about 60 QB/TE elite-eligible seasons, ~120 RB/WR). Correlation scores include n and a 95% interval in Volume 2.

Start with [Volume 1](./volume_01_methods_and_sample.md) if you need methods; skip to [Volume 4](./volume_04_blueprint_traps_checklist.md) if you are drafting this weekend; read [Volume 5](./volume_05_backtest.md) and [Volume 6](./volume_06_draft_score.md) before trusting the 2026 board; read [the bottleneck audit](./audit.md) before adding features.
