# Volume 1 — Methods and Sample

Scoring system, dataset filters, and every proxy that stands in for a paywalled metric. Claims in later volumes that depend on a proxy are marked in [`appendix_evidence_bank.csv`](./appendix_evidence_bank.csv).

## League and scoring

- **League:** 8-team, 1 QB, 2 RB, 2 WR, 2 FLEX, 1 TE.
- **Scoring:** 1.0 PPR; 4 points per passing TD; 6 rush / 6 receiving TD; 1 point per 25 pass yards; 1 per 10 rush/rec yards; −2 interception; −2 fumble lost; 2-point conversions worth 2.
- **Elite finish:** top 12 QB, top 24 RB, top 24 WR, top 12 TE by **PPG**, minimum 8 games, regular season only.
- **League winner:** elite finish **and** 8-team PPR ADP outside the top 80 (or unmatched / undrafted). In a ~15-round 8-team draft that is rounds 11+ or the waiver wire.
- **Window:** 2010–2025 for patterns; rubric applied to **2026** ADP.

## Sample counts

| Pos | Player-seasons | Eligible (≥8 GP) | Elite | League winners | ADP matched |
|---|---:|---:|---:|---:|---:|
| QB | 1213 | 560 | 192 | 100 | 377 |
| RB | 2673 | 1513 | 384 | 103 | 954 |
| WR | 3563 | 2134 | 384 | 94 | 1075 |
| TE | 1985 | 1058 | 192 | 116 | 303 |

ADP match rate is the share of player-seasons we could join to Fantasy Football Calculator 8-team PPR ADP by normalized name and position. Unmatched ADP is treated as undrafted for the league-winner flag.

## Variable matrix — what is measured vs proxied

| Requested variable | What we used | Evidence |
|---|---|---|
| Target / air-yards share, RZ and inside-5, 2-minute, backfield share | nflverse PBP | E002 |
| TPRR, route participation, YPRR | Offense snap % × team dropbacks | E004 (proxy) |
| xFP / FPOE | Homemade from cp, xyac, yardline TD curve | E005 (proxy) |
| PROE / pace | nflfastR `pass_oe`, plays/game | E003 |
| OL PFF win rates | Sack rate, hit rate, rush EPA; YoY sack-rate drop = “upgrade” | E006 (proxy) |
| MTF / YAC after contact | NGS RYOE, YACOE, PBP YAC/rec, explosive rate | E007 (proxy) |
| New HC / OC | Lee Sharpe coaches.csv (HC reliable; OC often missing) | E008 |
| Vacated targets/touches, QB change | Roster YoY + primary passer by attempts | E010 |
| SoS / Vegas / W15–17 | Realized DVP; schedule `total_line` / `spread_line` | E011 |
| 8-team ADP | FFC public API `teams=8` PPR | E009 |

## Correlation method

For each position, among player-seasons with ≥8 games, we compute:

1. Point-biserial *r* of the predictor vs the elite-finish dummy.
2. Spearman *r* vs PPG (robustness).
3. A **0–10 score** = `min(10, |r| / 0.50 × 10)` so |r| = 0.50 is a 10. With n ≈ 60–120, treat anything under ~3/10 as noise unless the positional test agrees.
4. Fisher 95% interval on the point-biserial *r*.

Lagged features (`prev_*`) are year t−1. Offseason flags (new HC, vacated share, new QB, OL upgrade) are contemporaneous with season t — they are knowable on draft weekend.

## What this is not

Not PFF. Not a projection model. Not Superflex or dynasty. Small-n correlations will move if you add a sixth season. Re-run `uv run ppr-engine run --refresh` after ADP boards settle.
