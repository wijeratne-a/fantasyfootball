# PPR Fantasy Historical Pattern Engine

Repeatable research pipeline: public nflverse play-by-play + 8-team PPR ADP → which variables actually predict elite PPR finishes → a cited 2026 draft rubric.

**League:** 8-team, 1QB / 2RB / 2WR / 2FLEX / 1TE, full PPR (1.0 PPR, 4-pt passing TD, 6-pt rush/rec TD).

**Reports (start here after a run):**

[`reports/executive_brief.md`](./reports/executive_brief.md) → [`volume_01_methods_and_sample.md`](./reports/volume_01_methods_and_sample.md) → [`volume_02_correlation_matrix.md`](./reports/volume_02_correlation_matrix.md) → [`volume_03_positional_deep_dives.md`](./reports/volume_03_positional_deep_dives.md) → [`volume_04_blueprint_traps_checklist.md`](./reports/volume_04_blueprint_traps_checklist.md) → [`volume_05_backtest.md`](./reports/volume_05_backtest.md) → [`volume_06_draft_score.md`](./reports/volume_06_draft_score.md) → [`audit.md`](./reports/audit.md)

## Setup

```bash
cd ppr-fantasy-engine
uv sync
```

## Run

```bash
uv run ppr-engine run              # ingest + analyze + backtest + 2026 board + reports
uv run ppr-engine ingest --refresh # re-download caches
uv run ppr-engine analyze
uv run ppr-engine backtest         # walk-forward P(elite) calibration
uv run ppr-engine draft-backtest   # DraftScore snake sims vs ADP-only
uv run ppr-engine apply-2026 --slot 1
uv run ppr-engine reports
uv run ppr-engine audit          # math vs theory vs data vs evaluation
```

Caches live in `data/cache/` (gitignored). HTTP fetches (ADP, coaches) use a labeled user agent and a hash cache, same discipline as the restaurant desk-research tool.

## What is public vs proxied

PFF win rates, official xFP, charted TPRR, and missed tackles forced are **not** scraped. Volume 1 and `reports/appendix_evidence_bank.csv` label every proxy (snap-based routes, homemade xFP, sack-rate OL).

## Outputs

- `reports/` — markdown volumes + evidence / player-season CSVs
- `output/analysis.json` — correlation tables, blueprints, traps
- `output/backtest.json` / `output/backtest_predictions.csv` — walk-forward holdout
- `output/audit.json` — bottleneck audit (calibration, baselines, archetypes)
- `output/draft_backtest.json` — snake-draft engine vs ADP-only
- `output/board_2026.csv` — 8-team ADP with P_model, P_market, mispricing, DraftScore
- `output/queue_2026.csv` — recommended picks for `--slot`
- `output/sleepers_2026.csv` — late ADP names that clear most non-negotiables
