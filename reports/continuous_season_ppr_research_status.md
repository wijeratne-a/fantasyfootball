# Continuous Season-PPR Research Status

Generated 2026-08-28 07:06 UTC. Loop `season_ppr_research_loop_2026.08.28`. Scoring lock `ppr_8team_v1` hash `dae0e05e986e5fe0`. As-of `2026-08-28`.

## Direct status

| Question | Answer |
|---|---|
| Is the season-PPR forecast more accurate than the incumbent, proven by CI? | **No.** Incumbent prior×bins MAE **45.05**. Live ridge×bins **49.33**. No eligible candidate ran. |
| Is uncertainty calibrated at the displayed granularity? | **No.** `interval_status=uncalibrated` (P4 coverage failed). Not labeled confidence. |
| Which inputs are current / stale / empty? | Injuries 2026: **fetched_empty**. Depth charts: **stale_payload**. Empty injury is not health. |
| Did any change affect picks, or only the display board? | **Neither pick nor display identity swapped.** Research board shows ridge as live display and prior×bins as veteran incumbent side-by-side. |
| Did all tests pass? | Phase A pytest: **passed**. Integrity critical_fail=False. |

**Stop condition met:** No eligible candidate remains with a named failure mechanism and valid point-in-time data. No validated route to a more accurate season-PPR forecast exists with the current point-in-time data. This is an acceptable conclusion. Standards were not lowered.

## Benchmark (matched veterans)

| Arm | Season-PPR MAE | Isolated PPG MAE | Role |
|---|---:|---:|---|
| prior_ppg × bins | 45.05 | 3.064 | **incumbent** |
| ridge × bins | 49.33 | 3.263 | live display identity (worse) |
| v4 / v6a PPG | n/a (do not × bins-claim) | 2.846 / 2.776 | isolated PPG only; P2 season CI includes 0 |
| oracle games / oracle PPG | 29.40 / 27.55 | — | remaining-error floors |

Stable vs published lock: **True**. Drift: `none`. n=6534.

Four artifacts remain separate: rate, availability, season-PPR product, draft-decision titles. Slot-1 title 26.7% vs ADP 20.0% CI includes 0; pooled 9.2% vs 12.5% CI includes 0.

## Candidate registry

Status counts: {'rejected': 9, 'blocked': 6}

Eligible this run: **0**. The loop does not invent an experiment to stay busy.

Blocked (need new PIT data): charted routes replacing snap proxy; official 2026 depth-chart remap; college box scores; YBC/YAC decomposition; official injury score writes.

Rejected (do not retry): volume/efficiency/age on prior PPG; v4/v6a × bins; trees on frozen matrix; raw xFP; generic OC; vacated-volume shrink; hazard as fifth arm; conformal-as-confidence.

## Rookie program

College production ingested: **False**. 2026 board rows tagged years_exp=0 / unmatched / missing prior PPG: **58** (includes 2025 draftees still labeled 0 on the apply board — not a 2026-only draft class).

Draft-capital incumbent (historical first-year walk-forward pos×round mean season PPR): n=1463 MAE=50.18. Join of historical GSIS to draft_picks is incomplete, so this is close to a **position mean**. It is the **rookie incumbent definition**, not a claim that college data improved anything.

## Next action

Do not add collinear features to `EP_FEATURES`. Do not buy routes until overlap seasons, as-of snapshots, and cost are known. Do not synthesize 2026 injuries. Re-run `uv run ppr-engine season-ppr-research-loop --league 8` when a registry row is legitimately flipped to `eligible` with a PIT source.
