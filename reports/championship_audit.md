# Championship-probability draft engine audit

*Generated 2026-08-16 21:27 UTC · seasons 2011–2025 · 8-team · 400 MC draws · seed 2026*

## Experiment manifest

| Field | Value |
|---|---|
| `artifact` | championship_audit |
| `league_size` | 8 |
| `slots_evaluated` | [1, 2, 3, 4, 5, 6, 7, 8] |
| `target_slot` | None |
| `seasons` | 2011–2025 (n=15) |
| `opponent_population` | adp_greedy |
| `draft_picker` | engine_shipped |
| `candidate_window_config` | r1-3:+8; r4-7:+12 mis>=0.15 p>=0.4; r8:+16; turn late slack from SLOT_PROFILES |
| `playoff_format` | bracket_w15_sf_w16_17 |
| `weekly_outcome_mode` | monte_carlo |
| `mc_draws` | 400 |
| `random_seed` | 2026 |
| `replacement_ppg_source` | leave_one_year_hist |
| `metric_definition` | title_probability |
| `tested_variable` | None |
| `production` | False |


## Verdict

**No — the engine does not raise championship probability overall.** MC P(title) 11.3% vs ADP 12.5% (Δ -0.011) vs ADP-greedy opponents. A strategy that only (or does not even) beat deterministic ADP is **baseline-beating only**, not championship-maximizing.

Playoff format used: `bracket_w15_sf_w16_17` (bracket, 4 teams, SF weeks [15], champ weeks [16, 17]).

### Follow recommendation by slot (ADP-greedy field)

| Slot | Follow | ΔP(title) | 95% bootstrap CI | Reason |
|---:|---|---:|---|---|
| 1 | **engine** | +0.049 | [-0.083, 0.173] | point ΔP(title)=+0.049 and playoff Δ=+0.136 but CI includes 0; n=15 years |
| 2 | **hybrid** | +0.005 | [-0.044, 0.056] | ΔP(title)=+0.005 (CI -0.044 to 0.056); evidence too thin to override ADP |
| 3 | **hybrid** | -0.001 | [-0.100, 0.096] | ΔP(title)=-0.001 (CI -0.100 to 0.096); evidence too thin to override ADP |
| 4 | **adp** | -0.044 | [-0.182, 0.074] | point ΔP(title)=-0.044; CI includes 0; n=15 years |
| 5 | **engine** | +0.046 | [-0.028, 0.125] | point ΔP(title)=+0.046 and playoff Δ=+0.127 but CI includes 0; n=15 years |
| 6 | **adp** | -0.025 | [-0.131, 0.079] | point ΔP(title)=-0.025; CI includes 0; n=15 years |
| 7 | **adp** | -0.030 | [-0.152, 0.089] | point ΔP(title)=-0.030; CI includes 0; n=15 years |
| 8 | **adp** | -0.089 | [-0.221, 0.059] | point ΔP(title)=-0.089; CI includes 0; n=15 years |

## Reproducibility

```bash
uv run ppr-engine championship-audit --league 8
uv run ppr-engine apply-2026 --slot 1 --league 8
```

- Seed: `2026` (`CHAMPIONSHIP_SEED`)
- MC draws (main): `400`; fast (ablations/opponents): `120`
- Window: 2011–2025 (15 holdout seasons)
- Inputs: cached nflverse + FFC 8-team PPR ADP; `output/backtest_predictions.csv` (walk-forward spec A)
- Artifacts: `output/championship_*.csv`, `output/championship_audit.json`, `reports/championship_audit.md`
- Spec A is frozen and was not refit.

8-team snake, 15 rounds, skill positions only. Playoff format `bracket_w15_sf_w16_17`: 4 teams, semifinal weeks [15], championship weeks [16, 17], mode=bracket. Monte Carlo 400 weekly draws: X=I*max(0, mu+eps) with position residual and games/17 play probability; realized season PPG is mu after rosters are fixed. Opponents default ADP-greedy; robustness uses softmax ADP-distance and an adversarial engine. Picker uses DraftScore + blended static/dynamic VORP. Spec A is frozen.

## Objective alignment

| Layer | What it maximizes | Championship? |
|---|---|---|
| Spec A `p_model` | Walk-forward P(elite \| role) | No — frozen diagnostic |
| `e_ppg` | Ridge E[PPG \| eligible] | Small δ term only |
| DraftScore | αP_market + β mispricing + γ bonus + δ z(e_ppg) | Heuristic |
| `pick_objective` | DraftScore + blended static/dynamic VORP − bye cluster | Proxy |
| This audit | Monte Carlo P(title) under configured playoff format | **Yes (evaluation only)** |

The picker still does **not** maximize championship probability at pick time. This file evaluates the shipped heuristic under a title simulator.

## Championship simulation validation

- H2H: circle-method 14 weeks, ties = 0.5, seed = wins then points-for (`championship.py`).
- Default title: **bracket** week-15 semis (1v4, 2v3; higher seed wins ties), weeks 16–17 cumulative championship. Not max 15–17 among qualifiers.
- Lineup: 1 QB / 2 RB / 2 WR / 1 TE / 2 FLEX (RB/WR/TE only). **No DST/K in the draft or base sim.**
- Byes applied; missing bye → available every week.
- Leakage: picker uses walk-forward `p_elite_a`, lagged features, `e_ppg` fit on earlier seasons. Realized PPG is used only after rosters are fixed, as weekly μ. Injury **week** timing is not modeled; P(play) = games/17 (ex-post volume).
- Weekly noise: position residual σ in `WEEKLY_SIGMA`; not a fitted copula. Teammate correlation is **off**.
- n=15 years is small for a tail event. Wilson and year-block bootstrap CIs are wide. State that plainly.

## Results — engine vs ADP (ADP-greedy opponents)

| Picker | P(title) | P(playoff) | P(semifinal) | P(title\|PO) | RS win% | Starter EV | Elites | LW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Engine | 11.3% | 51.1% | 51.1% | 14.7% | 50.3% | 114.7 | 6.89 | 1.44 |
| ADP | 12.5% | 50.1% | 50.1% | 15.5% | 50.0% | 116.6 | 7.02 | 1.23 |

Year-block bootstrap ΔP(title) is in `output/championship_backtest_summary.csv`. Elites / league-winners / total bench points are **diagnostics**, not the objective.

### By draft slot

| Slot | Profile | Eng P(title) | ADP P(title) | Δ | CI lo | CI hi | Eng P(PO) | ADP P(PO) | Eng RS% | ADP RS% | Eng EV | ADP EV |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | early | 18.5% | 13.7% | +0.049 | -0.083 | 0.173 | 68.7% | 55.1% | 58.1% | 52.1% | 120.2 | 118.3 |
| 2 | early | 10.7% | 10.1% | +0.005 | -0.044 | 0.056 | 54.2% | 50.3% | 51.6% | 47.9% | 113.7 | 114.3 |
| 3 | early | 9.7% | 9.7% | -0.001 | -0.100 | 0.096 | 49.5% | 42.3% | 50.2% | 46.7% | 113.4 | 112.3 |
| 4 | early | 11.0% | 15.4% | -0.044 | -0.182 | 0.074 | 46.9% | 47.5% | 49.4% | 50.9% | 113.6 | 117.3 |
| 5 | early | 11.1% | 6.5% | +0.046 | -0.028 | 0.125 | 53.4% | 40.6% | 50.9% | 45.6% | 115.3 | 113.6 |
| 6 | turn | 10.2% | 12.7% | -0.025 | -0.131 | 0.079 | 48.6% | 51.5% | 48.8% | 49.8% | 113.3 | 118.8 |
| 7 | turn | 9.6% | 12.6% | -0.030 | -0.152 | 0.089 | 42.5% | 54.2% | 45.9% | 52.0% | 113.4 | 118.1 |
| 8 | turn | 10.1% | 19.0% | -0.089 | -0.221 | 0.059 | 44.9% | 58.9% | 47.4% | 54.7% | 114.4 | 120.2 |

Standing percentiles (engine, 1 = first): see `stand_p10/p50/p90` on the slot CSV. P(top-2 playoff-week scoring) is among all eight teams in configured playoff weeks.

## Opponent robustness

If the edge exists only vs deterministic ADP-greedy, it is **not** a real-world championship edge.

| Opponent | Eng P(title) | ADP P(title) | Δ | Eng P(PO) | ADP P(PO) | n |
|---|---:|---:|---:|---:|---:|---:|
| adp | 11.3% | 12.5% | -0.011 | 51.1% | 50.1% | 120 |
| adp_value | 9.7% | 10.3% | -0.006 | 45.9% | 44.0% | 240 |
| human | 12.5% | 12.0% | +0.005 | 53.4% | 49.2% | 240 |
| market | 12.4% | 9.3% | +0.031 | 52.0% | 40.9% | 240 |
| adversarial | 9.8% | 16.3% | -0.065 | 45.6% | 56.6% | 120 |

## DST/K sensitivity (same mean streamer + independent noise)

Identical DST+K mean for every team; independent weekly noise only.

With DST+K noise: engine P(title) 11.5% vs ADP 12.8%. DST/K are **not** in DraftScore.

## Rule ablations (ADP-greedy field)

| Rule | Eng P(title) | Δ vs shipped | Δ vs ADP | P(PO) | RS win% | Starter EV |
|---|---:|---:|---:|---:|---:|---:|
| shipped | 11.3% | +0.000 | -0.011 | 51.1% | 50.3% | 114.7 |
| wr2_before_rb3_off | 11.0% | -0.004 | -0.015 | 50.9% | 50.3% | 114.6 |
| wr2_before_rb3_r4_5 | 11.1% | -0.003 | -0.014 | 51.6% | 50.4% | 114.7 |
| late_slack_20 | 10.2% | -0.012 | -0.023 | 50.0% | 50.1% | 115.3 |
| late_slack_12 | 11.2% | -0.001 | -0.012 | 51.8% | 50.6% | 114.9 |
| no_slot_profile | 11.4% | +0.000 | -0.011 | 51.2% | 50.7% | 115.2 |
| rb_stack_off | 11.0% | -0.004 | -0.015 | 50.7% | 50.1% | 114.5 |
| wr_flex_off | 10.9% | -0.005 | -0.016 | 49.7% | 49.8% | 114.7 |
| static_vorp | 11.8% | +0.004 | -0.007 | 54.5% | 52.1% | 115.9 |

## Turn-slot regret (slots 6–8, picks that differed from ADP-greedy while that slot lost on P(title))

Differing picks logged: 1623. Among seasons where engine P(title) < ADP: 782 pick-rows. Slots 6–8 subset: 362.

Root-cause counts (title-losing team-seasons, all slots): positional_allocation=306, candidate_window=258, roster_rule=107, irreducible_variance=38, qb_te_timing=36, reach_rule=34, health_event=3

Slots 6–8: positional_allocation=146, candidate_window=100, roster_rule=56, reach_rule=31, irreducible_variance=17, qb_te_timing=12

Do not retune global α/β/γ from this table alone. Full pick log: `output/championship_regret_log.csv`.

## Expected-points audit

Holdout e_ppg RMSE 4.09 / MAE 3.18 (n=2254).

| Predictor | n | RMSE | MAE |
|---|---:|---:|---:|
| e_ppg | 2254 | 4.09 | 3.18 |
| prev_ppg | 1994 | 4.22 | 3.33 |
| positional_mean | 2254 | 4.48 | 3.57 |

e_ppg by position:
- QB: RMSE 3.89 (n=320)
- RB: RMSE 4.58 (n=765)
- TE: RMSE 3.59 (n=258)
- WR: RMSE 3.84 (n=911)

Keep e_ppg as a **small δ** until RMSE and championship P both improve out of sample. Do not put e_ppg in VORP; a prior experiment cut starter EV. **Dynamic next-pick VORP was tested and failed this walk-forward** (static VORP 11.8% title / 115.9 EV vs blended dynamic 11.3% / 114.7). Default `USE_DYNAMIC_VORP` is therefore **False**; the tables above were generated with the blend on.

## Top prioritized changes (≤5)

1. **Slot-4 and turn-slot regret-driven picker fixes** (positional_allocation + candidate_window dominate losses) — not another global weight grid.
2. **Keep opponent mix in the default eval** — engine is behind ADP-greedy overall, slightly ahead vs human/market, and badly behind vs an adversarial field.
3. **Do not raise δ(e_ppg)** until it beats `prev_ppg` RMSE *and* raises P(title). e_ppg RMSE 4.09 vs prev_ppg 4.22 is a small win only.
4. **Leave spec A frozen** unless regret shows P(elite) misfires as the loss source.
5. **DST/K remain a weekly module** — adding identical-mean streamer noise did not flip the title ranking.

## Do not change

- Spec A features / 0.75 short-sample haircut / no `prev_ppg` in the logit.
- TradeValue and weekly coverage in primary DraftScore.
- Using same-K top-N vs ADP as the objective.
- Dynamic VORP as the default (failed vs static on this championship walk-forward).
- Raising late ADP slack back to 20 (hurt title rate).

## Direct decision

Layer 1 is **which policy family** (`SLOT_FOLLOW` in config). Layer 2 is the **live per-pick dispatcher** (`uv run ppr-engine pick`): Engine vs ADP among remaining players, with a measurable override rule. See [`pick_dispatch.md`](./pick_dispatch.md).

### Layer 1 — slot family

- **Slot 1:** follow **engine**. point ΔP(title)=+0.049 and playoff Δ=+0.136 but CI includes 0; n=15 years. Live cards: `output/pick_cards_slot1.csv`.
- **Slot 2:** follow **hybrid**. ΔP(title)=+0.005 (CI -0.044 to 0.056); evidence too thin to override ADP. Start ADP; ENGINE_OVERRIDE only if all five gates pass.
- **Slot 3:** follow **hybrid**. ΔP(title)=-0.001 (CI -0.100 to 0.096); evidence too thin to override ADP. Start ADP; ENGINE_OVERRIDE only if all five gates pass.
- **Slot 4:** follow **ADP**. Elite-TE grid: no-reach `te_force` is −0.9pp vs ADP; the old in-window reach (+2.3pp vs ADP) fails the human-field floor (−2.2pp). Do not force McBride-style reaches.
- **Slot 5:** follow **engine**. point ΔP(title)=+0.046 and playoff Δ=+0.127 but CI includes 0; n=15 years.
- **Slot 6:** follow **engine with no-reach TE *preference*** (pre-draft top-2, p_model ≥ 0.70, ADP ≤ pick, r1–4). Boosts eligible TE by `TE_PREFER_MULT` (1.08); does **not** lock out RB/WR. Grid force-lock was +1.0pp vs ADP (CI includes 0; human +6.7pp). Weak preference, not a forced pick.
- **Slot 7:** follow **ADP**. Best grid cell `tight_window` is still −0.6pp vs ADP (CI includes 0).
- **Slot 8:** follow **ADP**. Best grid cell still −4.3pp vs ADP. Engine improved vs shipped (+7.2pp) but not vs the market.

Slots 4 and 6 come from the TE-tier grid, not the original championship slot row (which had slot 6 as ADP).

### Layer 2 — slot 1 per-pick rule

At your seat, default is Engine. Same name as ADP → `CONSENSUS`. If they differ, take Engine unless the pick is illegal, a bad reach, or a zero-RB/WR floor miss → then `FOLLOW_ADP`. If Engine will still be there next turn and ADP fills a need now → `FOLLOW_ADP` (wait). Survival is ADP-greedy rank ≤ `next_pick_gap - 1`.

Worked 2026 example, pick 33 (round 5, roster 2 RB / 1 WR / 1 TE): `ENGINE_OVERRIDE` Tetairoa McMillan. Kyren/Skattebo blocked by WR-before-RB3. Max ADP reach 45. Next pick 48.

Vs non-ADP opponents: see the robustness table. If ΔP(title) is ≤0 except vs `adp`, do **not** claim the queue is championship-maximizing in a human room.

