# Turn-slot R1–6 policy grid

*Generated 2026-08-16 21:42 UTC · slots [4, 6, 7, 8] · 15 policies · 120 MC draws · seed 2026*

Search is **positional sequence + TE timing + candidate-window width** in rounds 1–6. Spec A is frozen. Objective is Monte Carlo P(title) vs ADP-greedy opponents under `bracket_w15_sf_w16_17`. n=15 years; CIs are year-block bootstrap.

A policy is **shipped** only if it beats ADP by >0.5pp **and** beats the current engine on that slot. If nothing qualifies, keep following ADP at that slot.

## Decision

| Slot | Follow | Policy | P(title) | ADP P(title) | Δ vs ADP | 95% CI |
|---:|---|---|---:|---:|---:|---|
| 4 | **engine + te_force** | `te_force` | 19.1% | 15.1% | +3.9pp | [-7.6, +13.4] |
| 6 | **engine + te_force** | `te_force` | 14.2% | 12.7% | +1.6pp | [-11.3, +14.9] |
| 7 | **ADP** | best tried `tight_window` | 8.0% shipped | 13.1% | best Δ -0.6pp | [-11.0, +10.1] |
| 8 | **ADP** | best tried `wr_wr_wr3qb_tight` | 8.6% shipped | 20.1% | best Δ -4.3pp | [-18.4, +10.7] |

`te_force` takes an elite-TE (`p_model` ≥ 0.70, McBride/Kelce tier) in rounds 1–4 if that player is already in the ADP window. It is **not** a Kelce-in-round-1 reach. CIs include 0; n=15 seasons.

**Superseded for slots 4 and 6** by [`te_tier_grid.md`](./te_tier_grid.md): the slot-4 bump was the in-window reach (fails the human-field floor). Slot 4 now follows ADP. Slot 6 ships no-reach pre-draft top-2 only.

Slot 7 `tight_window` is the closest miss (−0.6pp vs ADP, +4.6pp vs shipped). Slot 8 `wr_wr` + WR3-before-QB + tight window is +7.2pp vs shipped but still −4.3pp vs ADP. Do **not** autopilot slots 7–8.

Hard RB/RB or WR/WR opens did **not** beat ADP on any of these slots. The failure was more TE-timing and window width than “always hero RB.”

## Full grid

| Slot | Policy | Eng P(title) | ADP | Δ ADP | CI lo | CI hi | Δ shipped | P(PO) Δ | Starter EV | Ship? |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | te_force | 19.1% | 15.1% | +3.9pp | -7.6 | +13.4 | +8.2pp | +22.9pp | 120.4 | yes |
| 4 | chalk_window | 12.7% | 15.1% | -2.4pp | -15.1 | +9.4 | +1.8pp | +9.1pp | 116.4 |  |
| 4 | rb_wr_te_block_chalk | 11.8% | 15.1% | -3.3pp | -14.0 | +6.9 | +0.9pp | +15.1pp | 117.5 |  |
| 4 | wr_wr | 11.6% | 15.1% | -3.5pp | -18.6 | +10.0 | +0.8pp | +0.8pp | 114.3 |  |
| 4 | rb_rb_te_block_tight | 11.6% | 15.1% | -3.6pp | -14.9 | +6.6 | +0.7pp | +5.2pp | 115.8 |  |
| 4 | wr_rb_te_force | 11.6% | 15.1% | -3.6pp | -18.1 | +8.7 | +0.7pp | +9.8pp | 114.6 |  |
| 4 | tight_window | 10.9% | 15.1% | -4.2pp | -17.3 | +7.2 | +0.1pp | +5.7pp | 115.6 |  |
| 4 | shipped | 10.8% | 15.1% | -4.3pp | -16.8 | +7.4 | +0.0pp | +7.5pp | 116.3 |  |
| 4 | te_block | 10.8% | 15.1% | -4.3pp | -17.1 | +7.3 | +0.0pp | +7.5pp | 116.3 |  |
| 4 | wr3_before_qb | 10.2% | 15.1% | -4.9pp | -18.4 | +6.4 | -0.6pp | +6.4pp | 116.0 |  |
| 4 | rb_wr | 10.2% | 15.1% | -4.9pp | -16.5 | +5.6 | -0.7pp | +9.4pp | 117.0 |  |
| 4 | wr_wr_wr3qb_tight | 10.1% | 15.1% | -5.0pp | -19.6 | +7.6 | -0.7pp | -6.1pp | 111.8 |  |
| 4 | rb_rb | 10.0% | 15.1% | -5.1pp | -17.8 | +6.1 | -0.8pp | -3.2pp | 114.0 |  |
| 4 | hero_rb_wr3 | 9.4% | 15.1% | -5.7pp | -18.3 | +5.2 | -1.4pp | -4.3pp | 113.7 |  |
| 4 | wr_rb | 7.9% | 15.1% | -7.2pp | -21.6 | +5.6 | -2.9pp | -2.6pp | 113.3 |  |
| 6 | te_force | 14.2% | 12.7% | +1.6pp | -11.3 | +14.9 | +4.8pp | +9.1pp | 116.4 | yes |
| 6 | wr_rb_te_force | 12.0% | 12.7% | -0.7pp | -13.6 | +11.9 | +2.6pp | -1.3pp | 113.2 |  |
| 6 | tight_window | 11.2% | 12.7% | -1.4pp | -12.1 | +9.9 | +1.8pp | +5.3pp | 116.1 |  |
| 6 | chalk_window | 10.8% | 12.7% | -1.9pp | -12.6 | +9.5 | +1.3pp | +0.4pp | 115.0 |  |
| 6 | rb_wr_te_block_chalk | 10.7% | 12.7% | -2.0pp | -12.5 | +8.8 | +1.2pp | +8.3pp | 115.5 |  |
| 6 | rb_rb_te_block_tight | 10.6% | 12.7% | -2.1pp | -13.1 | +7.8 | +1.2pp | +2.4pp | 115.8 |  |
| 6 | wr_wr_wr3qb_tight | 9.8% | 12.7% | -2.9pp | -14.3 | +7.6 | +0.3pp | +0.9pp | 112.1 |  |
| 6 | rb_wr | 9.7% | 12.7% | -2.9pp | -12.9 | +5.8 | +0.3pp | +1.9pp | 114.0 |  |
| 6 | wr_wr | 9.6% | 12.7% | -3.1pp | -15.2 | +7.7 | +0.1pp | -2.9pp | 112.3 |  |
| 6 | shipped | 9.4% | 12.7% | -3.2pp | -13.8 | +7.1 | +0.0pp | -2.6pp | 113.5 |  |
| 6 | wr_rb | 9.4% | 12.7% | -3.2pp | -14.2 | +7.9 | +0.0pp | -7.6pp | 112.6 |  |
| 6 | te_block | 9.4% | 12.7% | -3.2pp | -13.6 | +6.3 | +0.0pp | -2.6pp | 113.5 |  |
| 6 | wr3_before_qb | 9.4% | 12.7% | -3.2pp | -13.4 | +6.6 | +0.0pp | -2.4pp | 113.6 |  |
| 6 | rb_rb | 9.3% | 12.7% | -3.3pp | -13.2 | +5.7 | -0.1pp | -2.0pp | 113.4 |  |
| 6 | hero_rb_wr3 | 9.3% | 12.7% | -3.3pp | -12.8 | +5.4 | -0.1pp | -1.8pp | 113.4 |  |
| 7 | tight_window | 12.6% | 13.1% | -0.6pp | -11.0 | +10.1 | +4.6pp | -1.1pp | 115.7 |  |
| 7 | te_force | 12.3% | 13.1% | -0.8pp | -14.4 | +10.9 | +4.3pp | -0.9pp | 116.3 |  |
| 7 | wr_rb_te_force | 11.3% | 13.1% | -1.8pp | -15.5 | +10.3 | +3.3pp | -1.8pp | 114.9 |  |
| 7 | wr_wr_wr3qb_tight | 11.2% | 13.1% | -1.9pp | -13.1 | +9.0 | +3.2pp | -4.5pp | 114.7 |  |
| 7 | rb_rb_te_block_tight | 10.9% | 13.1% | -2.2pp | -11.7 | +8.2 | +2.9pp | -2.1pp | 115.6 |  |
| 7 | chalk_window | 10.9% | 13.1% | -2.2pp | -14.8 | +9.0 | +2.9pp | -7.3pp | 114.2 |  |
| 7 | rb_wr_te_block_chalk | 9.9% | 13.1% | -3.2pp | -15.3 | +7.8 | +1.9pp | -7.6pp | 113.9 |  |
| 7 | rb_wr | 9.1% | 13.1% | -4.1pp | -14.3 | +7.4 | +1.1pp | -6.3pp | 112.8 |  |
| 7 | wr_wr | 8.4% | 13.1% | -4.7pp | -17.1 | +7.4 | +0.4pp | -9.7pp | 112.5 |  |
| 7 | shipped | 8.0% | 13.1% | -5.1pp | -17.6 | +7.7 | +0.0pp | -15.1pp | 113.4 |  |
| 7 | te_block | 8.0% | 13.1% | -5.1pp | -17.9 | +6.4 | +0.0pp | -15.1pp | 113.4 |  |
| 7 | wr3_before_qb | 8.0% | 13.1% | -5.1pp | -17.9 | +7.3 | +0.0pp | -15.3pp | 113.2 |  |
| 7 | wr_rb | 7.9% | 13.1% | -5.2pp | -17.3 | +5.2 | -0.1pp | -7.3pp | 112.1 |  |
| 7 | rb_rb | 7.0% | 13.1% | -6.1pp | -17.6 | +4.4 | -1.0pp | -10.8pp | 113.0 |  |
| 7 | hero_rb_wr3 | 7.0% | 13.1% | -6.1pp | -17.6 | +4.3 | -1.0pp | -11.1pp | 112.8 |  |
| 8 | wr_wr_wr3qb_tight | 15.8% | 20.1% | -4.3pp | -18.4 | +10.7 | +7.2pp | +1.1pp | 116.0 |  |
| 8 | te_force | 15.5% | 20.1% | -4.6pp | -18.1 | +12.4 | +6.9pp | -5.9pp | 117.3 |  |
| 8 | tight_window | 15.2% | 20.1% | -4.9pp | -20.1 | +10.9 | +6.6pp | -2.6pp | 115.5 |  |
| 8 | wr_rb_te_force | 14.7% | 20.1% | -5.4pp | -19.4 | +11.1 | +6.2pp | -5.7pp | 116.2 |  |
| 8 | rb_rb_te_block_tight | 14.5% | 20.1% | -5.6pp | -20.1 | +8.4 | +5.9pp | -1.3pp | 115.7 |  |
| 8 | rb_wr_te_block_chalk | 14.1% | 20.1% | -6.1pp | -19.9 | +8.2 | +5.5pp | -4.8pp | 113.2 |  |
| 8 | chalk_window | 13.0% | 20.1% | -7.1pp | -22.8 | +7.4 | +4.4pp | -8.5pp | 113.3 |  |
| 8 | wr_wr | 10.4% | 20.1% | -9.7pp | -24.8 | +5.9 | +1.8pp | -10.8pp | 113.8 |  |
| 8 | rb_wr | 10.3% | 20.1% | -9.8pp | -24.4 | +5.6 | +1.7pp | -10.9pp | 114.4 |  |
| 8 | wr_rb | 9.9% | 20.1% | -10.2pp | -23.6 | +4.8 | +1.4pp | -11.3pp | 114.4 |  |
| 8 | shipped | 8.6% | 20.1% | -11.6pp | -26.4 | +3.3 | +0.0pp | -16.2pp | 113.9 |  |
| 8 | te_block | 8.6% | 20.1% | -11.6pp | -26.2 | +4.7 | +0.0pp | -16.2pp | 113.9 |  |
| 8 | wr3_before_qb | 8.6% | 20.1% | -11.6pp | -26.2 | +4.3 | +0.0pp | -16.2pp | 113.9 |  |
| 8 | rb_rb | 8.3% | 20.1% | -11.8pp | -25.7 | +2.2 | -0.2pp | -11.2pp | 114.5 |  |
| 8 | hero_rb_wr3 | 8.3% | 20.1% | -11.8pp | -25.5 | +2.7 | -0.2pp | -11.2pp | 114.5 |  |

## Do not change

- Spec A / P(elite) features.
- Putting e_ppg in VORP.
- Trade value or DST/K in DraftScore.

Artifacts: `output/turn_policy_grid.csv`, `output/turn_policy_grid.json`.

