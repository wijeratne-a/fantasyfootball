# Jefferson expected-PPR anomaly

Generated after the injury-week fillna fix. Scoring lock `ppr_8team_v1` / `dae0e05e986e5fe0`. Overlay `production=false`. Spec A feature set, DraftScore formula, slot policy, and `pick` are unchanged.

## Verdict

The 143.4 season total was **not** a join-zero of `e_points` itself, and P(elite) 82.8% was **not** a Spec A glitch. The contradiction was `e_games`: Jefferson’s 2025 Out-week count was missing (`NaN` → injury bin `unk`) after a 17-game season whose actual problem was `efficiency_under`, not availability.

| Object | Before | After | Changed? |
|---|---:|---:|---|
| `e_ppg` | 12.391 | 12.391 | no |
| `e_games` | 11.571 | 14.233 | **yes** |
| `e_points` = `e_ppg` × `e_games` | **143.4** | **176.4** | **yes** |
| Spec A P(elite) | 82.8% | 82.8% | no |
| P(plays) | 90.6% | 90.6% | no |
| `prev_injury_out_weeks` | NaN (`unk`) | 0 | **yes** |

Arithmetic check before the fix: 12.391 × 11.571 = 143.4. Same class of missing-vs-zero bug as the earlier RB touch-share fill, in a different column.

## Spec A vector that produced 82.8%

2026 `prev_*` is 2025 contemporaneous (apply-2026 overwrite). WR Spec A does **not** include PPG.

| Feature | Value |
|---|---:|
| `prev_target_share` | 0.301 |
| `prev_air_yards_share` | 0.386 |
| `prev_route_participation` | 0.942 |
| `next_man_target` | 0.011 |
| `prev_games` | 17 |
| `short_sample` | false |

`e_ppg` **does** use last year’s PPG: `prev_ppg` = 11.85 (2025 actual, 17 games, 201.5 season PPR), plus `prev_yprr` 1.83 and `career_year` 6. That is why `e_ppg` stays near 12.4 while Spec A still sees a WR1 role.

## Root cause

`features._injury_season` only emits players who appeared with a game-status designation (Out / IR / Q / D). Jefferson 2025 has two injury-table rows (weeks 13 and 15) with **null `report_status`** and practice-participation only, so he was absent from the aggregate. The left join left `injury_out_weeks` as NaN.

Availability then does `_bin_injury(NaN) → "unk"`. On the pre-fix WR table:

- cell (`WR`, `16+`, `4-7`) E[games] = 13.201
- inj factor `unk` = 0.877 → 13.201 × 0.877 = **11.57** (Jefferson)
- inj factor `0` = 1.15 (clip max) → 13.201 × 1.15 = **15.18** (Chase, listed Questionable once, never Out)

Never-listed was punished; listed-but-never-Out was boosted. That inverts the data: Jefferson’s 2025 explainability driver was `efficiency_under` (catch 0.592 vs catchable 0.669), not injury.

## Fix

`features._fillna_injury_weeks_covered_seasons`: for any season that has rows in the injuries feed, a player with no Out/IR (or any) listing is **0 weeks, not unknown**. Seasons with no injury rows at all stay NaN so `unk` still means “feed missing,” not “healthy.”

`prev_injury_out_weeks` is kept on `board_2026_8.csv` instead of being dropped, so this input is inspectable.

Tests: `tests/test_injury_join.py`.

## Board-wide before/after

`e_ppg`, P(elite), and P(plays) are unchanged for all 218 ADP-board players. Only `e_games` (and therefore `e_points`) moved.

- 73 players: `e_games` up more than 0.5
- 57 players: `e_games` down more than 0.5
- 88 players: flat within 0.5

Putting never-listed players into the `0` bin also **lowers** the healthy-bin multiplier (WR `0`: 1.15 → 1.078). Players who already had an explicit 0, including Chase and CMC, lose the old 1.15 clip. Jefferson and Chase now share the same games cell: **14.23**.

Largest `e_points` increases include Josh Allen (+49.3) and Trey McBride (+47.8). Largest decrease: CMC (−23.3). Full table: `output/injury_fillna_e_points_delta.csv`. Snapshot of the pre-fix board: `output/board_2026_8_before_injury_fillna.csv`.

DraftScore δ uses `e_ppg_z`, not `e_points`, so the pick-queue scoring layer did not move with this fix. Overlay remains `production=false`.

## Remaining genuine split (not a bug)

After the fix, Jefferson is no longer the lowest expected total among the ADP top 15 (Rashee Rice 149.8 and CeeDee Lamb 167.8 are lower). He is still below James Cook III (192.6, P(elite) 73.6%) and Chase Brown (191.4, P(elite) 83.5%) because **role probability and last-year PPG are different models**:

- Spec A: WR1 usage → high P(elite)
- `e_ppg` ridge: 11.85 prior PPG → 12.39 expected PPG × 14.23 games → 176.4

That coexistence is defensible and should be read that way, not blended into one number.

CSV labeling fix on this pass: `expected_ppg` is `e_ppg` (the numerator of `e_points`), not `exp_ppg` (prior PPG × health_factor).

## Cohort lean (not random noise)

The 73-up / 57-down split is **not** a wash across explainability cohorts. It is also **not** “the bug mainly hit rookies.” Two different groups moved for two different reasons. Table: `output/injury_fillna_cohort_lean.csv`.

Board base rates: P(e_games up > 0.5) = 33.5%, P(down > 0.5) = 26.1%.

### 1. The never-listed penalty hit NFL veterans, Jefferson’s class

Players who were absent from the 2025 game-status report (NaN → `unk` → 0.877 haircut) are the **up** movers. They concentrate in featured-veteran cohorts, not rookies:

| Cohort | n | Share up | Lift vs board | Mean Δe_games | Mean Δe_points |
|---|---:|---:|---:|---:|---:|
| veteran_stable | 23 | 43.5% | 1.30 | +0.90 | +12.2 |
| veteran_role_change | 50 | 40.0% | 1.20 | +0.80 | +10.2 |
| rb_committee | 7 | 71.4% | 2.13 | +0.97 | +13.5 |
| contingent_rb | 39 | 35.9% | 1.07 | +0.30 | +2.9 |
| year2_3_wr | 28 | 32.1% | 0.96 | +0.58 | +5.0 |
| rookie (pooled) | 58 | 24.1% | 0.72 | +0.07 | +0.9 |
| veteran_injury_return | 7 | 0% | 0 | 0 | 0 |

`veteran_injury_return` is a negative control: all seven had explicit 4+ Out weeks, were never in `unk`, and did not move. QBs as a position (not a tiny `qb_component` cell) were 51.7% up, mean +1.02 games — starters who play 16–17 games and rarely take a game-status listing.

ADP 1–12 is mixed because that round contained **both** groups: Gibbs / Bijan / Taylor / Jefferson recovered; Chase / JSN / St. Brown / CMC / Achane were already explicit-0 and lost the old 1.15 clip.

### 2. Pooled “rookie” looks down because unmatched draftees are still genuinely unknown

Split the 58-player rookie cohort:

| Slice | n | Share up | Share down | Mean Δe_games |
|---|---:|---:|---:|---:|
| Rookies with a 2025 NFL season (`matched_history`) | 31 | 45.2% | 22.6% | **+0.65** |
| Unmatched, no GSIS (2026 draftees and a few failed name joins) | 27 | 0% | 66.7% | **−0.60** |

Unmatched players still have `prev_injury_out_weeks = NaN`. That is a real unknown: there is no 2025 injury feed row to fill. They stay in `unk`. After fillna, `unk` is a sparse leftover and its multiplier got *more* punitive (WR `unk` 0.877 → 0.79), so those 27 names all moved down a fraction of a game. That is a side effect of shrinking the `unk` bin, not the original inversion.

Among the five large cohorts, up-vs-not is not a significant chi-square (p = 0.36). Down-vs-not is (p = 0.028), and that signal is this unmatched-rookie leftover. The full 10-cohort 3-way test looks significant (p = 0.008) mostly because of that slice plus tiny cells. The mechanistic split above is the thing to take into a draft, not a blanket “rookies were punished.”

### 3. 2025 explainability *driver* did not predict the shift

179 of 218 board names match a 2025 explainability row. Dominant driver vs up-mover: chi-square p = 0.88. `efficiency_under` lift = 0.96; `role_change` = 1.01; `role_rz_gap` = 1.32 (n = 20). The bug tracked **who appears on the injury report**, which is a listing process, not last year’s scoring-driver process. Jefferson being `efficiency_under` and also never-listed is coincidence of two true facts, not a cohort rule.

`assign_cohort` already did `inj.fillna(0)` for the veteran_injury_return gate, so the preseason cohort label was never inverted the way `e_games` was. The lean is in availability bins, not in the cohort taxonomy itself.
