# DraftScore availability weighting — scoping only

Scoring lock `ppr_8team_v1` / `dae0e05e986e5fe0`. Overlay `production=false`.

**This document does not recommend a change.** It does not modify `draft_score.py`. Folding `e_games` or `e_points` into pick priority would be a new model-design candidate and would need the five-part promotion bar plus `promotion.evaluate()` before any production write. That work is explicitly out of scope for the silent-fill evals task.

## Current behavior (confirmed from source)

`draft_score()` in `src/ppr_engine/draft_score.py`:

```
raw = α P_market + β (P_model × health_factor − P_market) + γ bonus + δ e_ppg_z
score = PosWeight × raw × roster_mult(...)
```

AST check (`silent_fill_evals.draftscore_uses_only_e_ppg_z`):

| Name in `draft_score()` | Used? |
|---|---|
| `e_ppg_z` (kw-only arg) | **yes** — this is δ |
| `e_games` | no |
| `e_points` | no |
| `prev_injury_out_weeks` | no |

`e_ppg_z` is computed in `points.attach_e_ppg_z` as a **within-position z-score of `e_ppg`**, clipped to ±2.5. It has zero dependence on `e_games`, `e_points`, or injury weeks.

`attach_draft_profile` does compute `e_points = e_ppg × e_games` for the display board, and it does attach `e_games` via `e_games_pooled`. Those columns are written to `board_2026_*.csv`. They are **not** passed into `draft_score()`.

`health_factor` is from `p_plays` (P(games ≥ 8) vs an ADP-rank typical). `assign_p_plays` does **not** use the injury-week bins. Only `assign_e_games` multiplies by the injury factor. So the injury fillna fix moved displayed season totals and did not move DraftScore.

Correlation on the current 8-team board (n=218): `e_ppg_z` vs `e_games` is **0.36**. Rate and availability are related but far from the same number.

Slot-1 recommended queue (`output/queue_2026_8.csv`) is unchanged by the injury fix, as previously disclosed: CMC → Jeanty → Olave → …

Jefferson: displayed `e_points` 176.4, DraftScore δ still `e_ppg_z` = 0.822.

## What changing this would mean (static, not implemented)

Two counterfactuals on the **current** (post-injury-fill) board, holding α/β/γ, `health_factor`, roster_mult, and empty-roster r1–3 PosWeight fixed, and replacing only the δ term (`δ = 0.10` in r1–3):

1. **Season-total:** δ × z(`e_points`) instead of δ × z(`e_ppg`).
2. **Blend:** δ × (0.5 z(`e_ppg`) + 0.5 z(`e_games`)).

Rank = descending `draft_score_r1_3`. `d_rank` < 0 means the player moves **up** the board (better pick priority).

### Injury-fix movers specifically

Using `output/injury_fillna_e_points_delta.csv` (73 players with `e_games` up > 0.5, 57 down > 0.5):

| Counterfactual | Up-movers (73) with \|Δ rank\| ≥ 5 | Down-movers (57) with \|Δ rank\| ≥ 5 |
|---|---:|---:|
| z(`e_points`) | 43 | 41 |
| 50/50 blend | 48 | 41 |

Most of the people the injury fix re-rated on the **display** board would also **reorder** if δ consumed availability. That is the gap: the board now shows a number the pick engine still ignores.

### Named players (z(`e_points`) vs current)

| Player | ADP | e_ppg | e_games | e_points | rank now | rank if z(e_points) | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Christian McCaffrey | 6.5 | 20.66 | 12.36 | 255.2 | 1 | 1 | 0 |
| Jahmyr Gibbs | 1.7 | 18.17 | 12.65 | 229.9 | 3 | 3 | 0 |
| Ja'Marr Chase | 3.9 | 16.23 | 14.23 | 231.0 | 9 | 8 | −1 |
| Justin Jefferson | 11.7 | 12.39 | 14.23 | 176.4 | 17 | 16 | −1 |
| Josh Allen | 33.5 | 19.81 | 14.28 | 283.0 | 84 | 131 | +47 |
| Cam Ward | 172.3 | 12.20 | 14.36 | 175.3 | 190 | 88 | −102 |

Jefferson barely moves: his rate z is already decent, and z(season total) is only a bit higher. The large moves are **not** the injury-bug veterans. They are:

- High-rate, already-healthy stars whose within-position **rate** z is more extreme than their **total** z (Allen: PPG z clipped at +2.33, season-total z 1.55 because other QBs also get ~14 games).
- Low-rate, high-games depth (Ward and similar) whose season total looks less terrible than their PPG.

A 50/50 blend is the same shape, slightly noisier on the named set (CMC 1→3, Jefferson 17→15).

## Tradeoff, stated plainly

**Rate-only (current).** Simpler. Stable under injury-feed quality issues — the exact class of bug this evals task is closing. DraftScore did not inherit the Jefferson unk haircut, which was a lucky consequence of the design, not a virtue of the fill. The displayed `e_points` can be trusted without changing who gets picked.

**Blended / season-total.** Uses the number the board now shows. Captures real availability differences (a 14-game WR vs a 10-game WR at the same PPG). Reopens exposure to silent-fill risk on whatever availability feature is folded in, unless that feature is built with matched-row markers and monotonicity checks from day one. Also reopens QB/TE scaling: season total is dominated by games × a high PPG floor, which is why Allen/Ward move tens of ranks.

Neither is a bugfix. Rate-only is a product choice that is internally consistent. Blended is a different product.

## Explicit next step if pursued

Treat this as a **new model-design candidate**, not a patch:

1. Isolated metric: walk-forward decision-relevant score (not just MAE of e_games).
2. Cohort breakdown (QB vs skill, rookies, injury bins).
3. Bootstrap CIs on the decision metric.
4. Championship-simulation gate vs current DraftScore.
5. Board-disruption cost (the table above is the first look: 43/73 injury up-movers would move ≥5 ranks under z(e_points)).

Then `promotion.evaluate()`. Fail-closed. Do not write `draft_score.py` until that returns promotable.

Until that task is scheduled, leave δ = `e_ppg_z`.
