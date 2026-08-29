# Universal player explainability

Generated 2026-08-25T20:43:07.456505+00:00 · scoring `dae0e05e986e5fe0` · n=5598 player-seasons (2011–2025, games≥8).

Research/reporting only. Does not write Spec A, DraftScore, slot policy, overlay, or `pick`.

## Part 3 — known-case gate

PASS.

- **Bijan Robinson 2025**: PASS. driver `role_rz_gap` (need `role_rz_gap`). TS=0.197 carry=0.640 RZ-ratio=0.781 snap_range=0.360 ΔPPG=1.23 catch=0.767 catchable=0.796 attr=unremarkable.
- **Kenneth Walker III 2025**: PASS. driver `role_change` (need `role_change`). TS=0.079 carry=0.464 RZ-ratio=0.638 snap_range=0.270 ΔPPG=-0.20 catch=0.861 catchable=0.889 attr=unremarkable.
- **Justin Jefferson 2025**: PASS. driver `efficiency_under` (need `efficiency_under`). TS=0.301 carry=0.005 RZ-ratio=1.108 snap_range=0.240 ΔPPG=-6.88 catch=0.592 catchable=0.669 attr=quarterback_or_scheme_uncatchable_share.

## Dominant driver mix

Full 8+ game pool (includes rotational/committee players):

{
  "role_change": 0.375,
  "normal_variance": 0.222,
  "efficiency_under": 0.175,
  "efficiency_over": 0.108,
  "volume": 0.08,
  "role_rz_gap": 0.04
}

Featured-role subset (mean snap share ≥ 0.70, n=1527). Role-change is ~0% here — committees live in the full pool, not among every-down players:

{
  "efficiency_under": 0.303,
  "efficiency_over": 0.234,
  "volume": 0.198,
  "normal_variance": 0.17,
  "role_rz_gap": 0.096
}

## Cohort × driver

`assign_cohort` is a *preseason* label. `dominant_driver` is *what actually happened*. They should not match 1:1.

{
  "veteran_role_change": {
    "n": 1626,
    "role_change": 0.343,
    "efficiency_under": 0.208,
    "normal_variance": 0.193
  },
  "te_hierarchy": {
    "n": 181,
    "role_change": 0.47,
    "normal_variance": 0.282,
    "efficiency_under": 0.122
  },
  "rb_committee": {
    "n": 70,
    "role_change": 0.243,
    "efficiency_over": 0.243,
    "role_rz_gap": 0.214
  },
  "rookie": {
    "n": 1045,
    "role_change": 0.45,
    "normal_variance": 0.252,
    "efficiency_under": 0.171
  },
  "veteran_stable": {
    "n": 608,
    "efficiency_over": 0.242,
    "efficiency_under": 0.194,
    "normal_variance": 0.192
  },
  "contingent_rb": {
    "n": 1226,
    "role_change": 0.48,
    "normal_variance": 0.25,
    "efficiency_under": 0.123
  }
}

- `veteran_role_change` is only 34% in-season `role_change` — preseason OC/QB/vacated flags are not the same as weekly snap oscillation.
- `te_hierarchy` is *not* an efficiency-gap cluster (12% `efficiency_under`); many TEs are rotational, so `role_change` is the mode.
- `rb_committee` is mixed (`role_change` / `efficiency_over` / `role_rz_gap`) — the cohort is well-named for preseason uncertainty, not for a single in-season driver.
- `veteran_stable` has the highest `efficiency_over` share among named cohorts — when role holds, conversion is the residual.

## Part 4 — interesting cases

- Efficiency surprises: `/Users/wijeratne/dev/ppr-fantasy-engine/output/player_explainability_efficiency_surprises.csv`
- Role-change magnitude: `/Users/wijeratne/dev/ppr-fantasy-engine/output/player_explainability_role_changes.csv`
- RZ vs volume divergence: `/Users/wijeratne/dev/ppr-fantasy-engine/output/player_explainability_rz_divergence.csv`
- Cohort × driver: `/Users/wijeratne/dev/ppr-fantasy-engine/output/player_explainability_cohort_rollup.csv`

Per-player writeups: `output/player_explainability/{player_id}_{season}.md`.

## 2026 in-progress

No 2026 weekly rows in `player_weeks` (cache through 2025). The module will pick them up after ingest once the season starts — nothing is fabricated.

## Part 5 — modeling-gap flags (candidates only)

Neither finding is production-ready. Both would still need walk-forward MAE, cohort, CI, championship sim, and `promotion.evaluate()`.

### Red-zone share as a distinct volume feature

{
  "n_workhorse_rb": 377,
  "n_rz_suppressed": 123,
  "share_rz_suppressed": 0.32625994694960214,
  "median_rz_vs_volume": 1.0012019230769231,
  "candidate": true
}

If workhorse RBs often see goal-line share well below carry share, `inside5_carry_share` / RZ share is a candidate for the next feature-engineering round (preseason-knowable only via OC/personnel priors — traveling OC profiles are already queued). Do not adopt from this diagnostic.

### Catchable rate as a QB-level modifier

{
  "n": 448,
  "mae_vs_qb_season": 0.04725038436641267,
  "mae_vs_receiver_career": 0.03149937112773305,
  "mae_vs_league": 0.06114041549922712,
  "follows_qb_more_than_receiver": false,
  "note": "If MAE vs QB-season is smaller than MAE vs receiver-career, catchable rate is a shared QB modifier."
}

On 448 WR/TE seasons with 50+ targets (2022–2025 FTN), MAE vs the receiver's own career catchable rate (0.031) is *smaller* than MAE vs the QB-season rate (0.047). Catchable rate does **not** currently look like a shared QB modifier that should skip the promotion gauntlet — it still has a receiver-specific component. Jefferson 2025 remains a QB/scheme case (`catchable` 0.669 vs league ~0.75) without implying every catchable residual is a QB effect.

FTN `is_catchable_ball` (2022+) is the labeled source. Pre-2022 remains `proxy_cp`.

## Data audit

See `output/explainability_data_audit.csv`. True slot/perimeter alignment is **paid (PFF)**; outputs use a labeled pass-location proxy. True routes are **paid (PFF)**; outputs use snap / on-field dropback proxies.

FTN attribution: FTN Data via nflverse (CC-BY-SA 4.0).
