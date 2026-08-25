# Elite-TE tier / fall grid

*Generated 2026-08-17 02:42 UTC · slots [4, 6] · 10 policies · opponents ['adp', 'human', 'adversarial'] · 120 MC draws · seed 2026*

Question is **not** R1–6 opening ideology. That search already failed. This grid tests elite-TE **tier capture and cost discipline** at slots 4 and 6: pre-draft top-K vs raw P(elite), ADP fall of 0/2/4/6, RB+WR prerequisite, and route-hog archetype vs generic high-P(elite). Spec A is frozen. Objective is Monte Carlo P(title) under `bracket_w15_sf_w16_17`. n=15 years; CIs are year-block bootstrap and typically include 0.

A no-reach policy is **recommended** only if it beats ADP-greedy by >0.5pp **and** its human-field Δ is at least −1pp. Legacy in-window `te_force` (may reach inside slack) is reported but not preferred.

## Decision

| Slot | Follow | Policy | P(title) | ADP | Δ ADP | 95% CI | Human Δ | Adv Δ | No-reach? |
|---:|---|---|---:|---:|---:|---|---:|---:|---|
| 4 | **ADP** | best tried `legacy_window` | 17.4% | 15.1% | +2.3pp | [-9.5, +11.4] | -2.2pp | -4.2pp |  |
| 6 | **engine_with_policy** | `tier_k2_fall0` | 13.7% | 12.7% | +1.0pp | [-12.1, +13.4] | +6.7pp | -2.4pp | yes |

## ADP-greedy field

| Slot | Policy | Eng P(title) | ADP | Δ ADP | CI lo | CI hi | Δ engine | P(PO) Δ | Starter EV | Rec? |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | legacy_window | 17.4% | 15.1% | +2.3pp | -9.5 | +11.4 | +6.6pp | +19.6pp | 120.1 |  |
| 4 | tier_k2_fall0 | 14.2% | 15.1% | -0.9pp | -12.0 | +8.6 | +3.3pp | +10.9pp | 117.4 |  |
| 4 | tier_k3_fall0 | 14.2% | 15.1% | -0.9pp | -12.7 | +8.8 | +3.3pp | +10.9pp | 117.4 |  |
| 4 | route_hog_k2_fall0 | 14.2% | 15.1% | -0.9pp | -14.2 | +9.2 | +3.3pp | +10.9pp | 117.4 |  |
| 4 | tier_k1_fall0 | 13.8% | 15.1% | -1.3pp | -12.8 | +8.7 | +3.0pp | +10.6pp | 117.3 |  |
| 4 | tier_k2_fall2 | 11.2% | 15.1% | -3.9pp | -15.6 | +8.3 | +0.4pp | +9.7pp | 116.5 |  |
| 4 | tier_k2_fall0_rbwr | 11.2% | 15.1% | -3.9pp | -15.8 | +7.2 | +0.3pp | +7.8pp | 116.4 |  |
| 4 | engine | 10.8% | 15.1% | -4.3pp | -16.8 | +7.4 | +0.0pp | +7.5pp | 116.3 |  |
| 4 | tier_k2_fall4 | 10.8% | 15.1% | -4.3pp | -16.6 | +6.8 | +0.0pp | +7.5pp | 116.3 |  |
| 4 | tier_k2_fall6 | 10.8% | 15.1% | -4.3pp | -19.1 | +7.8 | +0.0pp | +7.5pp | 116.3 |  |
| 6 | tier_k2_fall0 | 13.7% | 12.7% | +1.0pp | -12.1 | +13.4 | +4.2pp | +0.1pp | 114.8 | yes |
| 6 | tier_k3_fall0 | 13.7% | 12.7% | +1.0pp | -12.0 | +13.4 | +4.2pp | +0.1pp | 114.8 |  |
| 6 | tier_k1_fall0 | 13.5% | 12.7% | +0.8pp | -11.2 | +14.1 | +4.1pp | -0.3pp | 114.8 |  |
| 6 | route_hog_k2_fall0 | 13.4% | 12.7% | +0.8pp | -11.4 | +13.7 | +4.0pp | -1.0pp | 114.7 |  |
| 6 | legacy_window | 13.3% | 12.7% | +0.6pp | -12.4 | +12.8 | +3.8pp | +5.5pp | 116.2 |  |
| 6 | tier_k2_fall2 | 11.9% | 12.7% | -0.7pp | -11.1 | +11.7 | +2.5pp | +0.4pp | 114.6 |  |
| 6 | tier_k2_fall0_rbwr | 9.9% | 12.7% | -2.7pp | -12.3 | +7.2 | +0.5pp | -2.2pp | 114.1 |  |
| 6 | engine | 9.4% | 12.7% | -3.2pp | -14.5 | +5.8 | +0.0pp | -2.6pp | 113.5 |  |
| 6 | tier_k2_fall4 | 9.4% | 12.7% | -3.2pp | -13.8 | +6.3 | +0.0pp | -2.6pp | 113.5 |  |
| 6 | tier_k2_fall6 | 9.4% | 12.7% | -3.2pp | -13.8 | +5.7 | +0.0pp | -2.6pp | 113.5 |  |

## Human and adversarial fields

| Slot | Policy | Opp | Eng P(title) | ADP | Δ ADP | CI lo | CI hi |
|---:|---|---|---:|---:|---:|---:|---:|
| 4 | tier_k2_fall0_rbwr | adversarial | 12.1% | 15.7% | -3.6pp | -13.3 | +5.7 |
| 4 | engine | adversarial | 11.9% | 15.7% | -3.8pp | -14.2 | +6.5 |
| 4 | legacy_window | adversarial | 11.4% | 15.7% | -4.2pp | -13.4 | +4.0 |
| 4 | tier_k2_fall2 | adversarial | 11.3% | 15.7% | -4.4pp | -13.6 | +4.2 |
| 4 | tier_k1_fall0 | adversarial | 11.1% | 15.7% | -4.6pp | -14.2 | +6.1 |
| 4 | route_hog_k2_fall0 | adversarial | 10.8% | 15.7% | -4.8pp | -15.0 | +4.7 |
| 4 | tier_k2_fall0 | adversarial | 10.7% | 15.7% | -4.9pp | -14.2 | +5.2 |
| 4 | tier_k2_fall6 | adversarial | 10.6% | 15.7% | -5.1pp | -14.4 | +4.1 |
| 4 | tier_k3_fall0 | adversarial | 10.6% | 15.7% | -5.1pp | -15.2 | +4.7 |
| 4 | tier_k2_fall4 | adversarial | 9.6% | 15.7% | -6.1pp | -15.1 | +2.2 |
| 4 | tier_k2_fall2 | human | 19.1% | 18.9% | +0.2pp | -15.8 | +16.1 |
| 4 | tier_k2_fall0 | human | 18.8% | 18.9% | -0.1pp | -16.4 | +16.1 |
| 4 | route_hog_k2_fall0 | human | 18.8% | 18.9% | -0.1pp | -16.8 | +16.7 |
| 4 | tier_k3_fall0 | human | 18.6% | 18.9% | -0.3pp | -16.3 | +16.5 |
| 4 | legacy_window | human | 16.7% | 18.9% | -2.2pp | -17.1 | +12.9 |
| 4 | tier_k2_fall4 | human | 16.4% | 18.9% | -2.4pp | -18.3 | +13.3 |
| 4 | tier_k2_fall0_rbwr | human | 16.4% | 18.9% | -2.4pp | -18.6 | +13.4 |
| 4 | engine | human | 16.2% | 18.9% | -2.7pp | -18.6 | +12.9 |
| 4 | tier_k2_fall6 | human | 16.2% | 18.9% | -2.7pp | -18.2 | +12.0 |
| 4 | tier_k1_fall0 | human | 16.0% | 18.9% | -2.9pp | -17.7 | +13.8 |
| 6 | tier_k3_fall0 | adversarial | 11.3% | 13.2% | -1.9pp | -11.0 | +6.2 |
| 6 | tier_k2_fall2 | adversarial | 10.9% | 13.2% | -2.2pp | -13.1 | +7.7 |
| 6 | tier_k2_fall0 | adversarial | 10.8% | 13.2% | -2.4pp | -11.2 | +5.7 |
| 6 | legacy_window | adversarial | 10.7% | 13.2% | -2.5pp | -12.7 | +7.6 |
| 6 | route_hog_k2_fall0 | adversarial | 10.7% | 13.2% | -2.5pp | -11.8 | +6.2 |
| 6 | tier_k1_fall0 | adversarial | 10.2% | 13.2% | -2.9pp | -12.3 | +5.3 |
| 6 | tier_k2_fall0_rbwr | adversarial | 9.9% | 13.2% | -3.2pp | -12.1 | +5.1 |
| 6 | tier_k2_fall6 | adversarial | 9.5% | 13.2% | -3.7pp | -12.7 | +3.8 |
| 6 | tier_k2_fall4 | adversarial | 8.5% | 13.2% | -4.7pp | -12.9 | +3.1 |
| 6 | engine | adversarial | 8.2% | 13.2% | -4.9pp | -13.1 | +2.9 |
| 6 | tier_k2_fall2 | human | 22.8% | 15.9% | +6.9pp | -4.3 | +18.8 |
| 6 | tier_k2_fall0 | human | 22.6% | 15.9% | +6.7pp | -5.7 | +17.9 |
| 6 | tier_k3_fall0 | human | 22.6% | 15.9% | +6.7pp | -4.6 | +17.7 |
| 6 | route_hog_k2_fall0 | human | 22.6% | 15.9% | +6.7pp | -4.2 | +19.3 |
| 6 | tier_k2_fall0_rbwr | human | 21.1% | 15.9% | +5.2pp | -7.2 | +16.4 |
| 6 | legacy_window | human | 19.5% | 15.9% | +3.6pp | -7.6 | +15.4 |
| 6 | tier_k2_fall4 | human | 18.8% | 15.9% | +2.9pp | -8.6 | +14.1 |
| 6 | tier_k2_fall6 | human | 18.8% | 15.9% | +2.9pp | -8.3 | +14.2 |
| 6 | engine | human | 18.6% | 15.9% | +2.7pp | -8.1 | +14.2 |
| 6 | tier_k1_fall0 | human | 18.0% | 15.9% | +2.1pp | -8.9 | +13.7 |

## How to read this

- `legacy_window` is the previous `te_force`: p_model ≥ 0.70, in the ADP window, **may reach** inside slack.
- `tier_k2_fall0` is the proposed shipped rule: pre-draft top-2 TE by blended P_market / P_model / weekly value, then p_model ≥ 0.70, in-window, **no ADP reach**, and not as the first skill pick.
- `fall N` means force only if overall pick ≥ ADP + N (the TE has fallen N picks past market).
- `tier_k2_fall0_rbwr` waits until the roster has one RB and one WR.
- `route_hog_k2_fall0` restricts the elite tier to `archetype == route_hog`.

## Interpretation

The slot-4 title bump from the earlier R1–6 grid **was the in-window reach**, not elite-TE capture at market cost. `legacy_window` is still the best ADP-greedy cell at slot 4 (+2.3pp, down from the old 19.1% after roster-safety), but it fails the human-field floor (−2.2pp). Every no-reach variant at slot 4 loses to ADP (best `tier_k2_fall0` −0.9pp). Requiring a 2/4/6-pick fall, or waiting for one RB and one WR, collapses to the unforced engine. **Follow ADP at slot 4.** Do not force McBride at pick 29.

Slot 6 is the reverse: no-reach top-2 (`tier_k2_fall0`) beats both ADP (+1.0pp) and legacy (+1.0 vs +0.6) and is strongly positive vs humans (+6.7pp). k1/k3/route-hog are within 0.3pp of k2. Fall-2/4/6 never fire enough to separate from engine. **Ship a slot-6 TE *preference* (not a candidate lock):** pre-draft top-2, no reach, `TE_PREFER_MULT=1.08`. If DraftScore still prefers an RB/WR, take that player.

CIs include 0. n=15. Adversarial still wins every cell. Do not reopen Spec A.

## Do not change

- Spec A / P(elite) features.
- Global te_force on slots 1–3, 5, 7–8.
- Forcing a TE at an ADP reach as the default (report legacy if it still wins).

Artifacts: `output/te_tier_grid.csv`, `output/te_tier_grid.json`.

