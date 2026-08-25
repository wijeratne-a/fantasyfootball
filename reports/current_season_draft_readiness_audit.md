# Current-season draft readiness audit

*Generated 2026-08-22 02:55 UTC · slot 1 · 8-team full PPR · 1QB / 2RB / 2WR / 1TE / 2FLEX · 4-pt pass TD · 6-pt rush/rec TD*

**Verdict: DRAFT_READY_WITH_WARNINGS**

Given the current board, current ADP, current verified player statuses, target league settings, and draft slot, the engine is ready. At each pick, follow Engine according to the attached per-pick decision tree; do not exceed the stated reach limit without a manual-review reason.

Live path is `uv run ppr-engine pick --slot 1` → `dispatch_pick()`. `queue_2026.csv` is a 15-name replay script, not a locked board. Spec A, overlay production, media tags, and `SLOT_FOLLOW` stay frozen.

## Gate issues

None.

## Warnings (non-blocking unless listed below)

- Ingest cache `fetched_at` = `2026-08-16T20:20:54.126513+00:00`. Board was rebuilt later; nflverse 2026 injuries are optional/blank.
- 7d/14d ADP movement is NA (first snapshot is day-one). Flagged as material, not a silent haircut.
- Live overlay is annotation-only (`overlay_gate.json`: `production=false`, `policy=off`). Confirmed PUP/IR/out stay manual review.
- DST/K are not drafted. Stream them weekly; do not invent DraftScore or queue names.
- Slot 1 is the only strong engine seat (realized title 26.7% vs ADP 20%; MC Δ +4.9pp, CI includes 0). Pooled engine title is 11.3% vs ADP 12.5%.

## Pipeline + freshness

Dependency graph: ingest → feature_matrix → apply_2026 → attach_draft_profile → apply_live_status (display) → recommended_queue / pick_dispatch.

Slot-1 primary names from `replay_slot_cards()` match `queue_2026.csv` when the board is unchanged. That is **reproducible from cached inputs**. A clean `apply-2026` rerun that changed those names without a source update would be blocking.

| Source | Last refreshed | Note |
|---|---|---|
| ingest_manifest | 2026-08-16T20:20:54.126513+00:00 | apply_season=2026; tables=18 |
| ffc_adp_cache | 2026-08-22T02:54:55.290288+00:00 | ingest fetched_at=2026-08-16T20:20:54.126513+00:00; adp_8team_ppr rows=3337 |
| board_2026 | 2026-08-22T02:55:03.889051+00:00 | live annotations attached; DraftScore uses historical health_factor |
| queue_2026 | 2026-08-22T02:55:03.890530+00:00 | replay script, not the live picker; live path is ppr-engine pick |
| overlay_gate | 2026-08-22T00:23:48.881977+00:00 | policy=off; production=False |
| adp_snapshots | 2026-08-22 | 3 snapshot(s): 2026-08-22, 2026-08-22, 2026-08-22. 7d/14d movement is NA unless a snapshot exists at or before the target age. |
| uv.lock | 2026-08-22T02:48:09.994602+00:00 | recorded only; audit does not mutate the lock |
| injury_overrides | 2026-08-22T02:32:11.057321+00:00 | display-only overlay rows; not a DraftScore input |

## Board readiness

218 skill players. Information confidence: **154 high / 37 medium / 27 low**. Low-confidence stays draftable with a fragility note; it is not an auto-fade.

### Live status (no silent haircuts)

| Player | Class | Board impact |
|---|---|---|
| Olave | Tier 2 medical | Manual warning; avail 0.70 display-only |
| Rice | Tier 2 games | Manual warning; avail 0.55 display-only |
| Nabers | PUP/surgery | Manual warning; historical health already 0.35 |
| Jacobs | legal / off-field | Tag only |
| CMC | Tier 3 tightness | `needs_review`; no haircut |

Overlay stays off DraftScore. Slot 1 engine prints `HUMAN_REVIEW` and does not auto-swap Olave/Rice for ADP. Hybrid seats fail `ENGINE_OVERRIDE` when `live_review_required` or `information_confidence=low`.

### Anomalies

No blocking identity or official-out bugs on the current board.

Material flags (counts): live_status=5, adp_stale_or_missing_history=1, unresolved_identity=1

| Example | Kind | Detail |
|---|---|---|
| Jeremiyah Love | unresolved_identity | incoming/unmatched rookie with no NFL player_id — low-info, not a veteran identity bug |
| Christian McCaffrey | live_status | needs_review; overlay annotation-only (live_avail=0.8654067279865493) |
| (board) | adp_stale_or_missing_history | 81 skill players with ADP≤80 have empty 7d/14d windows. First snapshot is day-one so movement is NA by design — not a silent haircut. |

Full list: `output/current_board_anomalies.csv`.

## Slot dispatcher

Opponent field is ADP-greedy. Slot 1 remains the shipped engine seat even though the MC CI includes 0.

| Slot | Follow | Champ JSON | ΔP(title) | CI | Confidence |
|---|---|---|---|---|---|
| 1 | engine | engine | +4.9pp | [-8.3pp, +17.3pp] | baseline-only |
| 2 | hybrid | hybrid | +0.5pp | [-4.4pp, +5.6pp] | weak |
| 3 | hybrid | hybrid | -0.1pp | [-10.0pp, +9.6pp] | weak |
| 4 | adp | adp | -4.4pp | [-18.2pp, +7.4pp] | rejected |
| 5 | engine | engine | +4.6pp | [-2.8pp, +12.5pp] | baseline-only |
| 6 | hybrid | adp | -2.5pp | [-13.1pp, +7.9pp] | rejected |
| 7 | adp | adp | -3.0pp | [-15.2pp, +8.9pp] | rejected |
| 8 | adp | adp | -8.9pp | [-22.1pp, +5.9pp] | rejected |

Slot 6 is a documented `policy_conflict`: canonical follow=hybrid (default ADP, no-reach top-2 TE preference). Championship JSON follow=ADP; TE-tier last ship was engine+prefer. Neither CI excludes 0.

Slot 1 shipped follow = **engine**. MC ΔP(title)=+4.9pp; CI includes 0 = True.

## Slot-1 conditional decision tree

Built from `replay_slot_cards(slot=1)` with ADP-greedy others. Not a sort of DraftScore. Each row is locked / conditional / stale / default-ADP / manual-review. Wait-risk is explanation only.

| Rd | Pick | Type | Validity | Take | Fallbacks | Reach≤ | Wait-risk | Roster |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | ENGINE | conditional | Christian McCaffrey (RB) | Jahmyr Gibbs; Bijan Robinson; Puka Nacua; Ja'Marr Chase; Jaxon Smith-Njigba | 9 | High | ok |
| 2 | 16 | ENGINE | conditional | Ashton Jeanty (RB) | Chris Olave; Derrick Henry; A.J. Brown; George Pickens; Saquon Barkley | 24 | Medium | ok |
| 3 | 17 | ADP | stale | Derrick Henry (RB) | A.J. Brown; George Pickens; Saquon Barkley; Chris Olave; Nico Collins | 25 | High | ok |
| 4 | 32 | ENGINE | stale | Tetairoa McMillan (WR) | Davante Adams; Kyren Williams; Josh Allen; Brock Bowers; Tee Higgins | 44 | Medium | ok |
| 5 | 33 | ENGINE | stale | Brock Bowers (TE) | Davante Adams; Kyren Williams; Josh Allen; Tee Higgins; Emeka Egbuka | 45 | High | ok |
| 6 | 48 | ENGINE | stale | Drake Maye (QB) | Rome Odunze; Terry McLaurin; DJ Moore; Mike Evans; Lamar Jackson | 60 | Medium | ok |
| 7 | 49 | ADP | stale | Terry McLaurin (WR) | Courtland Sutton; DJ Moore; Rome Odunze; Quinshon Judkins; Mike Evans | 61 | High | ok |
| 8 | 64 | ENGINE | conditional | Courtland Sutton (WR) | Rico Dowdle; Tyler Warren; DK Metcalf; Parker Washington; Marvin Harrison Jr. | 80 | Medium | ok |
| 9 | 65 | ENGINE | conditional | Rico Dowdle (RB) | Tony Pollard; Tyler Warren; DK Metcalf; Parker Washington; Dak Prescott | 81 | High | ok |
| 10 | 80 | ENGINE | conditional | Wan'Dale Robinson (WR) | Kenny Gainwell; Matthew Stafford; Harold Fannin Jr.; Jalen Hurts; Chris Godwin Jr. | 96 | Medium | ok |
| 11 | 81 | ENGINE | conditional | Kenny Gainwell (RB) | Jakobi Meyers; Matthew Stafford; Harold Fannin Jr.; Jalen Hurts; Chris Godwin Jr. | 97 | High | ok |
| 12 | 96 | ENGINE | conditional | Jordan Addison (WR) | Patrick Mahomes; J.K. Dobbins; Jayden Reed; Keon Coleman; Aaron Jones Sr. | 112 | Medium | ok |
| 13 | 97 | ENGINE | conditional | Romeo Doubs (WR) | Patrick Mahomes; J.K. Dobbins; Jayden Reed; Keon Coleman; Aaron Jones Sr. | 113 | High | ok |
| 14 | 112 | ENGINE | conditional | Deebo Samuel Sr. (WR) | Jerry Jeudy; Dallas Goedert; Travis Kelce; Kyle Monangai; Bo Nix | 128 | Medium | ok |
| 15 | 113 | ENGINE | conditional | Jerry Jeudy (WR) | Travis Kelce; Dallas Goedert; Kyle Monangai; Bo Nix; Makai Lemon | 129 | High | ok |

Why now vs wait / vs ADP is in `output/current_queue_decision_tree.csv` (`why_now_vs_wait_vs_adp`).

## Manual review queue

| Player | Pos | ADP | Info | Live | Reason |
|---|---|---|---|---|---|
| Christian McCaffrey | RB | 6.5 | high | haircut | Tier 3 tightness; needs_review; no haircut |
| Rashee Rice | WR | 14.9 | medium | questionable | Tier 2 games; display avail 0.55; do not auto-swap for ADP |
| Chris Olave | WR | 20.5 | high | questionable | Tier 2 medical; display avail 0.70; engine may still take — HUMAN_REVIEW, no auto-swap |
| Malik Nabers | WR | 27.3 | medium | pup | PUP/surgery; historical health already 0.35; display role 0.95 |
| Jeremiyah Love | RB | 28.7 | low | — | low information_confidence at high ADP |
| Josh Jacobs | RB | 31.1 | high | legal | Legal / off-field tag only; no health haircut |

## External challengers (research only)

Do not copy perfect-draft lists into the queue. Disagreements vs media fades / ADP TE order:

| Player | ADP | P_model | Mispricing | Media fades | Classification |
|---|---|---|---|---|---|
| Malik Nabers | 27.3 | 0.152 | -0.434 | ESPN, WalterFootball | historical health 0.35 already in DraftScore; PUP is display-only. Media fade is missing current official timetable, not a scoring bug. |
| Rashee Rice | 14.9 | 0.199 | -0.504 | ESPN, WalterFootball | intentional: games-risk overlay is annotation-only after the gate failed. Engine does not auto-fade. |
| Christian McCaffrey | 6.5 | 0.985 | 0.085 | ESPN, WalterFootball | intentional: Tier 3 needs_review, no haircut. Media fade is rumor/volume narrative. |
| Chris Olave | 20.5 | 0.736 | 0.078 | WalterFootball | intentional validated policy: mispricing vs ADP with historical health; live 0.70 is display. Slot 1 prints HUMAN_REVIEW instead of swapping to Henry. |
| Jeremiyah Love | 28.7 | 0.131 | -0.564 | WalterFootball | media fade; check board ADP vs p_model. Not copied into the queue. |
| Brock Bowers | 35.8 | 0.545 | -0.253 | — | intentional: McBride wins on p_model/route-hog in this scoring. Bowers is the ADP/media TE; slot 1 takes McBride if he is there at 32. |
| Trey McBride | 28.7 | 0.945 | 0.094 | WalterFootball | engine TE; WalterFootball fade is a 12-team narrative, not an 8-team PPR title result. |
| Drake Maye | 51.6 | 0.792 | 0.02 | ESPN | engine QB at R7 in the replay; ESPN fade is a different league size/scoring. Dual-threat p_model is the shipped reason. |
| Jordan Love | 145.6 | 0.32 | 0.023 | — | alias check vs Jeremiyah Love — do not invent a DraftScore fade. |

## Value-of-information matrix

No new feature without a time-valid ship gate.

| Source | Bucket | Why | Ship gate |
|---|---|---|---|
| Official injury / suspension with August timestamps | production_candidate | Only time-valid labels that could change week-1 availability without rumor leakage. Overlay gate already failed week-1-close nflverse; needs draft-weekend dated official reports. | Must beat no-overlay on games MAE without raising harmful fades; production stays off until then. |
| Live ADP snapshots (7d / 14d history) | production_candidate | Movement wiring exists; first snapshot is day-one so windows are NA. History is the missing input, not a new feature. | Two+ dated FFC snapshots; treat NA as missing, never impute. |
| True routes / TPRR (charted, not snap-derived) | research_only | Role precision for rookies and new-team WRs. Current board uses snap/target priors. | Holdout MAE vs current role priors; no silent fill. |
| Depth-chart role changes after training camp | research_only | Could explain Jeanty/McMillan/Love ADP vs model gaps. Not in DraftScore. | As-of dated chart vs week-1 snap share; research until that passes. |
| Independent projections (e_ppg challenger) | research_only | External weekly-point prior. Spec A P(elite) stays frozen; e_ppg must not enter VORP. | Paired title/EV vs shipped δ(e_ppg); reject if only rearranges names. |
| Weekly WR/CB, waiver, start/sit, trade value | in_season | DST/K and weekly streaming are a waiver module, not draft-queue names. | Do not invent DraftScore for DST/K. Stream; do not queue. |
| Media tags / rumor overlay / perfect-draft lists | reject | Overlay and media pickers already failed production gates. Copying lists into the queue is leakage. | Keep research-only; do not wire to SLOT_FOLLOW. |

## DST / K

`SKILL_POSITIONS` and the 15-round sim are QB/RB/WR/TE only. DST/K exist as identical-mean Monte Carlo noise in championship scoring. **Operating instruction: stream DST/K; do not invent DraftScore for them.**

## Runbook

```bash
uv run ppr-engine refresh-adp --league 8
uv run ppr-engine apply-2026 --slot 1 --league 8
uv run ppr-engine pick --slot 1
uv run ppr-engine pick --slot 1 --overall N --taken "..."
uv run ppr-engine draft-readiness --slot 1 --league 8
```

## Experiment manifest

| Field | Value |
|---|---|
| `artifact` | current_season_draft_readiness_audit |
| `league_size` | 8 |
| `slots_evaluated` | [1] |
| `target_slot` | 1 |
| `seasons` | 2011–2025 (n=15) |
| `opponent_population` | adp_greedy |
| `draft_picker` | engine_shipped |
| `candidate_window_config` | r1-3:+8; r4-7:+12 mis>=0.15 p>=0.4; r8:+16; turn late slack from SLOT_PROFILES |
| `playoff_format` | bracket_w15_sf_w16_17 |
| `weekly_outcome_mode` | realized |
| `mc_draws` | None |
| `random_seed` | None |
| `replacement_ppg_source` | leave_one_year_hist |
| `metric_definition` | draft_readiness |
| `tested_variable` | None |
| `production` | False |

## Closer

Given the current board, current ADP, current verified player statuses, target league settings, and draft slot, the engine is ready. At each pick, follow Engine according to the attached per-pick decision tree; do not exceed the stated reach limit without a manual-review reason.
