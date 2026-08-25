# Live pick dispatcher

*Generated 2026-08-22 02:55 UTC · slot 1 · 2026 board · ADP-greedy opponents*

Layer 1 is `config/slot_policy_current.json` (which policy family). Layer 2 is this per-pick rule: compare `_pick_engine` vs `_pick_adp` among remaining players, then apply window / reach / roster-floor / ADP-greedy survival gates.

## Slot family

| Slot | Family | Queue picker | Notes |
|---:|---|---|---|
| 1 | engine | engine | Title Δ +4.9pp vs ADP (CI includes 0) |
| 2–3 | hybrid | adp | Start ADP; ENGINE_OVERRIDE only if window/reach/need/floor plus live-review and info-confidence gates pass |
| 4 | adp | adp | TE-tier grid: no-reach force lost; reach failed humans |
| 5 | engine | engine | Championship point estimate positive |
| 6 | hybrid | adp | policy_conflict: default ADP; no-reach top-2 TE *preference*, not a lock |
| 7–8 | adp | adp | Engine loses to ADP on title P |

## Per-pick rule

Survival: a player is gone by next pick if their ADP rank among remaining skill players is ≤ `next_pick_gap - 1` (ADP-greedy opponents).

- **engine family:** take engine unless the pick is illegal, a bad reach, or violates the zero-RB/WR floor. If engine survives and ADP does not and ADP fills a need, `FOLLOW_ADP` (wait). Same name → `CONSENSUS`.
- **hybrid / adp family:** start ADP; `ENGINE_OVERRIDE` only if allowed, in-window or legal reach, more scarce than ADP *or* a bigger roster hole, floor-safe, and not `live_review_required` or `information_confidence=low`.

## 2026 slot 1 cards

| Rd | Pick | Rec | Take | Pos | Engine | ADP | Gone E | Gone A |
|---:|---:|---|---|---|---|---|---|---|
| 1 | 1 | ENGINE | Christian McCaffrey | RB | Christian McCaffrey | Jahmyr Gibbs | True | True |
| 2 | 16 | ENGINE | Ashton Jeanty | RB | Ashton Jeanty | Ashton Jeanty | False | False |
| 3 | 17 | FOLLOW_ADP | Derrick Henry | RB | Chris Olave | Derrick Henry | True | True |
| 4 | 32 | ENGINE | Tetairoa McMillan | WR | Tetairoa McMillan | Kyren Williams | False | False |
| 5 | 33 | ENGINE | Brock Bowers | TE | Brock Bowers | Kyren Williams | True | True |
| 6 | 48 | ENGINE | Drake Maye | QB | Drake Maye | Terry McLaurin | False | False |
| 7 | 49 | FOLLOW_ADP | Terry McLaurin | WR | Courtland Sutton | Terry McLaurin | False | True |
| 8 | 64 | ENGINE | Courtland Sutton | WR | Courtland Sutton | Courtland Sutton | False | False |
| 9 | 65 | ENGINE | Rico Dowdle | RB | Rico Dowdle | Tyler Warren | True | True |
| 10 | 80 | ENGINE | Wan'Dale Robinson | WR | Wan'Dale Robinson | Matthew Stafford | False | False |
| 11 | 81 | ENGINE | Kenny Gainwell | RB | Kenny Gainwell | Matthew Stafford | True | True |
| 12 | 96 | ENGINE | Jordan Addison | WR | Jordan Addison | J.K. Dobbins | False | False |
| 13 | 97 | ENGINE | Romeo Doubs | WR | Romeo Doubs | J.K. Dobbins | False | True |
| 14 | 112 | ENGINE | Deebo Samuel Sr. | WR | Deebo Samuel Sr. | Dallas Goedert | False | False |
| 15 | 113 | ENGINE | Jerry Jeudy | WR | Jerry Jeudy | Dallas Goedert | False | True |

CLI: `uv run ppr-engine pick --slot 1` (replay) or `uv run ppr-engine pick --slot 1 --overall 33 --taken "Name1,Name2"`.

Artifact: `output/pick_cards_slot1.csv`. Spec A is frozen.

