# Production engine fix

*2026-08-22 · slot 1 · 8-team full PPR · slot policy `682aaf372e78d18e`*

## Verdict

**NOT_DRAFT_READY.**

The engine is not safe to emit a locked `ENGINE` / `CONSENSUS` card. FFC ADP `fetched_at` is `2026-08-16T07:34:11Z` (~139 hours old). The 72-hour block is working as designed. Refresh ADP, rebuild the board, then re-run readiness:

```bash
uv run ppr-engine refresh-adp --league 8
uv run ppr-engine apply-2026 --slot 1 --league 8
uv run ppr-engine draft-readiness --slot 1 --league 8
uv run ppr-engine pick --slot 1
uv run ppr-engine pick --slot 1 --overall N --taken "..."
```

Until that refresh, `ppr-engine pick` fails closed (`StaleAdpError`). `--allow-stale` may print cards, but every recommendation is downgraded to `MANUAL_REVIEW`.

This is **not** a claim that slot 1 maximizes championship probability. Slot 1 is the only shipped engine seat; the Monte Carlo title CI includes zero. Other seats follow ADP or hybrid with documented conflict. Overlay production stays off.

## What was fixed

### Immutable ADP + freshness

`src/ppr_engine/adp_snapshots.py`

- `snapshot_adp()` writes `data/cache/adp_snapshots/adp_{n}_{YYYYMMDDTHHMMSSZ}.parquet` plus a sidecar and `manifest.jsonl`. Same `content_hash` skips the write.
- `freshness_state()` / `assert_adp_fresh()`: warn at 24h (`ADP_FRESH_HOURS_WARNING`), block at 72h (`ADP_FRESH_HOURS_BLOCK` in `config.py`).
- `attach_adp_movement()`: `adp_3d_change` / `adp_7d_change` / `adp_14d_change` from the closest snapshot **written** on or before the target. Missing windows stay NA. Movement uses `written_at`, not `fetched_at`, so a stale fetch snapshotted today does not invent a 0.0 change.
- Board columns: `adp_current`, `adp_snapshot_at`, `adp_age_hours`, `adp_source`, `adp_format`, `adp_pos_rank`, `adp_3d_change`, `adp_7d_change`, `adp_14d_change`, `adp_volatility`, `adp_stale`, `adp_source_mismatch`.
- CLI: `ppr-engine refresh-adp --league 8`. `apply_2026()` still snapshots after a real/cached fetch.

Current 8-team snapshot: `adp_8_20260822T024845Z.parquet`, hash `1da69219da27c315`, `fetched_at` 2026-08-16, age ~139h.

### Live-status display + effects

`src/ppr_engine/live_status.py`

- Display mask includes `needs_review`. Scoring still uses `draft-ready` only, and only if overlay `production=true`.
- With the gate off, overlay never writes into `health_factor`, `p_model`, or `score_health_factor`.
- Normalized fields: `live_status`, `live_class`, `live_source`, `live_source_url`, `live_published_at`, `live_as_of`, `live_expires_at`, `live_evidence_tier`, `live_effect`, `live_note`, `manual_review_required`.
- `live_effect`: `annotation_only` | `manual_decision_required` | `approved_availability_adjustment`.
- `live_pick_action()`: official PUP/IR/out/suspension → `BLOCKED`; questionable/doubtful → `ADP_ONLY`; haircut / `needs_review` → `ANNOTATION`.
- Expired rows (`expires_at < now`) are hidden. Match is `player_id` first (`match_override_index()`), then name.

Christian McCaffrey is on `board_2026.csv` as `haircut` / `annotation_only` / `needs_review`. Historical `health_factor` = `score_health_factor` = 0.865. Overlay did not change DraftScore.

### One slot-policy artifact

`config/slot_policy_current.json` + `src/ppr_engine/slot_policy.py`

- `load_slot_policy()` / `follow_for_slot()` / `special_rules_for_slot()` / `r16_for_slot()` / `policy_version()` (content hash).
- `validate_slot_policy()` fails if leftover `SLOT_FOLLOW`, championship JSON, or TE-tier `ship_slot_r16_policy` disagree **without** an explicit `policy_conflict` + evidence.
- `config.follow_for_slot()` and `profile_for_slot()` are shims that read this artifact.
- `pick_dispatch`, `apply_2026` queues, `draft_sim` R16, and `draft_readiness` consume this module only. Board/queue meta embed `slot_policy_version`.

Canonical table (8-team):

| Slot | Follow | Notes |
|---:|---|---|
| 1 | engine | Baseline-only; MC Δ +4.9pp, CI includes 0 |
| 2 | hybrid | Default ADP when no override |
| 3 | hybrid | Default ADP when no override |
| 4 | adp | Championship rejected engine |
| 5 | engine | Baseline-only |
| 6 | hybrid | **`policy_conflict=true`**, `confidence=weak`, `default_when_no_override=adp`, no-reach top-2 TE *preference* (not force) |
| 7 | adp | Championship rejected engine |
| 8 | adp | Championship rejected engine |

TE `force` from `te_tier_grid.json` is not shipped. Policy version: **`682aaf372e78d18e`**.

### Live pick card + readiness gate

`src/ppr_engine/pick_dispatch.py` — `dispatch_pick()` / `_finalize_card()` / `format_card()` / `assert_pick_context()` / `run_pick()`

`recommendation_type`: `ENGINE | ADP | HYBRID_OVERRIDE | MANUAL_REVIEW | BLOCKED`.

Cards include `primary_player`, ≥3 `fallback_players`, `max_allowed_reach`, `current_adp_window`, `roster_state`, `slot_policy_version`, `why_now_vs_wait_vs_adp`, `score_components`, wait-risk, live/confidence warnings.

Protocol:

- Official PUP/IR/out/suspension → `BLOCKED`, first valid fallback promoted (Nabers at ADP on pick 32 → McBride).
- Verified limitation (questionable/doubtful) → `MANUAL_REVIEW`; reach falls back to ADP (Olave at 17 → Henry). Olave/Rice stay HUMAN_REVIEW / ADP-or-later, not auto-swapped on slot 1.
- Tier-3 / CMC → `annotation_only`; score eligible; card still visible.
- ADP age > 72h → cannot emit locked `ENGINE`/`CONSENSUS`; cards become `MANUAL_REVIEW` or pick fails.
- NaN live status is not printed as an annotation.

`src/ppr_engine/draft_readiness.py` — `readiness_gate()` / `_verdict()`

Hash-links board, ADP snapshot, slot policy, and league config. Statuses: `DRAFT_READY` / `DRAFT_READY_WITH_WARNINGS` / `NOT_DRAFT_READY`. Blocking: ADP > 72h, board older than ADP `written_at`, board/queue hash mismatch, policy missing or unacknowledged conflict, expired live rows still displayed, league/slot mismatch.

Visible-only flags on the board (`apply_2026._attach_visible_flags`): `information_confidence`, `confidence_reasons`, `role_uncertainty`, `team_change`, `new_qb_context`, `new_coach_context`, `vacated_volume_context`, `depth_chart_competition`, `rookie_limited_history`. Low confidence blocks hybrid override/reach, not draftability.

## Tests

`uv run pytest tests -q` → **27 passed**.

| Area | File |
|---|---|
| Snapshot persistence / no overwrite / distinct hash | `tests/test_adp_snapshots.py` |
| 24h warn / 72h block / empty snapshot | same |
| One-snapshot movement is NA; old `fetched_at` does not invent 0 | same |
| `needs_review` visible; annotation does not change DraftScore | `tests/test_live_status.py` |
| Expired overlay hidden; player_id beats name | same |
| Official PUP → BLOCKED | same + `tests/test_pick_protocol.py` |
| Slot policy canonical + slot 6 conflict | `tests/test_slot_policy.py` |
| Reach / WR2-before-RB3 windows | `tests/test_gates.py` |
| Wrong slot/league fail; queue hash; stale pick; drafted primary recomputes | same |
| NaN live status is not an annotation | same |

Regression: annotation-only overlay does not change production `health_factor` / `score_health_factor` when the gate is off.

## Freshness (current)

| Source | Last refreshed | Note |
|---|---|---|
| ingest_manifest | 2026-08-16T20:20:54Z | apply_season=2026 |
| ffc_adp_cache | 2026-08-16T07:34:11Z | 3337 rows; this is the blocking input |
| board_2026 | 2026-08-22T02:52:51Z | live annotations attached; DraftScore uses historical health |
| overlay_gate | 2026-08-22T00:23:48Z | `policy=off`, `production=false` |
| adp_snapshots | 2026-08-22 | immutable 8-team file; 3d/7d/14d movement is NA |

Board meta: `board_hash=da9d541029736f6d…`, `queue_hash=8d5a4c7ede0d753a…`, `n_teams=8`, `slot=1`.

## Open manual review

| Player | ADP | Live | Why |
|---|---:|---|---|
| Christian McCaffrey | 6.2 | haircut / needs_review | Tier 3; annotation only; no DraftScore haircut |
| Rashee Rice | 13.6 | questionable | Display avail 0.55; do not auto-swap |
| Chris Olave | 21.4 | questionable | Display avail 0.70; HUMAN_REVIEW, no auto-swap |
| Jeremiyah Love | 27.6 | — | low `information_confidence` at high ADP |
| Josh Jacobs | 27.8 | legal | Off-field tag only |
| Malik Nabers | 29.5 | pup | BLOCKED as a primary; historical health already 0.35 |

## Slot-1 tree (ADP-greedy others)

Replay names after this rebuild. Types are `MANUAL_REVIEW` because ADP is stale — after `refresh-adp` the same names should emit `ENGINE`/`ADP` unless a live protocol applies.

| Rd | Pick | Type | Take | Fallbacks (first 3) | Reach ≤ |
|---:|---:|---|---|---|---:|
| 1 | 1 | MANUAL_REVIEW | Bijan Robinson | CMC, Gibbs, Nacua | 9 |
| 2 | 16 | MANUAL_REVIEW | Ashton Jeanty | Olave, Henry, A.J. Brown | 24 |
| 3 | 17 | ADP | Derrick Henry | A.J. Brown, Hampton, Barkley | 25 |
| 4 | 32 | MANUAL_REVIEW | Trey McBride | Skattebo, Nabers, McMillan | 44 |
| 5 | 33 | MANUAL_REVIEW | Tetairoa McMillan | Adams, Nabers, Egbuka | 45 |
| 6 | 48 | MANUAL_REVIEW | Jaylen Waddle | Maye, Odunze, DJ Moore | 60 |
| 7 | 49 | MANUAL_REVIEW | Drake Maye | Sutton, Odunze, Judkins | 61 |
| 8 | 64 | MANUAL_REVIEW | Wan'Dale Robinson | Dowdle, Warren, Metcalf | 80 |
| 9 | 65 | MANUAL_REVIEW | Rico Dowdle | Pollard, Warren, Metcalf | 81 |
| 10 | 80 | MANUAL_REVIEW | Kenny Gainwell | Wilson, Hurts, Pitts | 96 |
| 11 | 81 | MANUAL_REVIEW | Michael Wilson | Meyers, Hurts, Pitts | 97 |
| 12 | 96 | MANUAL_REVIEW | Deebo Samuel Sr. | Addison, Reed, Dobbins | 112 |
| 13 | 97 | MANUAL_REVIEW | Jordan Addison | Kelce, Reed, Dobbins | 113 |
| 14 | 112 | MANUAL_REVIEW | Romeo Doubs | Goedert, Brooks, Lemon | 128 |
| 15 | 113 | MANUAL_REVIEW | Dallas Goedert | Nix, Brooks, Lemon | 129 |

Pick 17 is the live protocol working: engine named Olave (`questionable` → ADP-or-later), card fell back to Henry. Pick 32: Nabers `pup` is blocked; McBride is promoted.

Full tree: `output/current_queue_decision_tree.csv`. Dispatcher: `output/current_slot_dispatcher.csv`.

## Frozen (unchanged)

Spec A / `p_model`, `P_market`, `health_factor` production path, overlay production (gate remains off), media picker, DraftScore α/β/γ/δ, VORP, candidate windows, DST/K DraftScore.

## Rollback

```bash
git checkout -- config/slot_policy_current.json
# restore the last trusted ADP snapshot directory, then:
uv run ppr-engine apply-2026 --slot 1 --league 8
```

Overlay remains off regardless. Do not flip `overlay_gate.json` `production` to true as part of rollback.

## Why a recommendation can be untrustworthy today

1. **ADP is 139 hours old.** Market ranks can have moved; 3d/7d/14d movement is NA, not 0.
2. **Locked ENGINE cards are disabled** until refresh. Stale replay names are research, not a draft-day lock.
3. **Slot 1 title CI includes 0.** Engine is the shipped family for this seat, not a proven championship-max.
4. **Slot 6 is a documented conflict.** Hybrid + default ADP + TE preference. Do not treat it as engine-default.
5. **Live overlay is display-only.** CMC rumor, Olave/Rice games, Nabers PUP do not change DraftScore. Treat official PUP/out as blockers; treat the rest as human review.
6. **Opponent field is ADP-greedy.** Survival / wait-risk is not a human-drafter forecast.
