# Parallel Foundations Build — 2026-08-28

**Project:** `ppr-fantasy-engine`  
**Report:** `reports/parallel_foundations_build_2026-08-28.md`  
**Layer:** `src/ppr_engine/foundations/` (research infrastructure only)  
**As-of (UTC):** 2026-08-29T04:29:10Z (local cache build)  
**Posture:** data-engineering / PIT / simulation / explainability. Production forecast, score columns, pick behavior, board authorization, and FSE were not modified.

---

## Executive verdict

A foundations package now exists under `src/ppr_engine/foundations/` with shared provenance, PIT, identity, and validation utilities plus ten workstream modules. Isolation AST tests forbid imports of `pick_dispatch`, `apply_2026`, `draft_score`, `promotion`, `model`, `six_team_draft`, `opportunity_share_v1`, and FSE fetch/verification writers.

Local nflverse cache was **read, not refreshed**. Opportunity player-week / team-week / PIT season rollups were normalized from existing parquet. 2026 injuries remain `fetched_empty` and are **not** treated as healthy. Charted routes and lawful historical external-projection snapshots are absent; those workstreams are schema/adapter-ready and blocked on source (honest PARTIAL).

Draft simulation is a **separate engine** from the concurrent 6-team live assistant. Scoring lock `ppr_8team_v1` / `dae0e05e986e5fe0` is unchanged; the 8-team name on a 6-team product is a documentation fact.

**PARALLEL FOUNDATIONS BUILD: PARTIAL** (successful: sources that exist were implemented; missing sources were not fabricated).

---

## Isolation proof

| Property | Result |
|---|---|
| Foundations import `pick_dispatch` / `apply_2026` / `draft_score` / `promotion` / `model` | **false** (`tests/foundations/test_isolation.py`) |
| Writes `output/board_2026.csv`, pick files, FSE verification, authorized manifests | **false** (write guard + tests) |
| `research_only=true`, `production_consumers=[]` on envelopes | **true** |
| Scoring hash after import | `dae0e05e986e5fe0` |
| `LEAGUE_TEAMS` / `DRAFT_ROUNDS` / `ROSTER` | 8 / 15 / 1QB 2RB 2WR 2FLEX 1TE |
| Overlay production | false (not flipped) |
| Live data refresh / YouTube / FSE fetch | **false** |
| `config/season_ppr_candidate_registry.json` rows clobbered | **false** (read-only dashboard) |

Forbidden production writes are listed in `foundations/_paths.py` (`FORBIDDEN_WRITE_NAMES`).

---

## Frozen surfaces (read-only; isolation proven)

`ppr_8team_v1` / `dae0e05e986e5fe0`, production `e_ppg`/`e_games`/`e_points`, Spec A, `EP_FEATURES`, DraftScore, slot policy, `ppr-engine pick`, board manifest contract, `promotion.evaluate()`, `apply-2026`, overlay `production=false`.

No force bypass. Empty 2026 injuries ≠ healthy. Depth charts max 2024 ≠ 2026 role. FSE = label-only. Uncalibrated ≠ confidence.

---

## Conflicts avoided with the concurrent agent

Did **not** edit:

- `src/ppr_engine/opportunity_share_v1.py`
- `src/ppr_engine/six_team_draft.py`
- `tests/test_opportunity_share_v1.py`, `tests/test_six_team_draft.py`
- `reports/opportunity_share_v1.md`, `reports/six_team_draft_assistant.md`
- `config/season_ppr_candidate_registry.json` (the other agent added `opportunity_share_v1`, status `blocked`; dashboard reads actual JSON: 16 candidates, 9 rejected, 7 blocked, **0 eligible**)
- `apply_2026.py`, `pick_dispatch.py`, `board_contract.py`, `promotion.py`, `draft_score.py`, `cli.py`

New league YAML `config/league_6team_26round_2qb.yaml` is simulation-only and does not mutate `config.py` `SIX_TEAM_26_*` constants.

---

## Workstream status

| # | Workstream | Status |
|---|---|---|
| 1 | Opportunity data pipeline | `implemented_and_validated` |
| 2 | Historical injury/eligibility archive | `implemented_research_only` |
| 3 | Route-usage adapter | `schema_and_adapter_ready_blocked_on_source` |
| 4 | Team context module | `implemented_and_validated` |
| 5 | TD opportunity/regression | `implemented_research_only` |
| 6 | Rookie research foundation | `implemented_research_only` |
| 7 | External projection archive | `schema_and_adapter_ready_blocked_on_source` |
| 8 | Draft simulation engine | `implemented_and_validated` |
| 9 | Post-draft optimizer | `implemented_and_validated` |
| 10 | Explainability/data-health layer | `implemented_and_validated` |

PARTIAL is the honest overall label because (3) and (7) have no lawful PIT source.

---

## 1. Opportunity data pipeline — `implemented_and_validated`

**Sources (local cache, not refreshed):** `player_weeks` 275,073 rows (2010–2025), `snap_counts` 324,611 (2013–2025), `pbp_slim` 737,117 (2010–2025). No 2026 weekly rows (expected for 2026 preseason).

**Implemented:** player-week and team-week tables; season rollups with PIT rule `seasons < Y` for preseason Y=2026 (rollup n=31,618 player-seasons, 2010–2025). Shares recomputed from counts with documented denominators in `SHARE_SPECS`. Missing snaps stay null (`snap_unjoined_or_identity_unresolved` on 58,221 / 275,073 rows; 12 pfr→gsis collisions blocked, not silently resolved). Zeros are not invented for missing fields.

**Artifacts:** `output/foundations/opportunity_{player_week,team_week,season_pit}.parquet`  
**Reports:** `reports/opportunity_source_assessment.md`, `reports/opportunity_pipeline_validation.md`

---

## 2. Injury/eligibility archive — `implemented_research_only`

Historical `injuries` 85,931 events (2010–2025) archived as research events. `injuries_2026` shape `(0, 0)` → `fetched_empty`, `healthy_inferred=false`. FSE source types cannot set `is_official`. Module refuses `e_games` / `health_factor` keys. Empty source is never a health certificate.

**Reports:** `reports/injury_eligibility_source_assessment.md`, `reports/injury_archive_validation.md`

---

## 3. Route-usage adapter — `schema_and_adapter_ready_blocked_on_source`

`RouteUsageAdapter` protocol + `BlockedRouteAdapter`. FTN charting has no route-type column. Participation “route” columns are inferred/snap-proxy flags, not charted routes-run. Fabrication from snaps/targets raises `PermissionError`. Block reason: `no_pit_valid_charted_route_source`.

**Reports:** `reports/route_usage_source_assessment.md`, `reports/route_usage_adapter_validation.md`

---

## 4. Team context — `implemented_and_validated`

Team-week n=8,351 and team-season n=513 from local PBP (pass rate, sack/hit rates). Coaching events n=1,014 dated by `fetched_at` when present; missing OC names stay `source_field_missing`. **No generic new-OC numeric adjustment.** OL adapter is assessment-only (sack_rate / hit_rate proxies).

**Reports:** `reports/team_context_source_assessment.md`, `reports/team_context_validation.md`

---

## 5. TD opportunity/regression — `implemented_research_only`

Position priors fit on seasons `< 2026` from opportunity player-weeks (QB/RB/WR/TE). Example: RB rush TD/carry ≈ 0.0295; WR rec TD/target ≈ 0.0477. Inside-5 TD rate is **null** with `inside5_touchdowns_not_separated_in_player_weeks` (does not divide total rushing TDs by inside-5 carries). Shrinkage helper is research-only. Does not write `e_points`.

**Reports:** `reports/touchdown_opportunity_design.md`, `reports/touchdown_opportunity_validation.md`

---

## 6. Rookie research foundation — `implemented_research_only`

Draft-round buckets `r1/r2/r3/r4plus_or_udfa` preserved. College box-score ingest blocked (`no_lawful_pit_college_box_score_source`). `years_exp=0` with NFL weekly stats documented (4,691 player-seasons); that is **not** college production.

**Reports:** `reports/rookie_source_and_crosswalk_assessment.md`, `reports/rookie_research_design.md`

---

## 7. External projection archive — `schema_and_adapter_ready_blocked_on_source`

Snapshot schema + incumbent harness (`prior_ppg_x_bins`). No lawful historical provider snapshots in `data/raw/external_projections`. FSE transcripts are not projection snapshots. Scraping is forbidden. Fixture provider allowed in tests only.

**Reports:** `reports/external_projection_source_assessment.md`, `reports/external_projection_archive_validation.md`

---

## 8. Draft simulation engine — `implemented_and_validated`

Independent of `six_team_draft` UI. Config: `config/league_6team_26round_2qb.yaml` (6 teams, 26 rounds, 2QB/3RB/3WR/2TE/3FLEX/2K/1DEF). Brief’s 14-bench vs 16 listed starters is documented; effective bench = 10 remaining picks. `ppr_8team_v1` name vs 6-team is a documentation fact; hash unchanged.

Rejects `ridge_x_bins` / legacy for recommended strategy. `simulation_fixture_only` allowed. ADP stale (>72h) blocks recommended strategy unless fixture (then labeled). FSE numeric fields stripped. Monte Carlo + seed; lineup optimizer on **point estimates**; policies `adp_with_roster_need`, `value_with_roster_need`, `mixed_field`, `historical_replay_fixture`. P10/P90 are not outcome draws. Latency recorded.

**Reports:** `reports/draft_simulation_design.md`, `reports/draft_simulation_validation.md`

---

## 9. Post-draft optimizer — `implemented_and_validated`

Waiver/trade **suggestions** with `auto_execute=false`. Same starter constraints as the 6-team YAML. No auto waivers/trades.

**Report:** `reports/post_draft_optimizer_design.md`

---

## 10. Explainability / data-health — `implemented_and_validated`

Player lineage cards list **only** `prev_ppg` and `e_games_bins` for authorized identity `prior_ppg_x_bins`. Data-health dashboard (live local files, not hardcoded):

- injuries_2026: `fetched_empty`, healthy_inferred=false  
- depth charts: max season **2024**, n_2026=0  
- FSE label-only  
- intervals uncalibrated  
- ADP 8-team snapshot fetched 2026-08-26T04:46:20Z; age ≈ **71.7h** at build as-of (still under 72h then; fail-closed threshold is 72h)  
- Registry from `config/season_ppr_candidate_registry.json`: n=**16**, rejected=9, blocked=7, eligible=**0** (`hardcoded=false`)

**Report:** `reports/explainability_and_data_health_design.md`

---

## Tests

Command: `uv run pytest tests/ -q --tb=line`  
**Result: 299 passed, 0 failed, 0 skipped, 144 warnings, 42.57s.**

Warnings are the existing 144 `ConstantInputWarning` from `tests/test_season_ppr_card.py` (not introduced here). Concurrent-agent tests (`test_opportunity_share_v1.py`, `test_six_team_draft.py`) were not deleted and passed. Foundations contribution: `tests/foundations/` (48 tests in the isolated run before the full suite).

---

## Residual blockers

1. No PIT-valid charted route-run source (do not buy/synthesize).  
2. No lawful historical external projection snapshots (do not scrape).  
3. 2026 injuries fetched_empty — not healthy; do not write `e_games`.  
4. Depth charts stale max 2024.  
5. Snap join incomplete (~21% player-weeks unjoined / unresolved identity).  
6. College box scores absent; rookie baseline remains draft-round × position.  
7. Intervals remain uncalibrated; sim must not sample P10/P90.  
8. ADP 72h gate still applies to non-fixture recommended strategy.  
9. Registry eligible experiments: 0.  
10. Opportunity pipeline is research-only; it must not be wired into `apply-2026` or pick without promotion.

---

## File list (this build)

**Package:** `src/ppr_engine/foundations/{__init__,_paths,_yaml,provenance,pit,identity,validation,feature_catalog,opportunity,injuries,routes,team_context,touchdowns,rookies,external_projections,simulations,post_draft,explainability,isolation,runner}.py`  
**Config:** `config/league_6team_26round_2qb.yaml`  
**Crosswalk:** `data/crosswalks/identity_overrides.csv`  
**Dirs:** `data/{raw,normalized,manifests,crosswalks,derived_research_only}/`, `output/foundations/`  
**Tests:** `tests/foundations/test_{isolation,pit,identity,opportunity,injuries,routes,team_context,touchdowns,rookies,external_projections,simulations,post_draft,explainability,provenance}.py`  
**Reports:** this file plus the 18 workstream reports listed in the user brief.

---

## Required end summary

PARALLEL FOUNDATIONS BUILD: PARTIAL  
Opportunity data pipeline: implemented_and_validated  
Historical injury/eligibility archive: implemented_research_only  
Route-usage adapter: schema_and_adapter_ready_blocked_on_source  
Team context module: implemented_and_validated  
TD opportunity/regression component: implemented_research_only  
Rookie research foundation: implemented_research_only  
External projection archive: schema_and_adapter_ready_blocked_on_source  
Draft simulation engine: implemented_and_validated  
Post-draft optimizer: implemented_and_validated  
Explainability/data-health layer: implemented_and_validated  
Production score/pick surfaces changed: false  
Live data refreshed: false  
YouTube/FSE content fetched or retried: false  
Authorized-board/pick contract changed: false  
Full tests: 299 passed, 0 failed, 0 skipped, 144 warnings, 42.57s  
Main report: reports/parallel_foundations_build_2026-08-28.md
