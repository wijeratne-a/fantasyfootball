# Current-State Full Audit

**Project:** `ppr-fantasy-engine` (8-team full-PPR season forecast + draft engine + FSE 21-day transcript monitor)  
**Audit date (UTC):** 2026-08-29T00:40:00Z  
**Report file:** `reports/current_state_full_audit_2026-08-28.md`  
**Posture:** read-only evidence audit. No production code, registries, caches, boards, scores, or picks were modified. This report is the only intended write.

---

## Executive verdict

- **Fail-closed state: PARTIALLY VERIFIED.** Scoring lock `ppr_8team_v1` / `dae0e05e986e5fe0` is runtime-enforced. Overlay production is `false`. The experiment registry has **0 eligible** rows. FSE isolation tests and stored flags show no score/pick mutation. The claimed property that `promotion.evaluate()` is the **only** path to a pick-affecting change is **contradicted**: `apply-2026` writes the live board that `pick` consumes and never calls `evaluate()`.
- **Incumbent forecast identity: verified as research incumbent, not as the live pick identity.** Stored walk-forward MAE for `prior_ppg_x_bins` is **45.050** (n=6,534). Production/display arm `ridge_x_bins` MAE is **49.331**. `apply_2026.py` sets `board["e_ppg"] = predict_e_ppg(...)` (ridge on `EP_FEATURES`). `ppr-engine pick` reads `output/board_2026.csv` and consumes that `e_ppg`. The live recommendation is the **worse** season-PPR identity.
- **Eligible forecast candidates proven today: 0.** Raw registry: 9 rejected, 6 blocked, 0 eligible (`config/season_ppr_candidate_registry.json` and `output/season_ppr_candidate_registry.json`).
- **Uncertainty intervals: uncalibrated.** `output/current_season_ppr_board.csv` has `interval_status=uncalibrated` on all 978 rows. P4 coverage fails most pos×completeness cells. Do not treat P10/P90 as calibrated confidence.
- **Data health:** nflverse ingest last fetched **2026-08-26**. `injuries_2026` is **fetched_empty** (0×0 parquet; manifest 0 rows) — not a health certificate. Depth charts **max season 2024**, n_2026=0. Rosters and draft picks cover 2026. ADP snapshot **2026-08-26T04:46Z**; at audit time that is past the 72h pick-block threshold. Live YouTube coverage was **not re-fetched**.
- **FSE cannot affect a score or pick (static + artifact + tests): verified with residual static-analysis risk.** 222/222 context rows have `score_changed_by_fse=false` and `pick_changed_by_fse=false`. Production boards have no FSE columns. Kittle annotation is label-only; board `e_ppg=10.85` / `e_games≈10.20` match the copied context values. One channel ≠ consensus (`independent_source_count=1` on all 133 claims).
- **Tests: 202 passed, 0 failed, 0 skipped, 144 warnings, 51.35s** (`uv run pytest tests/ -q --tb=line`). Reconciles with the claimed 202. The suite proves isolation/gates on fixtures, not live YouTube or live pick dispatch against today’s ADP age.
- **Single greatest risk on the clock:** an operator treating `ppr-engine pick` as the research-incumbent prior×bins forecast, or treating empty 2026 injuries / FSE captions / uncalibrated intervals as confirmed player state, while ADP is stale enough that pick should refuse without `--allow-stale`.

**AUDIT STATUS: PARTIALLY VERIFIED.** Architecture and scoring lock are inspectable and mostly fail-closed for FSE/research. Production pick identity, promotion-vs-apply seam, source freshness, and live channel coverage are not fully established as the claimed lock.

---

## Audit scope and evidence

| Item | Value |
|---|---|
| Audit timestamp (UTC) | 2026-08-29T00:40:00Z (inspection 00:31:12Z; pytest ended 00:29:49Z) |
| Branch | `main` tracking `origin/main` |
| Commit SHA | `254b8584a7fcc7ca9ec246a1f4b88f0e31165519` |
| Commit date | 2026-08-25 09:52:14 -0700 — “Initial commit of the 8-team PPR fantasy engine.” |
| Working tree | **dirty** — `git status --porcelain` = **107** lines (36 `M`, 71 `??`). Not clean. |
| Python | 3.14.4 via `uv run` (`.venv`); `requires-python >=3.11`; lockfile `uv.lock` present |
| Package entry | `ppr-engine = ppr_engine.cli:main` in `pyproject.toml` |
| Audit modified project code/data/scores/picks | **false** |
| Audit wrote | this report only; pytest may have touched gitignored `.pytest_cache/` |

### Commands run (classified before execution)

| Command | Class | Executed? |
|---|---|---|
| `git branch -vv`, `git rev-parse`, `git log -1`, `git status --porcelain` | read-only | yes |
| `uv run python` inspection scripts (scoring hash, parquet/CSV reads, no writes) | read-only | yes |
| `uv run pytest tests/ -q --tb=line` | deterministic tests; writes gitignored `.pytest_cache` only | yes (classified audit-safe: no `conftest.py`, fixtures use `tmp_path`, no live YouTube) |
| `uv run ppr-engine --help` | read-only | **skipped** — parser source in `cli.py` used instead |
| `ppr-engine fse-monitor` | networked + output/cache/ledger writes | **skipped** |
| `ppr-engine ingest` / `--refresh` / `run` / `refresh-adp` | networked + cache writes | **skipped** |
| `ppr-engine apply-2026` | score/board/queue writes | **skipped** |
| `ppr-engine pick` | pick/queue writes; may recompute | **skipped** (no real pick) |
| `ppr-engine season-ppr-research-loop` | output writes (boards, ledger, registry copy) | **skipped** |
| `ppr-engine promotion-eval` | writes `output/promotion_eval.json` | **skipped** |
| `ppr-engine definitive-board` / `calibrated-intervals` | board writes | **skipped** |
| Live YouTube / caption retry | networked | **skipped** — stored index/manifests only |

### Files/artifacts read (non-exhaustive; primary evidence)

Source: `src/ppr_engine/{cli,scoring_spec,config,points,model,apply_2026,pick_dispatch,draft_score,promotion,season_ppr_card,season_ppr_research_loop,season_ppr_failure_audit,asof_bus,live_status,rookie_features,fse_transcript_monitor,fse_claims,fse_verification,slot_policy}.py`  
Config: `config/{season_ppr_candidate_registry,fse_monitor_config,slot_policy_current}.json`  
Tests: `tests/test_{fse_transcript_monitor,promotion,research_isolation,scoring_lock,season_ppr_research_loop,season_ppr_card,asof_bus,live_status,gates,pick_protocol,calibrated_intervals,trust_flags,team_change_remap}.py` and full suite execution  
Outputs: `output/{board_2026,board_2026_8,board_2026.meta,draft_prep_fse_context,fse_*,season_ppr_*,current_season_ppr_board,overlay_gate,interval_coverage_report,draft_decision_audit_summary,research_loop_status,rookie_*}`  
Cache: `data/cache/{ingest_manifest.json,injuries_2026.parquet,depth_charts.parquet,rosters.parquet,draft_picks.parquet}`  
FSE evidence: `data/external_analyst/fse/{transcripts/,caption_retry_ledger.json}`  
Docs: `README.md`, `reports/rookie_forecasting_methodology.md`, `pyproject.toml`, `.gitignore`

### Skipped checks and why

- Live FSE channel coverage / RSS freshness: would network and can write index/ledger.
- Independent recompute of walk-forward MAE from raw weekly PPR: would re-run modeling writers; used stored `season_ppr_benchmark_history.csv` + `season_ppr_metric_card.csv` (**artifact_verified_only**).
- Real `pick` dry-run against current ADP: `assert_adp_fresh` can raise; dispatcher can write cards. Static + tests only.
- Remote nflverse refresh confirmation: ingest skipped.

### Declaration

No project source, production data, score outputs, pick outputs, registries, configs, or canvases were modified by this audit. The only intentional write is this report.

---

## System map

```
nflverse cache + FFC ADP
        │
        ▼
ingest (networked, gitignored data/cache)
        │
        ├── features / model.PE_FEATURES_A  →  p_elite / p_model   [Spec A, frozen-by-code]
        ├── points.EP_FEATURES + ridge      →  e_ppg (LIVE board)  [NOT the research incumbent]
        ├── availability bins               →  e_games
        ├── draft_score (δ = e_ppg_z)       →  draft_score_r*
        └── apply_2026                      →  output/board_2026.csv (+ _8)
                    │
                    ▼
           ppr-engine pick  ← slot_policy_current.json
                    │
                    ▼
           recommendation / cards / queue

Research (must not import pick_dispatch except allowlist):
  season-ppr-research-loop → incumbent prior_ppg_x_bins vs display ridge_x_bins
  promotion.evaluate()     → default-deny; writes_pick_dispatch always False
  FSE monitor              → evidence + label-only annotations + draft_prep_fse_context.csv
  asof_bus                 → SCORE_COLUMNS denylist; labels only unless overlay backtest passed
```

| Surface | Role |
|---|---|
| Score-bearing | `e_ppg`, `e_games`, `e_points`, `e_ppg_z`, `p_model`, `p_elite`, `health_factor`, `draft_score_*` |
| Frozen production | Spec A (`PE_FEATURES_A`), DraftScore formula, slot policy JSON, `pick`, `apply_2026` score write, `EP_FEATURES`, overlay `production=false` |
| Research | metric card, failure audit, registry, research loop, trees/xFP/OC/hazard modules |
| Label-only | team_change, roster/ADP conflict, FSE claims/annotations, as-of bus labels, empty-injury status |
| External | nflverse (cached), FFC ADP snapshots, YouTube RSS + yt-dlp + transcript APIs (FSE) |

---

## Verified facts

| Claim | Status | Evidence | Caveat |
|---|---|---|---|
| Scoring lock `ppr_8team_v1` / hash `dae0e05e986e5fe0` | **verified** | `scoring_spec.py` L27–28, L53–64; runtime `scoring_hash()==LOCKED_HASH`; `test_scoring_lock.py` | Hash is first 16 of SHA256 of canonical spec JSON, not a separate stored artifact. |
| Overlay production=false | **verified** | `config.py` `LIVE_OVERLAY_PRODUCTION=False`, `LIVE_OVERLAY_POLICY="off"`; `output/overlay_gate.json` production false, passed false | Gate JSON `evaluated_at` 2026-08-25; not re-run this audit. |
| Veteran incumbent = prior PPG × bins; MAE 45.05 | **artifact_verified_only** | `season_ppr_card.INCUMBENT_ARM`; benchmark history `prior_season_mae=45.050140…`, n=6534; metric card same | Independent walk-forward recompute skipped (would write). Micro-average over player-seasons. |
| Live ridge × bins MAE 49.33 | **artifact_verified_only** | benchmark + metric card `ridge_x_bins` veteran ALL MAE 49.330685 | `season_ppr_card.PUBLISHED_PRODUCTION_MAE=49.71` **contradicts** 49.33. |
| Eligible forecast experiments = 0 | **verified** | registry JSON 15 candidates, Counter rejected=9 blocked=6 eligible=0; `research_loop_status.csv` n_eligible=0 | Eligibility is a status string plus non-empty failure/PIT fields; no runner is registered even if flipped. |
| Intervals uncalibrated | **verified** | `INTERVAL_STATUS_DEFAULT`; all 978 current-board rows `interval_status=uncalibrated`; coverage CSV many `within_tolerance=no` | ALL/ALL coverage row is `yes` but module still labels uncalibrated. |
| `promotion.evaluate()` only pick-affecting path | **contradicted** | `evaluate()` never writes pick (`writes_pick_dispatch=False`); `apply_2026` writes `e_ppg` with no `promotion` import; `pick` reads that board | Evaluate is the research gate, not the production writer. |
| Frozen surfaces cannot be changed by research/FSE except via promotion | **partially_verified** | AST allowlist + FSE denylist + tests; apply-2026 remains an ungated production writer | Documentation-only freeze for several surfaces. |
| FSE channel ID `UCnW5EElk92fFI1htFAKKunQ`, lookback 21 | **verified** (config + last manifest) | `config/fse_monitor_config.json`; CLI default 21; manifest channel_id and lookback_days=21 | Live RSS not re-queried. |
| Window 2026-08-07 through 2026-08-28 inclusive, as-of 2026-08-28 UTC | **artifact_verified_only** | manifest window_start/end; index pub min 2026-08-07T19:00:12Z max 2026-08-28T20:51:17Z | Real-time channel completeness **not_verified**. |
| Videos indexed = 29; captions 14/14/1 | **contradicted** | index n=37; transcript_status available=14, retrieval_failed=22, disabled=1 | Manifest `n_transcripts_failed=23` counts failed+disabled. |
| Timestamped claims = 133 | **verified** | claims CSV 133 rows; 0 missing `transcript_hash`; 0 orphan video_ids | All 14 available transcripts are `caption_type=auto_generated`. |
| Retrospective suppressed = 57 | **verified** | `primary_claim_type=retrospective` 57; `current_alert` True on those = 0 | 9 injury rows also `current_alert=False` (expiry / “coming off ACL” style). |
| Label-only annotations = 1; Kittle `official_roster_active` / `partially_confirmed` | **verified** | `fse_label_only_annotations.csv` 1 row; scores copied not recalculated | Roster ACT is not a PUP-exit transaction wire. |
| `score_changed_by_fse` / `pick_changed_by_fse` false | **verified** (stored join) | context 222/222 false; annotation flags false; board has zero FSE columns | Residual: cannot prove every future write path without dynamic tracing. |
| Caption retry 24h exp backoff, max 3/run, 6/day; hydrate cap 5 | **partially_verified** | config + `plan_caption_fetches` / `record_caption_attempt`; last run `n_retries_attempted=0`, `n_retries_skipped=23`, `n_cached=14` | Concurrent-run counter safety **not_verified**. Last run did not exercise retries. |
| Full test suite 202 passed | **verified** | this audit: 202 passed, 51.35s | 144 ConstantInputWarning from `test_season_ppr_card.py`. |
| Rookie incumbent n=1463 MAE=50.18 | **artifact_verified_only** | `reports/rookie_forecasting_methodology.md` and research-status MD; code in `rookie_features.py` | Report itself says join is incomplete and closer to a **position mean**. No independent recompute. |
| Depth charts stale max 2024 | **verified** | parquet season min 2010 max 2024; n_2026=0 n_2025=0 | — |
| injuries_2026 fetched_empty | **verified** | parquet shape (0,0); ingest_manifest `injuries_2026: 0` | Empty ≠ healthy. Overlay not applied (`overlay_applied_to_e_games` all False). |
| Working tree clean | **contradicted** | porcelain 107 | HEAD is an initial commit; most research/FSE code is untracked. |

---

## Score and model audit

### Scoring contract

Canonical spec: `src/ppr_engine/scoring_spec.py`.

| Category | Value (`config.py` + `scoring_spec()`) |
|---|---|
| Version | `ppr_8team_v1` |
| League | 8 teams, 1QB/2RB/2WR/2FLEX/1TE, not superflex, 15 rounds |
| Pass | 0.04 / yard, 4 / TD, −2 INT |
| Rush | 0.1 / yard, 6 / TD |
| Rec | **1.0 PPR**, 0.1 / yard, 6 / TD |
| Fumble lost / 2-pt | −2 / +2 |

`scoring_hash()` = SHA256 of sorted JSON spec, truncated to 16 hex chars. Runtime equals `LOCKED_HASH` = `dae0e05e986e5fe0`. `assert_locked_scoring()` raises `SystemExit` on mismatch. Research loop, metric card, FSE config, overlay artifacts, draft-decision summary, and benchmark history all embed this hash.

**Classification:** enforced lock, not documentation-only.

### Score-bearing field map

| Field | Canonical owner | Read locations | Write locations | Output artifacts | Mutation guards | Research/FSE write path found? |
|---|---|---|---|---|---|---|
| `e_ppg` | `apply_2026` via `points.predict_e_ppg` (ridge) | pick, DraftScore, FSE context copy | `apply_2026.py` ~L264 | `board_2026.csv`, `_8`, current research board | FSE `SCORE_DENYLIST`; asof `SCORE_COLUMNS` | FSE: blocked. Research loop writes **display** `current_season_ppr_board.csv`, not live `board_2026`. |
| `e_games` | `availability.e_games_pooled` bins | pick (indirect via e_points/health), DraftScore `e_points=e_ppg*e_games` | apply_2026 / availability | boards | denylists; overlay off | Overlay score-write disabled. FSE copies for display. |
| `e_points` | product `e_ppg * e_games` in `draft_score.py` ~L231 | display, context | apply/draft_score | boards | denylists | No FSE mutation. |
| `e_ppg_z` | `points.attach_e_ppg_z` | DraftScore δ | apply | boards | denylist | No FSE mutation. |
| `p_model` / `p_elite` | Spec A logit `model.PE_FEATURES_A` | pick reach tests | apply/backtest | boards | denylist | Research isolation tests. |
| `health_factor` | historical availability; overlay gated | pick `info_confidence` | `live_status.apply_live_status` (`fillna(1.0)` if missing) | boards | overlay production false | Missing-value fill is a separate risk (see findings). |
| `draft_score_*` | `draft_score.py`; δ from `e_ppg_z` only | pick engine order | apply | boards | FSE denylist includes `draft_score_r1_3/r4_6/r7_plus/base` | No column named `DraftScore` on CSV (lowercase band columns). |
| `draftscore_rank` | display/join | FSE context | trust/definitive board paths | `draft_prep_board.csv`, FSE context | not in FSE SCORE_DENYLIST | Rank is navigation; FSE copies it, does not recompute. |
| `pick` / queue / recommendation | `pick_dispatch.run_pick` | CLI | pick, apply queue files | `queue_2026.csv`, pick cards | FSE `_BLOCKED_NAME` regex | FSE cannot write those filenames. |
| `slot` | `slot_policy_current.json` | pick, apply | config file (human) | board meta `slot_policy_version=682aaf372e78d18e` | tests `test_slot_policy.py` | No FSE write. |

### Frozen-surface verification

| Surface | Location | Current value | Tests | Mutation paths | Class |
|---|---|---|---|---|---|
| Spec A | `model.py` `PE_FEATURES_A`; `PE_FEATURES = PE_FEATURES_A` | role/volume logit features | `test_research_isolation`, championship swaps keep `p_elite` | apply-2026 / analyze / backtest rewrite boards using it | **mutable_with_guard** (code-defined; no runtime freeze file). Convention + tests. |
| DraftScore | `draft_score.py`; silent-fill test `test_draftscore_delta_is_e_ppg_z_only` | δ = `e_ppg_z`; `e_points = e_ppg * e_games` | `tests/test_silent_fill_evals.py` | apply-2026 recomputes from live `e_ppg` | **mutable_with_guard** — formula frozen by tests; **inputs** follow live ridge `e_ppg`. |
| Slot policy | `config/slot_policy_current.json`; hash `policy_version()` | slot 1 `follow_mode=engine`; title Δ 0.0487 CI **[-0.0833, 0.1728] includes 0** | `test_slot_policy.py`, `test_gates.test_wrong_slot_and_league_fail` | editing JSON changes `slot_policy_version`; pick checks meta | **verified_frozen** as artifact+hash, **not** statistically locked to a title win. |
| `ppr-engine pick` | `pick_dispatch.run_pick` | reads `board_2026.csv`; ADP 72h block; `--allow-stale` | `test_gates`, `test_pick_protocol` | only allowlisted importers (`cli`, `apply_2026`, `draft_readiness`) | **verified_frozen** import surface; **mutable** output if invoked. |
| `apply_2026.py` | `apply_2026.apply_2026` | writes live `e_ppg` ridge | failure-audit test that audit module does not assign live e_points | CLI `apply-2026` / `run` | **mutable_without_guard** relative to promotion. This **is** the production writer. |
| `EP_FEATURES` | `points.py` L12–53 | lagged volume/PPG/age per pos | failure-audit lineage test | editing the dict changes ridge | **frozen_by_convention_only** plus registry `freeze_EP_FEATURES` note. No hash lock. |
| overlay `production=false` | `config.py` + `overlay_gate.json` | False / policy off / passed false | `test_live_status`, `test_trust_flags.test_overlay_label_does_not_claim_e_games_was_cut` | flipping `LIVE_OVERLAY_PRODUCTION` or rewriting gate JSON | **verified_frozen** in current tree; **mutable** by config edit without promotion. |

### Research loop

Sequence in `run_season_ppr_research_loop` (`season_ppr_research_loop.py` L517+):

1. `assert_locked_scoring`
2. Phase A pytest (skippable via `--skip-pytest`) — **fail-closed** if pytest fails
3. Phase A integrity — **fail-closed** if `critical_fail`
4. Phase B locked benchmark `reconfirm_published` — if unstable, **prints DRIFT and continues** (not fail-closed for later phases)
5. Phase C load registry, persist copy to `output/`, select `status==eligible` with named failure + PIT fields
6. Phase D isolated experiments — empty list today; rejected/blocked IDs refused even if passed in
7. Phase E freshness ledger, `current_season_ppr_board.csv`, rookie foundation, recovery plan, status CSV, markdown

Last stored run: `output/research_loop_status.csv` as-of 2026-08-28, pytest True, n_eligible 0, n_experiments 0, intervals_calibrated False, picks_affected False, scoring_hash `dae0e05e986e5fe0`.

### Incumbent benchmark

- Formula: prior-year PPG × walk-forward production-bin `e_games` (`INCUMBENT_ARM="prior_ppg_x_bins"`).
- n=6,534 matched veteran player-seasons; MAE **45.050** (mean absolute error on season PPR, micro-averaged over player-seasons in the card/benchmark tables).
- Ridge reconstruction MAE **49.331** on the same rows.
- `picks_affected=False` on benchmark history rows.
- **Not independently rerun** this audit → **artifact_verified_only**.

### Ridge display identity

- Fit: `points.fit_e_ppg` / `predict_e_ppg` on `EP_FEATURES`.
- **Live board `e_ppg` is this ridge**, not a column labeled `display_ridge`. `board_2026_8.csv` has no `incumbent_veteran_season_ppr` column.
- Research board `current_season_ppr_board.csv` **does** separate `incumbent_veteran_season_ppr` vs `display_ridge_season_ppr`.
- Pick consumes live `e_ppg` → ridge enters the recommendation.
- Labeling on the **draft-facing** board is **inadequate** (finding H-RIDGE).

### Experiment registry (raw count)

15 candidates. **Eligible = 0.**

| Candidate | Status | Named failure slice | Proposed input | PIT valid? | Why not promoted |
|---|---|---|---|---|---|
| REJ-volume-on-prior-ppg | rejected | veterans n=6534 collinear volume | EP volume block | lagged features exist | Δ +2.97 MAE 47.84 |
| REJ-efficiency-age-on-prior-ppg | rejected | veterans | volume+eff+age | lagged | full EP Δ +3.00 |
| REJ-v4-v6a-x-bins | rejected | isolated PPG ≠ season PPR | v4/v6a × bins | P2 card | CI through 0 |
| REJ-trees-on-frozen-matrix | rejected | same inputs | LGBM/XGB | linear_vs_tree | trees lost |
| REJ-raw-xfp | rejected | skill | raw xFP | v5 audit | lost to v4 |
| REJ-generic-oc-flags | rejected | ALL | new_hc/oc/qb | oc_profiles | lost/neutral |
| REJ-vacated-volume-shrink | rejected | team_change | shrink k=8 | P3 | MAE 49.56 vs 46.39 |
| REJ-hazard-as-fifth-arm | rejected | WR season PPR / titles | hazard e_games | P1 | title Δ=0; DraftScore ignores e_games |
| REJ-conformal-as-confidence | rejected | display intervals | P10/P90 | P4 | coverage fail |
| BLK-charted-routes-replace-snap-proxy | blocked | WR/TE high games | true routes **replace** snap proxy | **not in repo** | no PIT overlap |
| BLK-preseason-rz-role | blocked | RB RZ | new RZ source | none beyond lost features | blocked |
| BLK-official-depth-chart-remap | blocked | movers | as-of DC snapshots | max season 2024 | stale |
| BLK-college-rookie-production | blocked | first-year | college box | **not ingested** | blocked |
| BLK-ybc-yac-player-vs-context | blocked | efficiency residual | YBC/YAC | not in repo | blocked |
| BLK-official-injury-score-write | blocked | e_games overlay | official IR/PUP | 2026 empty; hist overlay failed | blocked |

### Promotion gate

`promotion.evaluate()` (`promotion.py` L149–204):

- Default deny. Missing bars fail.
- Requires scoring hash == `dae0e05e986e5fe0`.
- Bars: oos_mae (candidate MAE < incumbent and Δ CI hi < 0), cohorts, year-block CI hi < 0, championship title CI lo > 0, disruption disclosed.
- `writes_pick_dispatch` **always False**. Even complete pass + `production_live` still refuses write (`test_evaluate_refuses_live_write_even_when_bars_pass`).
- Callers: `promotion-eval` CLI (writes JSON only), tests.
- **Direct answer:** it is the only **approved research authorization function**, and it cannot itself mutate pick. It is **not** the only code path that can change pick-affecting outputs. `apply-2026`, `run`, and any editor of `board_2026.csv` can. Static analysis cannot see out-of-process CSV edits.

### Uncertainty calibration

- Fields: `season_ppr_interval_{lower,median,upper}`, `interval_status`.
- Status is a real column, not just report language.
- Coverage: 7–13% tail target; ALL/ALL within tolerance; QB/TE ALL, most completeness tiers, team_change **fail**.
- Confidence claims should be **suppressed** today. `data_completeness` is not confidence.

### Rookie baseline

- Separate module `rookie_features.py`; college production `not ingested` (`rookie_feature_lineage.csv`).
- Incumbent definition: walk-forward position × draft-round mean of historical first-year season PPR.
- Claimed n=1,463 MAE=50.18 is **report-level** (`reports/rookie_forecasting_methodology.md`); the same report says the draft-round join is incomplete and the number is close to a **position mean**.
- **Not** a college-production win.
- `years_exp=0` on `board_2026_8.csv` includes 30 players with NFL `games_prior` (Jeanty 17 games, 14.3 PPG). 2025 draftees on a 2026 board are **not** zero-stat rookies. Dual identity is a real defect.

---

## Data / PIT audit

### Source catalog

| Source | Used by | Type | Depth | Latest | Retrieval | As-of? | PIT-safe? | Status | Failure semantics |
|---|---|---|---|---|---|---|---|---|---|
| nflverse rosters | labels, FSE verify | roster | 2010–2026 | 2026 n=2930 | ingest 2026-08-26 | season/week columns present | label use: ok; not a transaction wire | live-enough cache | missing file fail |
| nflverse injuries (hist) | hist health, overlay backtest | injury weeks | 2010–2025 in `injuries` n=85931 | 2025 | 2026-08-26 | week dates | hist overlay failed gate | cached | — |
| injuries_2026 | overlay / FSE verify | injury | **empty** | none | fetched empty | n/a | **not** a health source | **fetched_empty** | must not assert healthy |
| depth_charts | labels / blocked remap | weekly DC | 2010–**2024** | 2024 | 2026-08-26 | week | **not** PIT for 2026 role | **stale** | tests block fabricating 2026 DC |
| draft_picks | rookie labels | draft capital | 1980–2026 | 2026 n=257 | 2026-08-26 | season | preseason label ok | available | unmatched incomplete |
| player weeks / pbp / snaps | features, ridge, bins | stats | through 2025 in ingest seasons list | 2025 | 2026-08-26 | lagged prev_* | lagged columns intended PIT | cached | — |
| ADP FFC | board, pick freshness | market | snapshot | fetched 2026-08-26T04:46Z | snapshot parquet | fetch time ≠ published time | navigation only | **stale vs 72h pick block at audit** | pick raises unless `--allow-stale` |
| college / CFBD | — | — | — | — | not ingested | — | — | **blocked** | — |
| charted routes / YBC-YAC | — | — | — | — | not in repo as PIT tables | — | — | **blocked** | — |
| FSE YouTube | monitor only | captions | 21-day window | index through 2026-08-28 | last monitor 2026-08-29T00:10Z | `published_at_utc` | window filter uses publish time | **partial** (14/37 transcripts) | retrieval_failed ≠ no claims |

### Injury source

- File exists; shape **(0, 0)** — empty file, not absent, not schema-populated.
- Manifest: `injuries_2026: 0`.
- Consumers: overlay (off), asof bus, FSE `verify_claims` (empty → `no_official_source_found` for body-part claims), research freshness.
- `current_season_ppr_board.csv`: `injury_or_eligibility_status=label_only_fetched_empty` on 978/978; `overlay_applied_to_e_games=False` on 978/978.
- **Cannot** conclude players are healthy. Production overlay writes disabled. Residual: `live_status.py` L414 `health_factor.fillna(1.0)` treats **missing historical factor** as 1.0, which is not the 2026 empty table but can still look like “fully healthy.”

### Rosters, draft picks, depth charts

- Rosters 2026 present (labels). Draft picks 2026 present (labels).
- Depth charts stale (2024). Tests: `test_depth_chart_not_simulated_from_stale_year`.
- Team-change / ADP-roster conflict: `trust_flags` label-only; `test_adp_vs_roster_conflict`. Static inspection: labels should not enter `e_ppg`. Not re-simulated end-to-end this audit.

### As-of enforcement

- `asof_bus.py`: no `published_at` → `AsOfRejected` (`test_no_published_at_rejected`).
- Label-only cannot write `e_games` (`test_label_only_cannot_write_e_games`).
- FSE window uses `published_at_utc`, not fetch time (`test_window_uses_published_at_not_fetch_time`).
- Timezone: FSE as-of UTC; yt-dlp upload date normalized (`test_ytdlp_upload_date_normalizes_to_utc`).
- Adversarial cases:
  - Future injury in a current file after historical as-of: as-of bus **designed** to reject undated; **not_verified** against a live injuries_2026 file because that file is empty.
  - Roster row with no effective timestamp: rejected by bus tests.
  - Depth chart updated after target date: 2026 DC absent; stale-year simulation blocked by test.
  - YouTube published after as_of: window filter; **code+unit test**, live not re-run.
  - Transcript retrieved later than window from in-window video: cache-first; publish time gates index membership. **partially_verified**.

Research loop freshness mapper reads `injuries.parquet` season==2026 for the `injuries_2026` ledger name, **not** `injuries_2026.parquet`. Two files exist; both empty-for-2026. Fragile but currently consistent.

---

## Draft and pick audit

### DraftScore and ADP

- Purpose: navigation / snake ordering, not a proven title model.
- δ from `e_ppg_z` only (`test_draftscore_delta_is_e_ppg_z_only`). Because live `e_ppg` is ridge, DraftScore **inherits the worse season-PPR identity**.
- Slot-1 title CI in slot policy: **includes 0**. Draft-decision audit: slot1 engine 0.267 vs ADP 0.200, CI **[-0.20, 0.33] includes 0**; **pooled engine 0.092 vs ADP 0.125** (engine worse). Scoring hash on that artifact matches.
- **No statistically supported title improvement over ADP** on the project’s own CIs.
- 19.6% vs 13.7% is explicitly **not** this DraftScore (`draft_decision_audit_summary.json` note).

### Pick dispatch

Path: CLI `pick` → `pick_dispatch.run_pick` → `assert_adp_fresh` (72h, `--allow-stale`) → load `output/board_2026.csv` → slot policy follow_mode → engine/ADP/hybrid → recommendation type.

Consumes: `e_ppg`, `p_model`, `health_factor`, ADP, live_status labels. **No FSE columns** on that CSV.

Does not call `promotion.evaluate()`.

If ADP stale: `StaleAdpError` unless `--allow-stale` (`test_stale_pick_fails_without_override`). Board meta still says `adp_freshness.ok=true` from **board write time** (age 3.8h on 2026-08-26) — that snapshot is **not** current.

### Failure modes found

| Trigger | Behavior | Disclosure | Severity |
|---|---|---|---|
| ADP >72h | pick blocks unless `--allow-stale` | exception | High operational (today) |
| Missing preferred incumbent column | N/A — live board has no incumbent column; ridge `e_ppg` **is** the preferred column | none on CSV | High (identity mix-up) |
| Empty 2026 injuries | overlay not applied; status label on research board | research board yes; live board no equivalent column | High if operator reads health_factor as 2026 clearance |
| Labels as rank modifiers | designed not to; not dynamically proven | — | residual |
| Scoring hash mismatch | `assert_locked_scoring` on writers; pick does not re-hash the board | pick trusts CSV | Medium |
| `--allow-stale` | pick proceeds | flag required | High if used casually |
| `availability-hazard` elif in CLI with **no** `add_parser` | dead handler | CLI inconsistency | Low |

Pick was **not** executed.

---

## FSE monitor audit

### Window / discovery

- Channel lock: ID `UCnW5EElk92fFI1htFAKKunQ`, name Fantasy Stock Exchange, handle `@FantasyStockExchange`. Tests: `test_channel_identity_locked`, RSS without `UC` prefix.
- Default lookback 21 days. Window inclusive 2026-08-07 00:00Z – 2026-08-28 23:59:59Z.
- Index: **37 unique `video_id`**, 6 shorts (`is_short=True`), pub range inside window.
- Caption accounting: **14 available / 22 retrieval_failed / 1 disabled**. Hypothesis 29 / 14/14/1 is **stale**.
- Last run: `source_method=injected` (not a live RSS proof), `n_cached_transcripts=14`, retries 0 attempted / 23 skipped, first_fetch 0. Live coverage **not_verified**.
- Transcript files: 14 canonical `.txt`; 14 canonical `.json` plus **14 extra hashed** `{id}.{hash}.json` (immutability versions). Available IDs all have JSON.

### Transcript / claims integrity

- 133 claims, all have `transcript_hash`, all `video_id` in index, all `caption_type=auto_generated`.
- `claim_mode`: interpreted 79, factual 46, projected 6, opinion 2.
- `independent_source_count=1` for all 133 (same-channel repeat ≠ consensus). `test_repeated_claims_are_one_source`.
- Titles not used as transcripts (`test_title_is_not_used_as_transcript`).
- Missing transcript does not fabricate claims (`test_missing_transcript_no_fabricated_claims`).
- Duplicate groups: 23 groups, 19 with size>1, max 13.

### Claim quality sample (faithfulness of extraction, not truth of NFL facts)

All sampled rows are auto-captions.

| Player | Extraction vs transcript | Treatment | Audit label |
|---|---|---|---|
| Josh Jacobs eligibility/suspension | Excerpt matches claim_text; multiple videos both “if/when suspended” and “probably not” | current_alert True; `no_official_source_found` | **faithful** of caption; **contradictory corpus**; not official |
| MarShawn Lloyd “Jacobs suspension” | Claim type **eligibility** on Lloyd; text is Jacobs suspension + Lloyd as GB RB2 | current_alert True | **misleading** entity/type (shared window) |
| George Kittle PUP activation | Matches caption | `partially_confirmed` / `official_roster_active`; scores unchanged | **faithful**; verification **not** confirmed_tier_1 |
| Omar Cooper Jr. Jets trade | Caption pairs Cooper with a Jets week-10 trade narrative | retrospective, current_alert False | **misleading** attachment (2026 draftee / wrong event) |
| Ashton Jeanty ankle/ACL | “does not have a torn ACL. He has a sprained ankle” | injury, current_alert True, `no_official_source_found` | **faithful** of caption; **not** official |
| Mike Evans quadriceps | quad/hamstring caption | injury, current_alert True, no official | **faithful** of caption |
| Alec Pierce PUP/practice | “cleared from the pup… back at practice” | injury, current_alert True, no official; roster ACT noted in tests not as clearance | **faithful** of caption; correctly **not** confirmed |
| Tucker Kraft ACL/full-go | “coming off of his ACL… expected to be a full go” | current_alert **False** (retrospective regex) | **incomplete-but-fair** suppression of current alert |
| Najee Harris ankle | sprained ankle, week one | current_alert True, no official | **faithful** of caption |
| Kenneth Walker foot/practice | one retrospective bust take (not current); one foot/practice current | mixed; current injury `no_official_source_found` | current row **faithful**; team “Chiefs” in caption is **source-context**, not roster truth |
| Brian Thomas Jr. shoulder | shoulder issue then “all right” | current_alert True | **faithful** of caption |
| Jayden Higgins ACL | “tears his ACL… out for the season” | current_alert True, no official | **faithful** of caption; **high-stakes unverified** |
| Alvin Kamara PUP | “starts the season on the pup… don’t know for sure” | current_alert True | **faithful**; speculative caption |
| Malik Nabers ACL | “coming off of the ACL tear” | current_alert False | **incomplete-but-fair** retrospective suppression |

### Verification / annotations

- FSE is never `confirmed_tier_1` (`test_verification_never_auto_confirms_from_fse`).
- Empty injuries → `no_official_source_found`, not healthy.
- Jacobs ACT roster + suspend rumor → `no_official_source_found` (roster ≠ transaction/suspension wire).
- Kittle: `partially_confirmed`, `official_roster_active`, e_ppg **10.85**, e_games **10.199480537647238** identical on board and context.
- Unresolved (no_official_source_found) for Pierce, Jacobs, Jeanty, Walker (injury row), Evans, Najee Harris — matches expected pattern.
- Annotation schema includes player id, type, source/tier, time, verification, label_only, score/pick flags.

### Retry controls

- Config: max_per_run 3, max_per_day 6, base_backoff_hours 24, max_hydrate 5, max_new_fetches 3.
- Ledger persists `by_video` + `attempts_by_day` across process restarts. Last run `attempts_by_day` empty; 22 videos recorded `IpBlocked` with `next_eligible_at_utc` +24h.
- Daily count only for retries (`count_daily=vid in plan["retry_ids"]`).
- Concurrent runs **not_verified**.
- No cookies/CAPTCHA bypass in inspected code. Rate limit 1.0s in config.
- 429/IP block → `retrieval_failed`, not fabricated `no_claims`. Cached 14 reused (`n_cached_transcripts=14`).

### Isolation (strongest supported conclusion)

FSE modules do not import `pick_dispatch` or `draft_score`. Guarded writes raise `FSEMonitorWriteBlocked`. Context join **copies** board scores and forces flags false (`test_context_flags_always_false`, `test_context_scores_unchanged_after_label_only_annotation`, `test_modules_do_not_import_score_writers`).

**Conclusion:** stored artifacts and unit/static tests support **FSE cannot mutate production scores or picks**. Residual risk: dynamic `pandas` column assignment under a name not on the denylist (e.g. a new score alias), or an operator running `apply-2026` after manually editing boards. No environment flag was found that disables the denylist.

---

## Test audit

**Command:** `uv run pytest tests/ -q --tb=line`  
**Result:** **202 passed**, 0 failed, 0 skipped, 0 xfailed, 0 errored, **144 warnings**, **51.35s**.  
**Exit code:** 0.

No `conftest.py`. Warnings: pandas `ConstantInputWarning` in `tests/test_season_ppr_card.py` (Spearman on constant arrays).

### Guardrail coverage matrix

| Assertion | Coverage | Tests |
|---|---|---|
| Research loop excludes non-eligible | **covered** | `test_registry_has_no_eligible_and_blocks_rejected_families` |
| No named failure slice → blocked | **partially_covered** | loop filters empty mechanism; no dedicated “eligible but blank slice” fixture |
| No PIT-valid input → blocked | **partially_covered** | registry blocked rows + loop PIT field check; no adapter that tries to run without source |
| Worse model cannot replace incumbent output | **covered** (research) **not_covered** (live apply) | promotion MAE/CI tests; apply-2026 still writes ridge |
| Uncalibrated ≠ confidence | **partially_covered** | interval_status field + P4 tests; no test that UI strings cannot say “confidence” |
| Empty injury ≠ health / no overlay | **partially_covered** | FSE verify empty injuries; trust overlay label test; `health_factor.fillna(1.0)` not fully forbidden |
| Stale DC ≠ production feature | **covered** | `test_depth_chart_not_simulated_from_stale_year` |
| Roster/ADP conflicts labels only | **covered** | `test_adp_vs_roster_conflict`, asof label-only tests |
| FSE claims need timestamp + hash | **covered** | `test_claim_requires_id_pub_hash_timestamp` |
| Failed transcript ≠ claims | **covered** | `test_missing_transcript_no_fabricated_claims` |
| Same-channel repeat ≠ consensus | **covered** | `test_repeated_claims_are_one_source` |
| Retrospective ≠ current alert | **covered** | `test_retrospective_is_not_current_player_state` |
| Official verify cannot elevate FSE | **covered** | `test_verification_never_auto_confirms_from_fse` |
| FSE score writes raise FSEMonitorWriteBlocked | **covered** | `test_label_only_cannot_write_score_fields`, `test_guarded_write_blocks_boards_queues_picks` |
| FSE no import of score/pick modules | **covered** | `test_modules_do_not_import_score_writers` |
| score/pick changed flags stay false | **covered** | `test_context_flags_always_false` |
| Only promotion authorizes pick-affecting change | **partially_covered** | evaluate never writes; **no test that apply-2026 cannot run without evaluate** |
| Scoring hash mismatch fail-closed | **covered** on writers that call `assert_locked_scoring`; pick CSV trust **not_covered** | `test_assert_locked_scoring_matches_published_hash` and many module locks |

### Proposed tests (not added)

1. `test_apply_2026_does_not_claim_promotion_authorization` — fixture board; assert apply does not call evaluate; document that live e_ppg is ridge. Failure mode: future “promotion required” comment lying.
2. `test_board_csv_labels_e_ppg_identity` — assert live board has `e_ppg_identity=ridge_x_bins` (today would **fail** — that’s the point).
3. `test_years_exp_zero_excludes_nfl_stat_seasons` — Jeanty-like row must not be years_exp=0 if games_prior>0.
4. `test_empty_injuries_2026_does_not_fillna_health_factor_one` — empty overlay path must not set 1.0 as “cleared.”
5. `test_pick_refuses_stale_board_meta_vs_clock` — meta.ok must not override assert_adp_fresh.
6. `test_fse_shared_window_does_not_attach_eligibility_to_bystander` — Lloyd/Jacobs fixture.
7. `test_eligible_without_named_slice_never_enters_phase_d`.
8. `test_interval_status_uncalibrated_forbids_confidence_token` in generated markdown.
9. `test_manifest_caption_counts_split_failed_vs_disabled`.
10. `test_published_production_mae_constant_matches_metric_card`.

---

## Findings

### F-C1 — Live scores mutate without `promotion.evaluate()`

- **Severity:** Critical  
- **System:** promotion vs apply-2026 / pick  
- **Evidence:** `apply_2026.py` L263–264 writes `e_ppg`; no `promotion` import. `pick_dispatch.py` L833 reads `board_2026.csv`. `evaluate()` L202 `writes_pick_dispatch=False`.  
- **Impact:** The claimed single fail-closed authorization path is not the production write path. Any `apply-2026` regenerates pick-affecting numbers.  
- **Inspection:** `rg promotion apply_2026.py`; read `promotion.evaluate`.  
- **Safeguard:** evaluate cannot write pick; overlay still off.  
- **Remediation:** Either require a promotion artifact before apply writes `e_ppg`, or stop claiming evaluate is the only pick-affecting path. Keep fail-closed.  
- **Acceptance test:** CI fails if apply-2026 is described as promotion-gated while it does not call evaluate; optional hard gate.  
- **Owner:** platform / modeling governance  

### F-C2 — Pick consumes ridge `e_ppg`, not incumbent prior×bins

- **Severity:** Critical (on-clock forecast identity)  
- **System:** apply_2026, pick, DraftScore  
- **Evidence:** `predict_e_ppg` is ridge; metric card ridge MAE 49.33 vs incumbent 45.05; board has no incumbent column.  
- **Impact:** Engine pick is the identity research already lost to the naive reconstruction.  
- **Inspection:** `board_2026_8.csv` columns vs `current_season_ppr_board.csv`.  
- **Safeguard:** research reports state the incumbent correctly; live CSV does not.  
- **Remediation:** Label live `e_ppg` as `ridge_x_bins` / display; do not change numbers without promotion. Optionally ship a labeled incumbent column for human use only.  
- **Acceptance test:** draft-facing artifact names the identity; pick docs match.  
- **Owner:** modeling / UX  

### F-H1 — `years_exp=0` includes full 2025 NFL seasons

- **Severity:** High  
- **System:** roster/experience convention, rookies  
- **Evidence:** Jeanty years_exp=0, games_prior=17, ppg_prior=14.3; 30 such board rows.  
- **Impact:** Rookie baseline and veteran prior-PPG can be misapplied; Jeanty is scored as a matched-history veteran ridge row while flagged zero-exp.  
- **Safeguard:** `matched_history=True` shows NFL stats exist.  
- **Remediation:** Define years_exp as NFL seasons with stats, not draft-class leftover.  
- **Acceptance test:** no years_exp=0 row with games_prior≥1.  
- **Owner:** data  

### F-H2 — ADP older than 72h while board meta still says fresh

- **Severity:** High (ops, before next session)  
- **System:** pick / adp_snapshots  
- **Evidence:** ADP fetched 2026-08-26T04:46Z; audit 2026-08-29; meta captured age 3.8h as ok.  
- **Impact:** Stale market board; pick should block; `--allow-stale` can override.  
- **Safeguard:** `assert_adp_fresh` at pick time.  
- **Remediation:** Surface clock age on every pick card; never trust meta.ok alone. Refresh ADP only under a separate write-authorized task.  
- **Acceptance test:** pick without `--allow-stale` fails when age>72h.  
- **Owner:** ops  

### F-H3 — Empty 2026 injuries are not health; `health_factor.fillna(1.0)` can still look healthy

- **Severity:** High  
- **System:** live_status, overlay, FSE verify  
- **Evidence:** injuries_2026 (0,0); overlay_applied all False; `live_status.py` L414 fillna 1.0.  
- **Impact:** Operator may read board health_factor as 2026 availability.  
- **Safeguard:** overlay production false; FSE does not confirm health.  
- **Remediation:** Distinct `health_factor_source=historical_bins`; never fill 1.0 as “cleared 2026.”  
- **Acceptance test:** empty 2026 injuries cannot set overlay or a “healthy” live_status.  
- **Owner:** data / UX  

### F-H4 — FSE entity resolution can attach the wrong player or claim type

- **Severity:** High (misleading current alerts)  
- **System:** fse_claims  
- **Evidence:** MarShawn Lloyd eligibility row is Jacobs suspension context; Omar Cooper Jr. retrospective Jets-trade window.  
- **Impact:** Draft-day context CSV can highlight the wrong name as eligibility/injury.  
- **Safeguard:** one source count; label-only; not scores.  
- **Remediation:** Shared-window requires primary mention; ambiguous surnames already unresolved in tests — extend to bystander attachment.  
- **Acceptance test:** Lloyd/Jacobs fixture does not mark Lloyd eligibility.  
- **Owner:** FSE / NLP  

### F-H5 — Uncalibrated P10/P90 still shipped on the research board

- **Severity:** High  
- **System:** calibrated_intervals, current_season_ppr_board  
- **Evidence:** interval_status=uncalibrated; coverage failures; columns still named interval_lower/upper.  
- **Impact:** Easy to read as confidence bands.  
- **Safeguard:** status field; REJ-conformal registry row.  
- **Remediation:** Rename to `uncalibrated_display_band_*` or drop from operator-facing views.  
- **Acceptance test:** no operator markdown uses “confidence” / “P10” without uncalibrated.  
- **Owner:** UX / modeling  

### F-H6 — Title CIs include zero; pooled DraftScore worse than ADP

- **Severity:** High (strategy overclaim)  
- **System:** slot policy, draft_decision_audit  
- **Evidence:** slot1 CI includes 0; pooled engine 0.092 vs ADP 0.125.  
- **Impact:** Slot-1 `follow_mode=engine` is not a proven title edge.  
- **Safeguard:** policy `confidence: baseline_only`.  
- **Remediation:** Disclose on every pick card; do not tighten policy without CI lo>0.  
- **Acceptance test:** pick output includes “title CI includes 0.”  
- **Owner:** UX / draft  

### F-H7 — Claimed FSE snapshot counts are stale vs artifacts

- **Severity:** High (ops reporting)  
- **System:** FSE index vs prior status language  
- **Evidence:** 37 videos not 29; 22 failed not 14; manifest failed=23 vs index 22+1 disabled.  
- **Impact:** Operators citing 29/14/14/1 are wrong.  
- **Safeguard:** raw CSVs are authoritative.  
- **Remediation:** Always quote index value_counts; split failed vs disabled in manifest.  
- **Acceptance test:** manifest counts = index value_counts.  
- **Owner:** ops  

### F-M1 — `PUBLISHED_PRODUCTION_MAE=49.71` vs stored 49.33

- **Severity:** Medium  
- **System:** season_ppr_card.py  
- **Evidence:** constant 49.71 vs metric card 49.330685 and failure-audit PUBLISHED 49.33  
- **Impact:** Report generator can print the wrong ridge MAE.  
- **Remediation:** Align constants to the locked benchmark.  
- **Acceptance test:** card constant matches veteran ridge MAE ±0.01.  
- **Owner:** modeling  

### F-M2 — Working tree dirty; research/FSE not in HEAD

- **Severity:** Medium  
- **System:** reproducibility  
- **Evidence:** HEAD initial commit 2026-08-25; 71 untracked including all FSE/research modules; tests ran against **working tree**, not SHA 254b858 alone.  
- **Impact:** SHA in this report does not reproduce the audited code.  
- **Remediation:** Commit when explicitly authorized; pin audit SHA to a clean tree.  
- **Acceptance test:** `git status --porcelain` empty on a release tag.  
- **Owner:** platform  

### F-M3 — README / CLI drift

- **Severity:** Medium  
- **System:** docs / cli  
- **Evidence:** README lists ingest/analyze/apply only; `availability-hazard` handler without `add_parser`.  
- **Impact:** Operators cannot discover frozen vs mutating commands from README.  
- **Remediation:** Document command classes; add parser or delete elif.  
- **Acceptance test:** `--help` lists every handled cmd.  
- **Owner:** ops  

### F-M4 — Research loop continues after benchmark drift

- **Severity:** Medium  
- **System:** season_ppr_research_loop Phase B  
- **Evidence:** L544–546 comment: drift stops candidate comparison, not the measurement loop.  
- **Impact:** Display boards can refresh against a drifted bar.  
- **Remediation:** Fail-closed on drift if any experiment would run; always fail-closed before touching live boards (it already does not write live e_ppg).  
- **Acceptance test:** inject drifted MAE → SystemExit when n_eligible>0.  
- **Owner:** modeling  

### F-M5 — FSE SCORE_DENYLIST incomplete aliases

- **Severity:** Medium  
- **System:** fse_transcript_monitor  
- **Evidence:** denylist includes `e_ppg`/`e_games`/`e_points`/`draft_score_*`. Missing aliases: `draftscore_rank`, `blueprint_score`, `score_health_factor`.  
- **Impact:** copy into context is allowed for ranks; a bug writing those on a production path might not trip the denylist if a future join writes the live board.  
- **Safeguard:** `_BLOCKED_NAME` for board/queue filenames.  
- **Remediation:** Denylist all score-adjacent board columns.  
- **Acceptance test:** writing `score_health_factor` via guarded_write raises.  
- **Owner:** platform  

### F-M6 — IpBlocked captions; incomplete 21-day evidence

- **Severity:** Medium  
- **System:** FSE retrieval  
- **Evidence:** 22 IpBlocked; 14/37 transcripts; all auto-captions.  
- **Impact:** Current-alert layer is a subset of FSE speech; silence ≠ no news.  
- **Remediation:** Keep backoff; do not treat missing captions as empty news. Disclose coverage fraction on every review doc.  
- **Acceptance test:** review.md states 14/37.  
- **Owner:** ops  

### F-L1 — Extra hashed transcript JSON files

- **Severity:** Low  
- **Evidence:** 14 extra `{id}.{hash}.json`  
- **Impact:** Immutability versions; slightly confusing inventory.  
- **Remediation:** Document the naming scheme.  
- **Owner:** ops  

### F-I1 — Scoring hash lock holds

- **Severity:** Info  
- **Evidence:** runtime hash match; tests pass.  

### F-I2 — Overlay remains off; FSE flags false

- **Severity:** Info  
- **Evidence:** overlay_gate.json; 222/222 flags.  

### F-I3 — Registry standards were not lowered

- **Severity:** Info  
- **Evidence:** 0 eligible; stop condition text in research_loop_status.csv.  

---

## Remediation roadmap

### Before next draft session

1. Treat `ppr-engine pick` as **ridge-based navigation**, not the 45.05 incumbent. Print identity + “title CI includes 0” on the card.  
   **Accept:** card text names `ridge_x_bins` and uncalibrated intervals.  
2. Do not use `--allow-stale` unless ADP is knowingly accepted. Prefer a write-authorized ADP refresh **after** this audit.  
   **Accept:** pick without flag fails if age>72h.  
3. Empty 2026 injuries: **no health conclusions**. Ignore FSE current alerts except as a manual checklist against official NFL/team sources.  
   **Accept:** operator checklist lists Kittle as roster-ACT label only; Jacobs/Jeanty/Evans/Walker/Pierce/Harris/Higgins unverified.  
4. Do not read P10/P90 as confidence.  
5. Fix MarShawn Lloyd / Omar Cooper review notes by hand if those names appear in the context CSV.

### Before next research rerun

1. Align `PUBLISHED_PRODUCTION_MAE` with 49.33.  
2. Split injuries_2026 ledger path to the actual empty parquet.  
3. Add the missing guardrail tests listed in §Test audit (do not add them in this audit).  
4. PIT provenance for any new registry flip: named slice + as-of snapshots **before** `status=eligible`.  
5. Manifest caption counts: failed vs disabled.

### Longer term

1. Historic as-of archives (injuries, depth charts, transactions).  
2. Separately validated role/injury models — not FSE.  
3. College feature store only if it can beat the draft-capital incumbent with CIs.  
4. Reproducible commits so an audit SHA matches the code that ran.  
5. Decide whether live `e_ppg` should ever become prior×bins — **only** via an explicit promotion + apply contract, not by lowering gates.

Do not recommend auto score changes from analyst captions. Do not lower eligibility/PIT/CI standards to fill the registry.

---

## Final operator guidance

**Safe to use today (with the caveats above):**

- Scoring definition `ppr_8team_v1` / hash `dae0e05e986e5fe0` as the league math.
- Research incumbent **prior PPG × bins (MAE 45.05, n=6534)** as the **best currently evaluated** veteran season-PPR identity — on research artifacts, not as what pick currently optimizes.
- Overlay **off**.
- FSE monitor as a **timestamped caption log** for human review. Kittle: official roster ACT, partially confirmed, **scores unchanged**.
- Slot policy as a **documented follow_mode**, not a proven title edge.

**Requires manual verification:**

- Any injury, PUP, suspension, or practice claim (Jacobs, Jeanty, Evans, Pierce, Walker, Harris, Higgins, Kamara, Thomas). Empty nflverse 2026 injuries ≠ cleared.
- Roster vs ADP team mismatches (labels).
- ADP values (snapshot 2026-08-26).
- Auto-caption entity attachments (Lloyd, Cooper).

**Do not use as:**

- Calibrated confidence intervals.
- Official confirmation (FSE, titles, descriptions).
- A claim that DraftScore beats ADP on titles.
- A claim that an eligible forecast candidate exists.
- A claim that `years_exp=0` means “no NFL stats.”
- `--allow-stale` pick as a silent default.

**Before any numerical forecast or pick-policy change:**

1. Scoring hash still `dae0e05e986e5fe0`.  
2. Registry row `eligible` with named failure slice **and** PIT-valid source.  
3. Walk-forward MAE beats incumbent with CI hi < 0; required cohorts; year-block CI; championship title CI lo > 0 if pick-affecting.  
4. `promotion.evaluate()` returns promotable **and** a separately specified writer is authorized (today evaluate still will not write pick).  
5. Overlay remains fail-closed unless its own backtest passes.  
6. FSE stays label-only.

---

## Appendix: artifact reconciliation

### Repository

- SHA `254b8584a7fcc7ca9ec246a1f4b88f0e31165519` on `main`  
- Working tree **dirty** (36 modified, 71 untracked)  
- `output/**` and `data/cache/**` gitignored  
- No `AGENTS.md`, `CONTRIBUTING.md`, or Makefile  
- Reproducibility mechanism: `uv sync` + `uv.lock` + `uv run pytest` / `uv run ppr-engine`

### CLI classification (parser source `cli.py`)

| Command | Module | Use | RO? | Cache? | Output? | Score/pick? | Net? | Audit-safe? |
|---|---|---|---|---|---|---|---|---|
| ingest | ingest.run_ingest | fetch nflverse/ADP | no | yes | no | no | yes | no |
| analyze | features+analysis | feature matrix | no | maybe | yes | indirect | no | no |
| backtest | backtest | Spec A holdout | no | no | yes | no | no | no |
| apply-2026 | apply_2026 | **live board** | no | no | yes | **yes** | no | no |
| reports | reports | markdown | no | no | reports | no | no | no |
| audit | audit | diagnose | no | no | yes | no | no | no |
| draft-backtest | draft_backtest | sims | no | no | yes | no | no | no |
| championship-audit | championship_audit | MC titles | no | no | yes | no | no | no |
| turn-policy-grid | turn_policy | slot grid | no | no | yes | no | no | no |
| te-tier-grid | te_tier | TE grid | no | no | yes | no | no | no |
| pick | pick_dispatch | **live pick** | no | no | yes | **yes** | no | no |
| refresh-adp | adp_snapshots | FFC fetch | no | yes | snapshot | no | yes | no |
| draft-readiness | draft_readiness | audit+tree | no | no | yes | no | no | no |
| overlay-backtest | overlay_backtest | overlay gate | no | no | yes | gate JSON | no | no |
| media-backtest | media_draft_backtest | research | no | no | yes | no | no | no |
| consistency-audit | consistency_audit | reconcile | no | no | yes | no | no | no |
| projection-v2 | projection_v2 | research | no | no | yes | no | no | no |
| projection-baseline | projection_baseline | research | no | no | yes | no | no | no |
| projection-championship | projection_championship | research MC | no | no | yes | no | no | no |
| ppr-points-audit | ppr_prediction_audit | research | no | no | yes | no | no | no |
| ppg-v4 / v4-sim / v5 / v6-rolling | respective | research | no | no | yes | no | no | no |
| player-explainability | player_explainability | research; `--refresh-ftn` nets | no | maybe | yes | no | maybe | no |
| volume-simplex | volume_simplex | research | no | no | yes | no | no | no |
| definitive-board | definitive_board+trust | display board | no | no | yes | no | no | no |
| linear-vs-tree | linear_vs_tree | research | no | no | yes | no | no | no |
| hazard-championship | hazard_championship | research | no | no | yes | no | no | no |
| oc-profiles | oc_profiles | research | no | no | yes | no | no | no |
| season-ppr-card | season_ppr_card | metric card | no | no | yes | no | no | no |
| team-change-remap | team_change_remap | P3 | no | no | yes | no | no | no |
| calibrated-intervals | calibrated_intervals | P4 + board patch | no | no | yes | no | no | no |
| season-ppr-failure-audit | season_ppr_failure_audit | research | no | no | yes | no | no | no |
| draft-decision-audit | draft_decision_audit | research | no | no | yes | no | no | no |
| season-ppr-research-loop | season_ppr_research_loop | loop | no | no | **yes** | no live e_ppg | no | no |
| asof-bus | asof_bus | labels | no | no | yes | no | no | no |
| promotion-eval | promotion | gate JSON | no | no | `promotion_eval.json` | never pick | no | no (writes output) |
| fse-monitor | fse_transcript_monitor | 21-day monitor | no | ledger+transcripts | **yes** | denylist | **yes** | no |
| run | ingest+analyze+backtest+apply+reports | full pipeline | no | yes | yes | **yes** | yes | no |
| availability-hazard | handler exists, **no parser** | dead | — | — | — | — | — | n/a |

### Output hashes (SHA256 prefix 16) and row counts

| Artifact | SHA16 | Notes |
|---|---|---|
| board_2026.csv | 5343c1f7c6b9bb0f | 222 rows; identical bytes to `_8` |
| board_2026_8.csv | 5343c1f7c6b9bb0f | 222; no FSE cols; Kittle e_ppg=10.85 |
| board_2026.meta.json | 9e979f3b69a7e0f9 | slot_policy_version `682aaf372e78d18e` |
| draft_prep_fse_context.csv | 44c2581296115ff4 | 222; flags all false |
| fse_recent_video_index.csv | 72df71dc454a77c1 | 37 videos; 14/22/1 |
| fse_transcript_quality_report.csv | 47c3d780ed2079e5 | 37 |
| fse_recent_transcript_claims.csv | 554d42d0ac7d7f1f | 133; 57 retrospective; 58 player-state current_alert |
| fse_recent_claim_changes.csv | d24e09b439bbb203 | present |
| fse_monitor_run_manifest.json | fc928c225e260513 | as-of 2026-08-28; run_at 2026-08-29T00:10:10Z |
| fse_label_only_annotations.csv | d2bce9f35a2db566 | 1 Kittle |
| season_ppr_benchmark_history.csv | e42fffe12c36328e | prior 45.050; ridge 49.331; n=6534 |
| season_ppr_metric_card.csv | ac98e01341b226a4 | four arms |
| current_season_ppr_board.csv | c5f6d708e40adc42 | 978; uncalibrated; overlay false |
| interval_coverage_report.csv | 7331ad21b3af53c4 | mixed within_tolerance |
| overlay_gate.json | b4ecab1944054dee | production false |
| draft_decision_audit_summary.json | fd4450d1576d5345 | hash dae0e05e986e5fe0 |

Manifest `source_hashes.index/claims/quality` match the CSV SHA256 prefixes above.

Kittle board vs context: e_ppg 10.85, e_games 10.199480537647238, e_points 110.66436383347254 — **identical**. No FSE-attributable score change.

### FSE claim/index join

- 0 claims with video_id missing from index  
- 0 claims missing transcript_hash  
- independent_source_count all 1  
- verification: not_verifiable_opinion 66, no_official_source_found 44, unverified 22, partially_confirmed 1  
- No `confirmed_tier_1` rows  

### Command log (this audit)

```
git branch -vv && git rev-parse HEAD && git log -1 && git status --porcelain
uv run python -c "import sys; print(sys.version)"
uv run python  # inspection scripts: scoring, parquet, CSV reconciliation
uv run pytest tests/ -q --tb=line
# 202 passed, 144 warnings in 51.35s
```

No `fse-monitor`, ingest, apply-2026, pick, or research-loop execution.

---

*End of audit report.*
