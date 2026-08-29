# 6-team 26-round draft assistant

Generated 2026-08-28. Product id `six_team_26round_v1`. Scoring lock `ppr_8team_v1` / `dae0e05e986e5fe0` **unchanged**. Frozen 8-team 15-round `ppr-engine pick` path is **not** mutated.

## Capabilities

- Simulate the full 6×26 snake board (156 picks), remaining pool, and taken picks by round / team / player.
- Roster: **2QB, 3RB, 3WR, 2TE, 3FLEX (RB/WR/TE), 2K, 1DEF**. Bench = 26 − 16 listed starter slots = **10**. (The brief’s 26−12=14 does not match that starter list; listed slots win.)
- After each pick, remaining is updated in **O(remaining)**; scarcity, next-pick ADP-greedy survival, reach vs wait, and 1 primary + alternatives with reasons are recomputed from precomputed player rows.
- Recommendations use the **authorized forecast identity** (`prior_ppg_x_bins`) via `board_contract`. ADP and DraftScore are **navigation context**, not forecast replacement.
- Label-only flags: team change, roster/ADP conflict, FSE attached, empty 2026 injuries (not health), stale depth charts (max 2024 ≠ 2026), uncalibrated intervals, DraftScore title CI includes 0.
- CLI: `uv run ppr-engine draft-live --league 6 --rounds 26 --slot 1 --board PATH [--taken "Name1,Name2"] [--display-only] [--html]`

`--html` writes a local snapshot `output/six_team_draft_live.html`. This is not a live React app and not a validated pick surface.

## Authorization behavior

- Pick-eligible boards must pass `validate_pick_board_contract` (incumbent or approved_candidate, scoring lock, sidecar manifest, 72h ADP when ADP-aware).
- **Fail closed** if unauthorized. `--display-only` continues with the banner **DISPLAY-ONLY — NOT A VALIDATED PICK**. That mode is not a contract, ADP, or scoring-lock bypass.
- `--allow-stale` is **not** accepted. 72h ADP policy is not lowered.
- This command **rejects** `--league`/`--rounds` other than 6/26 so it cannot silently replace `ppr-engine pick`.
- FSE/YouTube are never numeric inputs. Empty injuries ≠ healthy. Stale DC ≠ 2026 truth.
- Uncalibrated intervals are not confidence, probability, or guaranteed P10/P90.
- DraftScore title CIs include 0 — no proven title advantage vs ADP.

Do **not** treat a recommendation against a production unauthorized board as a success demo. Tests use fixtures + `tmp_path`.

## Latency design

1. Load board once; map rows to player dicts (e_points, ADP, DraftScore, flags).
2. Keep `remaining` as a list; `apply_pick` filters that list (O(n remaining)).
3. `recommend` scans remaining once: roster need, ADP-greedy “gone before next,” scarcity vs starter demand, sort by authorized e_points plus need/scarcity additives.
4. No ingest, no ADP refresh, no YouTube, no model refit during a pick.

Target: seconds, not minutes, after the initial board load.

## Limitations

- K/DEF only appear if the board has those positions; many skill-only boards will show an empty K/DEF pool (flagged by scarcity remaining=0).
- Opponent “gone before next” uses ADP-greedy field, not a fitted opponent mix.
- Need additives (starter +25, flex +12) are roster heuristics, not a new forecast identity.
- `opportunity_share_v1` is **not** wired into this assistant.

## Usage

```text
uv run ppr-engine draft-live --league 6 --rounds 26 --slot 1 --board PATH
uv run ppr-engine draft-live --help
```

`--taken` is overall-pick order. Session snapshot: `output/six_team_draft_live_snapshot.json`.

8-team live picks remain: `uv run ppr-engine pick ...`
