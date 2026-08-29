# Fantasy Stock Exchange 21-day (3-week) transcript monitor

## Research-only / label-only boundary

This monitor is **not** a projection model, expert-ranking override, ADP substitute, or news-based score-adjustment system. It must never automatically change `e_ppg`, `e_games`, `e_points`, `e_ppg_z`, `p_model`, `health_factor`, DraftScore, Spec A, slot policy, the overlay gate, or `ppr-engine pick`. Current YouTube commentary cannot be point-in-time backtested as a historic season-projection source merely because it is timestamped today.

**Allowed:** show mentions; preserve exact claim + transcript timestamp + video metadata; classify; flag for human review; link existing display labels without changing them; official-source verification workflow; daily diffs.

**Forbidden:** treat rankings/must-draft as numeric projections; auto haircut or role remap; treat FSE as official injury/roster/eligibility/depth-chart source; ingest undated items; call a mention confirmed because the channel published it; write production board score columns or queue/pick files.

Scoring lock: `ppr_8team_v1` / `dae0e05e986e5fe0` (runtime `dae0e05e986e5fe0`). Overlay remains `production=false`. `promotion.evaluate()` remains the only fail-closed route to a pick-affecting change. FSE modules do not import `pick_dispatch` or `draft_score`.

**Frozen-surface confirmation:** Spec A, DraftScore, slot policy, `ppr-engine pick`, `apply_2026.py` score computation, and overlay production were not modified. `score_changed_by_fse` and `pick_changed_by_fse` are always false. No FSE data changed e_ppg, e_games, e_points, DraftScore, Spec A, slot policy, overlay production, or pick.

## Channel and window

- channel_name: `Fantasy Stock Exchange`
- channel_handle: `@FantasyStockExchange`
- channel_id: `UCnW5EElk92fFI1htFAKKunQ`
- channel_url: `https://www.youtube.com/@FantasyStockExchange`
- as_of: `2026-08-28`
- lookback_days: `21`
- UTC window: `2026-08-07T00:00:00+00:00` through `2026-08-28T23:59:59.999999+00:00` inclusive
- discovery method: `injected`

## Discovery and transcripts

- videos in window: **37**
- transcript status counts: `{'retrieval_failed': 22, 'available': 14, 'disabled': 1}`
- quality tiers (usability, not truth): `{'no_transcript': 23, 'usable_auto_caption': 14}`
- retrieval limitations: `public captions only; cache-first; retry only retrieval_failed under daily cap; no login/cookies`
- errors: `none`

If discovery or retrieval failed, prior successful outputs were preserved. A failed fetch is not reported as “no claims.” Titles/descriptions are never used as transcript substitutes.

## Claims

- claim count: **133**
- by primary category: `{'retrospective': 57, 'injury': 28, 'rookie_profile': 12, 'depth_chart': 11, 'role_usage': 10, 'projection': 6, 'eligibility': 6, 'unstructured_opinion': 2, 'draft_strategy': 1}`
- player_resolution_status: `{'resolved': 132, 'ambiguous': 1}`
- verification_status: `{'not_verifiable_opinion': 66, 'no_official_source_found': 44, 'unverified': 22, 'partially_confirmed': 1}`
- unresolved high-priority factual claims: **35**
- independent-source count per duplicate group: always 1 (same channel is not consensus).

### High-priority player claims

| player | type | published_at_utc | t0–t1 | verification | treatment | required action | source |
|---|---|---|---|---|---|---|---|
| Josh Jacobs | eligibility | 2026-08-26T17:45:31+00:00 | 0:04–0:13 | no_official_source_found | official_verification_needed | official Tier 1 check | [SrlDS_kznYQ](https://www.youtube.com/shorts/SrlDS_kznYQ&t=4s) |
| MarShawn Lloyd | eligibility | 2026-08-25T21:30:18+00:00 | 0:57–1:06 | no_official_source_found | official_verification_needed | official Tier 1 check | [NtuFDW4bB_8](https://www.youtube.com/shorts/NtuFDW4bB_8&t=57s) |
| George Kittle | eligibility | 2026-08-24T17:15:29+00:00 | 1:49–1:58 | partially_confirmed | official_verification_needed | official Tier 1 check | [bg5tU0xZ6iM](https://www.youtube.com/shorts/bg5tU0xZ6iM&t=109s) |
| Tyler Warren | injury | 2026-08-28T16:00:37+00:00 | 7:22–7:31 | no_official_source_found | official_verification_needed | official Tier 1 check | [CcoMEgDUNlY](https://www.youtube.com/watch?v=CcoMEgDUNlY&t=442s) |
| higgins | injury | 2026-08-28T16:00:37+00:00 | 10:52–11:01 | no_official_source_found | rejected | human review | [CcoMEgDUNlY](https://www.youtube.com/watch?v=CcoMEgDUNlY&t=652s) |
| Mike Evans | injury | 2026-08-28T16:00:37+00:00 | 27:05–27:14 | no_official_source_found | official_verification_needed | official Tier 1 check | [CcoMEgDUNlY](https://www.youtube.com/watch?v=CcoMEgDUNlY&t=1625s) |
| Alec Pierce | injury | 2026-08-27T21:15:32+00:00 | 1:07–1:16 | no_official_source_found | official_verification_needed | official Tier 1 check | [foXJbuFvJOk](https://www.youtube.com/shorts/foXJbuFvJOk&t=67s) |
| Parker Washington | injury | 2026-08-27T16:00:30+00:00 | 21:59–22:09 | no_official_source_found | official_verification_needed | official Tier 1 check | [UEmcccYPLnE](https://www.youtube.com/watch?v=UEmcccYPLnE&t=1319s) |
| Breece Hall | injury | 2026-08-26T17:45:31+00:00 | 0:54–1:03 | no_official_source_found | official_verification_needed | official Tier 1 check | [SrlDS_kznYQ](https://www.youtube.com/shorts/SrlDS_kznYQ&t=54s) |
| Najee Harris | injury | 2026-08-26T17:45:31+00:00 | 0:59–1:08 | no_official_source_found | official_verification_needed | official Tier 1 check | [SrlDS_kznYQ](https://www.youtube.com/shorts/SrlDS_kznYQ&t=59s) |
| Kenneth Walker | injury | 2026-08-26T17:45:31+00:00 | 1:08–1:16 | no_official_source_found | official_verification_needed | official Tier 1 check | [SrlDS_kznYQ](https://www.youtube.com/shorts/SrlDS_kznYQ&t=68s) |
| Brian Thomas Jr. | injury | 2026-08-26T17:45:31+00:00 | 1:16–1:25 | no_official_source_found | official_verification_needed | official Tier 1 check | [SrlDS_kznYQ](https://www.youtube.com/shorts/SrlDS_kznYQ&t=76s) |
| Jacory Croskey-Merritt | injury | 2026-08-26T17:45:31+00:00 | 1:27–1:36 | no_official_source_found | official_verification_needed | official Tier 1 check | [SrlDS_kznYQ](https://www.youtube.com/shorts/SrlDS_kznYQ&t=87s) |
| Jayden Higgins | injury | 2026-08-24T19:00:32+00:00 | 4:03–4:13 | no_official_source_found | official_verification_needed | official Tier 1 check | [x9bXZeXNys0](https://www.youtube.com/watch?v=x9bXZeXNys0&t=243s) |
| Tank Dell | injury | 2026-08-24T19:00:32+00:00 | 5:22–5:32 | no_official_source_found | official_verification_needed | official Tier 1 check | [x9bXZeXNys0](https://www.youtube.com/watch?v=x9bXZeXNys0&t=322s) |
| Alvin Kamara | injury | 2026-08-24T19:00:32+00:00 | 7:02–7:10 | no_official_source_found | official_verification_needed | official Tier 1 check | [x9bXZeXNys0](https://www.youtube.com/watch?v=x9bXZeXNys0&t=422s) |
| Christian Watson | injury | 2026-08-24T19:00:32+00:00 | 27:24–27:32 | no_official_source_found | official_verification_needed | official Tier 1 check | [x9bXZeXNys0](https://www.youtube.com/watch?v=x9bXZeXNys0&t=1644s) |
| Tyler Allgeier | injury | 2026-08-24T19:00:32+00:00 | 33:36–33:47 | no_official_source_found | official_verification_needed | official Tier 1 check | [x9bXZeXNys0](https://www.youtube.com/watch?v=x9bXZeXNys0&t=2016s) |
| Ashton Jeanty | injury | 2026-08-24T17:15:29+00:00 | 0:05–0:15 | no_official_source_found | official_verification_needed | official Tier 1 check | [bg5tU0xZ6iM](https://www.youtube.com/shorts/bg5tU0xZ6iM&t=5s) |
| TreVeyon Henderson | depth_chart | 2026-08-28T16:00:37+00:00 | 27:27–27:35 | no_official_source_found | official_verification_needed | official Tier 1 check | [CcoMEgDUNlY](https://www.youtube.com/watch?v=CcoMEgDUNlY&t=1647s) |
| Travis Hunter | depth_chart | 2026-08-27T23:00:08+00:00 | 9:38–9:47 | no_official_source_found | official_verification_needed | official Tier 1 check | [O8izzHfIhJg](https://www.youtube.com/watch?v=O8izzHfIhJg&t=578s) |
| Tre Tucker | depth_chart | 2026-08-27T23:00:08+00:00 | 9:40–9:49 | no_official_source_found | official_verification_needed | official Tier 1 check | [O8izzHfIhJg](https://www.youtube.com/watch?v=O8izzHfIhJg&t=580s) |
| Jahmyr Gibbs | depth_chart | 2026-08-27T16:00:30+00:00 | 26:50–26:58 | no_official_source_found | official_verification_needed | official Tier 1 check | [UEmcccYPLnE](https://www.youtube.com/watch?v=UEmcccYPLnE&t=1610s) |
| Saquon Barkley | depth_chart | 2026-08-25T21:30:18+00:00 | 0:47–0:57 | no_official_source_found | official_verification_needed | official Tier 1 check | [NtuFDW4bB_8](https://www.youtube.com/shorts/NtuFDW4bB_8&t=47s) |
| Josh Jacobs | depth_chart | 2026-08-25T17:00:07+00:00 | 15:40–15:50 | no_official_source_found | official_verification_needed | official Tier 1 check | [ry5AjfHqwx0](https://www.youtube.com/watch?v=ry5AjfHqwx0&t=940s) |

Every row above is FSE analyst speech, not an official confirmation. `claim_time_valid=yes` means only that the claim was made at a known time.

## Diff vs prior run

`{'repeated_claim': 120, 'contradicted_claim': 13}`

## Expiry

Transaction and confirmed eligibility: expire only when superseded by a newer official record (not implemented as auto-score). Injury / practice / role / camp: expire as current alerts after 7 days unless refreshed or independently verified. Rankings/opinions: archived; they do not outlive the 21-day monitoring window as current alerts. Expired claims remain in the claims CSV with `expired=True` / `current_alert=False`.

## Verification hierarchy

Tier 1 NFL/team official → Tier 2 NFL-controlled primary reporting → Tier 3 independent reporting (context only) → Tier 4 FSE/analyst (never confirmation). `confirmed_tier_*` requires a logged source URL, tier, as-of time, and matched factual statement. FSE captions are never that confirmation. Auto-captions can misidentify names; the transcript is never the confirmation.

This run's official-source pass: `{'not_verifiable_opinion': 66, 'no_official_source_found': 44, 'unverified': 22, 'partially_confirmed': 1}`. Label-only annotations: `1`. Retrospective claims are indexed but `current_alert=False` and are not player-state evidence.

## Caption retrieval vs no-claims

`retrieval_failed` means content was not available for review yet (rate-limit/backoff). `no claims found` means a captioned video was examined and nothing extractable was found. Cached successes are reused; only failed IDs are retried, under a daily cap. Retry this run: attempted `0`, skipped `23`, cached `14`.

## Tests

202 passed, 144 warnings in 45.42s (full suite after verification/retry implementation).

## Operational guide

Daily:

```bash
uv run ppr-engine fse-monitor --as-of YYYY-MM-DD --lookback-days 21
```

Review `output/fse_recent_claim_review.md` from the top (eligibility → transactions → injury → depth chart → role → rookies → opinions). For factual claims, look up a Tier 1 official source before changing any human-facing label. Distinguish **officially verified transaction/eligibility** (Tier 1 URL logged) from **FSE analyst thinks the role will change** (opinion / manual_review). Do not treat a repeated FSE video as a second source.

Join artifact `output/draft_prep_fse_context.csv` is an appended evidence layer. ADP order and the DraftScore queue remain the primary navigational views. `score_changed_by_fse` and `pick_changed_by_fse` are always false.

