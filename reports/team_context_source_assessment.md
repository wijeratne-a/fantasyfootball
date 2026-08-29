# Team context source assessment

**Date:** 2026-08-28

## Verdict

PBP team environment can be built from local `pbp_slim`. Coaching is season-grain with timestamps when `fetched_at` exists. In-season hire dates are often missing → null, not a generic OC bump.

| Table | Status | Rows | Notes |
|---|---|---|---|
| pbp_slim | present | 737,117 | pass/rush/sack/hit, 2010–2025 |
| coaches | present | 544 | HC by season/team; some 2026 rows |
| coordinators | present | 470 | OC/DC; many OC null historically |
| schedules | present | 4,635 | unused in v1 besides assessment |

## Explicit non-goals

- No generic new-OC numeric adjustment (prior `REJ-generic-oc-flags` already lost).
- OL: sack_rate / hit_rate are **assessment proxies only**, not player-level `ol_upgrade` writes into EP_FEATURES.
