# External projection archive validation

**Date:** 2026-08-28  
**Code:** `src/ppr_engine/foundations/external_projections.py`  
**Tests:** `tests/foundations/test_external_projections.py`

| Case | Result |
|---|---|
| empty raw dir → blocked_no_lawful_source | pass |
| provider scraped_site rejected | pass |
| fixture harness |abs_err| vs prior_ppg_x_bins | pass |

Cache/build assessment: `blocked=true`, `do_not_scrape=true`, `snapshot_files=[]`.

No provider HTML was fetched.
