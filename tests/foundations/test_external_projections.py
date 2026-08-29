"""External projection archive: blocked without lawful snapshots; no scrape."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from ppr_engine.foundations.external_projections import (
    build_external_archive,
    harness_vs_incumbent,
    ingest_snapshot_row,
)
from ppr_engine.foundations.pit import PitRejected


def test_blocked_when_no_snapshots(tmp_path):
    out = build_external_archive(raw_dir=tmp_path / "empty")
    assert out["assessment"]["blocked"] is True
    assert out["assessment"]["do_not_scrape"] is True
    assert out["manifest"]["pit_status"] == "blocked_no_lawful_source"


def test_rejects_unlawful_provider():
    with pytest.raises(PitRejected, match="lawful"):
        ingest_snapshot_row(
            {
                "provider": "scraped_site",
                "snapshot_published_at": "2024-08-01T00:00:00Z",
                "player_id": "p",
                "season": 2024,
                "metric": "season_ppr",
                "value": 200,
            },
            as_of=datetime(2024, 9, 1, tzinfo=timezone.utc),
        )


def test_harness_vs_incumbent_fixture():
    snaps = pd.DataFrame(
        [{"player_id": "p", "season": 2024, "provider": "fixture", "metric": "season_ppr", "value": 210}]
    )
    inc = pd.DataFrame([{"player_id": "p", "season": 2024, "pred_prior_ppg_x_bins": 200}])
    h = harness_vs_incumbent(snaps, inc)
    assert abs(float(h.iloc[0]["abs_err"]) - 10) < 1e-9
    assert h.iloc[0]["incumbent_identity"] == "prior_ppg_x_bins"
