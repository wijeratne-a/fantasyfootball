"""Explainability: authorized drivers only; registry counts from JSON; data-health flags."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ppr_engine.foundations.explainability import data_health_dashboard, player_lineage_card
from ppr_engine.foundations.feature_catalog import AUTHORIZED_IDENTITY, catalog


def test_lineage_only_authorized_drivers():
    card = player_lineage_card(
        {
            "player_id": "00-x",
            "name": "Example",
            "prev_ppg": 18.2,
            "e_games_bins": 14.0,
            "prev_target_share": 0.28,
            "fse_label": "noise",
            "p10": 8.0,
        }
    )
    assert card["identity"] == AUTHORIZED_IDENTITY
    assert set(card["driver_names"]) == {"prev_ppg", "e_games_bins"}
    assert "prev_target_share" not in card["driver_names"]
    ridge = player_lineage_card({"player_id": "00-x", "prev_ppg": 18.2}, identity="ridge_x_bins")
    assert ridge["drivers"] == []


def test_registry_dashboard_not_hardcoded(tmp_path):
    payload = {
        "registry_version": "test",
        "incumbent": "prior_ppg_x_bins",
        "candidates": [
            {"candidate_id": "a", "status": "rejected"},
            {"candidate_id": "b", "status": "blocked"},
            {"candidate_id": "c", "status": "blocked"},
        ],
    }
    path = tmp_path / "reg.json"
    path.write_text(json.dumps(payload))
    cache = tmp_path / "cache"
    cache.mkdir()
    pd.DataFrame().to_parquet(cache / "injuries_2026.parquet")
    health = data_health_dashboard(
        cache_dir=cache,
        registry_path=path,
        as_of=datetime(2026, 8, 28, tzinfo=timezone.utc),
    )
    assert health["registry"]["hardcoded"] is False
    assert health["registry"]["by_status"] == {"rejected": 1, "blocked": 2}
    assert health["registry"]["n_eligible"] == 0
    assert health["injuries_2026"]["status"] == "fetched_empty"
    assert health["injuries_2026"]["healthy_inferred"] is False
    assert health["injury_empty_neq_healthy"] is True
    assert health["intervals_uncalibrated"] is True
    assert health["fse_label_only"] is True
    assert health["adp_72h"]["status"] == "missing"


def test_catalog_authorized_identity():
    c = catalog()
    assert c["authorized_identity"] == "prior_ppg_x_bins"
    assert c["production_consumers"] == []
