"""Fail-closed research loop: incumbent, isolation, no eligible-by-default."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from ppr_engine.paths import CONFIG_DIR
from ppr_engine.scoring_spec import LOCKED_HASH, scoring_hash
from ppr_engine.season_ppr_card import INCUMBENT_ARM, PRODUCTION_ARM
from ppr_engine.season_ppr_research_loop import (
    INTERVAL_STATUS_DEFAULT,
    REGISTRY_PATH,
    eligible_candidates,
    load_registry,
)
from ppr_engine.rookie_features import REQUIRED_HASH as ROOKIE_HASH
from ppr_engine.rookie_features import round_bucket


def test_scoring_and_incumbent():
    assert scoring_hash() == LOCKED_HASH
    assert INCUMBENT_ARM == "prior_ppg_x_bins"
    assert PRODUCTION_ARM == "ridge_x_bins"
    assert INTERVAL_STATUS_DEFAULT == "uncalibrated"


def test_registry_has_no_eligible_and_blocks_rejected_families():
    assert REGISTRY_PATH == CONFIG_DIR / "season_ppr_candidate_registry.json"
    reg = load_registry()
    assert eligible_candidates(reg) == []
    statuses = {c["candidate_id"]: c["status"] for c in reg["candidates"]}
    assert statuses["REJ-volume-on-prior-ppg"] == "rejected"
    assert statuses["REJ-v4-v6a-x-bins"] == "rejected"
    assert statuses["REJ-trees-on-frozen-matrix"] == "rejected"
    assert statuses["REJ-raw-xfp"] == "rejected"
    assert statuses["REJ-generic-oc-flags"] == "rejected"
    assert statuses["REJ-vacated-volume-shrink"] == "rejected"
    assert statuses["REJ-hazard-as-fifth-arm"] == "rejected"
    assert statuses["BLK-charted-routes-replace-snap-proxy"] == "blocked"
    assert statuses["BLK-college-rookie-production"] == "blocked"
    assert statuses["opportunity_share_v1"] in {"blocked", "proposed"}
    assert statuses["opportunity_share_v1"] != "eligible"
    assert "eligible" not in set(statuses.values())


def test_charted_routes_must_replace_not_stack():
    reg = json.loads(REGISTRY_PATH.read_text())
    c = next(x for x in reg["candidates"] if x["candidate_id"] == "BLK-charted-routes-replace-snap-proxy")
    assert "REPLACE" in c["feature_or_data_definition"]
    assert "prior_ppg" in c["base_model_and_incumbent"]


def test_round_bucket():
    assert round_bucket(1) == "r1"
    assert round_bucket(2.0) == "r2"
    assert round_bucket(7) == "r4plus_or_udfa"
    assert round_bucket(None) == "udfa_or_unknown"


def test_rookie_hash_locked():
    assert ROOKIE_HASH == LOCKED_HASH


def test_modules_do_not_import_pick_dispatch():
    root = Path(__file__).resolve().parents[1] / "src" / "ppr_engine"
    for name in ("season_ppr_research_loop.py", "rookie_features.py"):
        tree = ast.parse((root / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module != "ppr_engine.pick_dispatch"
                assert not (node.module == "ppr_engine" and any(a.name == "pick_dispatch" for a in node.names))
            if isinstance(node, ast.Import):
                assert all("pick_dispatch" not in a.name for a in node.names)
