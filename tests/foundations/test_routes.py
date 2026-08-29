"""Route adapter: blocked, no fabrication from snaps/targets."""

from __future__ import annotations

import pandas as pd
import pytest

from ppr_engine.foundations.routes import BLOCK_REASON, build_route_adapter, refuse_fabricated_routes


def test_refuses_snap_or_target_fabrication():
    with pytest.raises(PermissionError, match="fabricated"):
        refuse_fabricated_routes(snaps=pd.Series([10.0]), targets=pd.Series([8.0]))


def test_adapter_blocked_without_route_source(tmp_path):
    out = build_route_adapter(tmp_path)
    assert out["assessment"]["blocked"] is True
    assert out["assessment"]["block_reason"] == BLOCK_REASON
    assert out["manifest"]["pit_status"] == "blocked_no_lawful_source"
    assert out["player_week"].empty or out["player_week"]["missingness_reason"].eq(BLOCK_REASON).all()
