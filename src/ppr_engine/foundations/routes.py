"""Route-usage adapter. Does not fabricate routes from snaps or targets.

nflverse participation is on-field for dropbacks, not charted routes.
FTN charting in cache has no route-type column. Blocked without a PIT-valid source.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from ppr_engine.foundations._paths import CACHE_DIR
from ppr_engine.foundations.provenance import envelope, sha256_frame


class RouteUsageAdapter(Protocol):
    def assess(self) -> dict[str, Any]: ...
    def load_player_week(self) -> pd.DataFrame: ...


BLOCK_REASON = "no_pit_valid_charted_route_source"


def assess_route_sources(cache_dir: Path | None = None) -> dict[str, Any]:
    cache = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    tables = {}
    for name, note in (
        (
            "ftn_charting",
            "play-level catchable/contested/screen flags; no per-player route type or routes-run",
        ),
        (
            "participation_dropbacks",
            "on-field for dropbacks (pbp_participation_on_field), not charted routes",
        ),
        (
            "ngs",
            "NGS receiving tracking (separation/cushion); not routes-run",
        ),
        (
            "snap_counts",
            "offense snaps; MUST NOT be relabeled as routes",
        ),
        (
            "player_weeks",
            "targets; MUST NOT be used as a route substitute",
        ),
    ):
        p = cache / f"{name}.parquet"
        status = "source_missing"
        cols: list[str] = []
        rows = 0
        route_cols: list[str] = []
        if p.exists():
            df = pd.read_parquet(p)
            if df.empty or df.shape == (0, 0):
                status = "fetched_empty"
            else:
                status = "present"
                rows = len(df)
                cols = list(df.columns)
                route_cols = [c for c in cols if "route" in c.lower()]
        tables[name] = {
            "status": status,
            "rows": rows,
            "route_named_columns": route_cols,
            "note": note,
        }
    has_charted_routes = any(tables[n]["route_named_columns"] for n in ("ftn_charting", "ngs"))
    return {
        "research_only": True,
        "production_consumers": [],
        "tables": tables,
        "charted_route_source_present": has_charted_routes,
        "blocked": not has_charted_routes,
        "block_reason": BLOCK_REASON if not has_charted_routes else "",
        "do_not_fabricate_from": ["snap_counts.offense_snaps", "player_weeks.targets"],
    }


def refuse_fabricated_routes(snaps: pd.Series | None = None, targets: pd.Series | None = None) -> pd.DataFrame:
    """Explicitly refuse snap/target relabeling as routes."""
    raise PermissionError(
        "charted routes must not be fabricated from snaps or targets; "
        f"blocked ({BLOCK_REASON})"
    )


class BlockedRouteAdapter:
    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
        self.assessment = assess_route_sources(self.cache_dir)

    def assess(self) -> dict[str, Any]:
        return self.assessment

    def load_player_week(self) -> pd.DataFrame:
        if self.assessment.get("blocked"):
            return pd.DataFrame(
                columns=[
                    "player_id",
                    "season",
                    "week",
                    "routes_run",
                    "route_participation",
                    "missingness_reason",
                ]
            )
        raise RuntimeError("unblocked adapter is not implemented without a PIT source")


def build_route_adapter(cache_dir: Path | None = None) -> dict[str, Any]:
    adapter = BlockedRouteAdapter(cache_dir)
    empty = adapter.load_player_week()
    empty["missingness_reason"] = BLOCK_REASON
    man = envelope(
        "route_usage_adapter",
        sha256=sha256_frame(empty),
        pit_status="blocked_no_lawful_source",
        row_count=0,
        extra={
            "block_reason": BLOCK_REASON,
            "assessment": adapter.assessment,
        },
    )
    return {"adapter": adapter, "player_week": empty, "manifest": man, "assessment": adapter.assessment}
