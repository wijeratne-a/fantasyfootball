"""Research-foundation directories. Does not mutate production path constants."""

from __future__ import annotations

from pathlib import Path

from ppr_engine.paths import CACHE_DIR, CONFIG_DIR, DATA_DIR, OUTPUT_DIR, REPORTS_DIR, ROOT

FOUNDATIONS_OUTPUT = OUTPUT_DIR / "foundations"
FOUNDATIONS_REPORTS = REPORTS_DIR / "foundations"
DATA_RAW = DATA_DIR / "raw"
DATA_NORMALIZED = DATA_DIR / "normalized"
DATA_MANIFESTS = DATA_DIR / "manifests"
DATA_CROSSWALKS = DATA_DIR / "crosswalks"
DATA_DERIVED = DATA_DIR / "derived_research_only"

IDENTITY_OVERRIDES_PATH = DATA_CROSSWALKS / "identity_overrides.csv"
LEAGUE_6_26_YAML = CONFIG_DIR / "league_6team_26round_2qb.yaml"
REGISTRY_PATH = CONFIG_DIR / "season_ppr_candidate_registry.json"

FORBIDDEN_WRITE_NAMES = frozenset(
    {
        "board_2026.csv",
        "board_2026_8.csv",
        "board_2026.parquet",
        "pick_card.json",
        "pick_queue.csv",
        "authorized_board_manifest.json",
        "fse_verification.json",
        "fse_label_only_annotations.csv",
    }
)

FORBIDDEN_IMPORT_MODULES = frozenset(
    {
        "ppr_engine.pick_dispatch",
        "ppr_engine.apply_2026",
        "ppr_engine.draft_score",
        "ppr_engine.promotion",
        "ppr_engine.model",
        "ppr_engine.six_team_draft",
        "ppr_engine.opportunity_share_v1",
        "ppr_engine.fse_transcript_monitor",
        "ppr_engine.fse_verification",
        "ppr_engine.live_refresh_report",
        "ppr_engine.definitive_board",
        "ppr_engine.points",
    }
)

FORBIDDEN_IMPORT_SUBSTRINGS = (
    "pick_dispatch",
    "apply_2026",
    "draft_score",
    "six_team_draft",
    "opportunity_share_v1",
    "fse_transcript_monitor",
    "fse_verification",
    "live_refresh_report",
)


def ensure_foundation_dirs() -> None:
    for d in (
        FOUNDATIONS_OUTPUT,
        FOUNDATIONS_REPORTS,
        DATA_RAW,
        DATA_NORMALIZED,
        DATA_MANIFESTS,
        DATA_CROSSWALKS,
        DATA_DERIVED,
    ):
        d.mkdir(parents=True, exist_ok=True)


def assert_not_production_write(path: Path) -> None:
    name = path.name
    if name in FORBIDDEN_WRITE_NAMES:
        raise PermissionError(f"foundations must not write production artifact {name}")
    # Never write into the live board/pick filenames even under another directory.
    if name.startswith("board_2026") or name.startswith("pick_"):
        raise PermissionError(f"foundations must not write pick/board surface {name}")
