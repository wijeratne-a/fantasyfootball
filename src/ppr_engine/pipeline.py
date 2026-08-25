"""End-to-end orchestration."""

from __future__ import annotations

from ppr_engine.analysis import run_analysis
from ppr_engine.apply_2026 import apply_2026
from ppr_engine.backtest import run_backtest
from ppr_engine.championship_audit import run_championship_audit
from ppr_engine.draft_backtest import run_draft_backtest
from ppr_engine.features import build_feature_matrix
from ppr_engine.ingest import run_ingest
from ppr_engine.reports import write_reports


def run_all(refresh: bool = False) -> None:
    print("== ingest ==")
    counts = run_ingest(refresh=refresh)
    print(counts)
    print("== features ==")
    matrix = build_feature_matrix()
    print(f"feature matrix {len(matrix):,} rows")
    print("== analyze ==")
    analysis = run_analysis(matrix)
    print("== backtest ==")
    run_backtest(matrix)
    print("== draft-backtest ==")
    run_draft_backtest(matrix)
    print("== championship audit ==")
    run_championship_audit(matrix)
    print("== apply 2026 ==")
    board = apply_2026(analysis)
    print("== reports + audit ==")
    write_reports(analysis, board)
    print("done.")
