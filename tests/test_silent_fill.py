"""CI: missing-after-left-join must not silently become 0 or an informative bin.

Same bug shape twice: RB touch-share zero-fill, then injury listing NaN→unk.
This check is infrastructure, not a model. It does not change DraftScore.
"""

from __future__ import annotations

import ast
import re

import pandas as pd

from ppr_engine.paths import PACKAGE_DIR
from ppr_engine.pbp_features import attach_rb_volume_shares

# Surfaces that feed e_games bins, e_ppg, or the 2026 board.
_PRODUCTION = frozenset(
    {
        "features.py",
        "availability.py",
        "pbp_features.py",
        "draft_score.py",
        "points.py",
        "apply_2026.py",
    }
)
_SENSITIVE_COL = re.compile(
    r"(share|injury_out_weeks|injury_any_weeks|wr_with_15pct)$",
    re.I,
)
_MARKER = "silent-fill-ok"
_ZERO = {0, 0.0}


def _is_fillna_zero(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if not (isinstance(func, ast.Attribute) and func.attr == "fillna"):
        return False
    if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value in _ZERO:
        return True
    for kw in node.keywords:
        if kw.arg in (None, "value") and isinstance(kw.value, ast.Constant) and kw.value.value in _ZERO:
            return True
    return False


def _quoted_names(text: str) -> list[str]:
    return re.findall(r"""['"]([A-Za-z_][A-Za-z0-9_]*)['"]""", text)


def _sensitive_fillna_hits(path) -> list[str]:
    src = path.read_text()
    tree = ast.parse(src, filename=str(path))
    lines = src.splitlines()
    hits = []
    for node in ast.walk(tree):
        if not _is_fillna_zero(node):
            continue
        snippet = ast.unparse(node)
        cols = [c for c in _quoted_names(snippet) if _SENSITIVE_COL.search(c)]
        if not cols:
            continue
        lineno = int(getattr(node, "lineno", 0) or 0)
        # Marker on the fill, up to 4 lines above (one comment for a fill cluster),
        # or the next line (trailing comment after a wrapped assignment).
        start = max(0, lineno - 5)
        end = min(len(lines), lineno + 1)
        window = " ".join(lines[start:end])
        if _MARKER in window:
            continue
        hits.append(f"{path.name}:{lineno} fillna(0) on {cols} without `{_MARKER}`")
    return hits


def test_join_injuries_uses_covered_season_fillna():
    """Regression: left-join of sparse injury agg must not return raw NaNs into _bin_injury."""
    path = PACKAGE_DIR / "features.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_join_injuries")
    called = [
        n.func.id
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    ]
    assert "_fillna_injury_weeks_covered_seasons" in called, (
        "_join_injuries must fill covered-season listing gaps before availability bins; "
        "NaN is unk (haircut), explicit 0 is the healthy bin"
    )


def test_rb_volume_shares_leave_non_rbs_nan():
    """Regression: missing RB share must not look like a measured 0."""
    df = pd.DataFrame(
        {
            "season": [2025, 2025],
            "team": ["MIN", "MIN"],
            "pos": ["RB", "WR"],
            "sum_carries": [200.0, 2.0],
            "sum_targets": [40.0, 100.0],
        }
    )
    out = attach_rb_volume_shares(df)
    assert out.loc[out.pos.eq("RB"), "rb_carry_share"].notna().all()
    assert out.loc[out.pos.eq("WR"), "rb_carry_share"].isna().all()
    assert out.loc[out.pos.eq("WR"), "rb_target_share"].isna().all()
    src = (PACKAGE_DIR / "pbp_features.py").read_text()
    tree = ast.parse(src, filename="pbp_features.py")
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "attach_rb_volume_shares")
    for node in ast.walk(fn):
        if _is_fillna_zero(node):
            snippet = ast.unparse(node)
            assert "rb_carry_share" not in snippet and "rb_target_share" not in snippet


def test_unguarded_share_or_injury_week_zero_fill_is_marked():
    """fillna(0) on share / injury-week columns in production files needs an explicit marker."""
    offenders = []
    for path in sorted(PACKAGE_DIR.glob("*.py")):
        if path.name not in _PRODUCTION:
            continue
        offenders.extend(_sensitive_fillna_hits(path))
    assert not offenders, (
        "unguarded fillna(0) after a missing join looks like a measured 0 or feeds a bin "
        "multiplier. Add `# silent-fill-ok: <why missing means zero>` on the line, up to "
        "four lines above, or the next line — or keep NaN until a coverage mask.\n"
        + "\n".join(offenders)
    )


def test_checker_would_catch_unmarked_injury_fillna():
    """Sanity: the scanner flags the pre-fix pattern, not every fillna in the repo."""
    tree = ast.parse(
        "merged['injury_out_weeks'] = merged['injury_out_weeks'].fillna(0)\n"
    )
    path_hits = []
    src_lines = ["merged['injury_out_weeks'] = merged['injury_out_weeks'].fillna(0)"]
    for node in ast.walk(tree):
        if not _is_fillna_zero(node):
            continue
        snippet = ast.unparse(node)
        cols = [c for c in _quoted_names(snippet) if _SENSITIVE_COL.search(c)]
        if cols and _MARKER not in src_lines[0]:
            path_hits.append(cols)
    assert path_hits == [["injury_out_weeks"]]
