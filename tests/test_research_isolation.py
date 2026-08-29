"""Static check: research/reconciliation modules must never import pick_dispatch."""

from __future__ import annotations

import ast
import sys

from ppr_engine.paths import PACKAGE_DIR
from ppr_engine.promotion import evaluate
from ppr_engine.scoring_spec import scoring_hash

# Live dispatcher and the few modules that must call it. Everything else under
# src/ppr_engine/ is research/reconciliation and fails CI if it imports pick_dispatch.
_PICK_DISPATCH_ALLOWLIST = {
    "pick_dispatch.py",
    "cli.py",
    "apply_2026.py",
    "draft_readiness.py",
}


def _imports_pick_dispatch(path) -> list[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "ppr_engine.pick_dispatch" or alias.name.endswith(".pick_dispatch"):
                    hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "ppr_engine.pick_dispatch" or mod.endswith(".pick_dispatch"):
                hits.append(mod)
            if mod in {"ppr_engine", "."} and any(a.name == "pick_dispatch" for a in node.names):
                hits.append(f"{mod}.pick_dispatch")
    return hits


def test_research_modules_do_not_import_pick_dispatch():
    offenders = []
    for path in sorted(PACKAGE_DIR.glob("*.py")):
        if path.name in _PICK_DISPATCH_ALLOWLIST:
            continue
        hits = _imports_pick_dispatch(path)
        if hits:
            offenders.append(f"{path.name}: {hits}")
    assert not offenders, "research modules must not import pick_dispatch:\n" + "\n".join(
        offenders
    )


def test_promotion_module_does_not_import_pick_dispatch():
    path = PACKAGE_DIR / "promotion.py"
    assert path.exists()
    assert _imports_pick_dispatch(path) == []


def test_evaluate_does_not_load_pick_dispatch():
    sys.modules.pop("ppr_engine.pick_dispatch", None)
    d = evaluate(
        {
            "name": "isolation",
            "scoring_hash": scoring_hash(),
            "mae": 2.70,
            "mae_incumbent": 2.85,
            "mae_delta_ci_hi": -0.04,
            "year_block_ci_lo": -0.10,
            "year_block_ci_hi": -0.04,
            "championship_delta_lo": 0.01,
            "championship_delta_hi": 0.05,
            "disruption_pct": 0.20,
            "cohorts": {"veteran_all": True},
            "production_live": False,
        }
    )
    assert d.promotable is True
    assert "ppr_engine.pick_dispatch" not in sys.modules
