import json

from ppr_engine.promotion import REQUIRED_HASH, evaluate, evaluate_path
from ppr_engine.scoring_spec import scoring_hash


def _pass_artifact(**over):
    art = {
        "name": "toy_pass",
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
        "required_cohorts": ["veteran_all"],
        "production_live": False,
    }
    art.update(over)
    return art


def test_evaluate_empty_is_deny():
    d = evaluate({})
    assert d.promotable is False
    assert d.default == "deny"
    assert d.writes_pick_dispatch is False
    assert "oos_mae" in {b.name for b in d.bars if not b.passed}


def test_evaluate_missing_bar_fails_closed():
    art = _pass_artifact()
    del art["championship_delta_lo"]
    d = evaluate(art)
    assert d.promotable is False
    failed = {b.name: b.reason for b in d.bars if not b.passed}
    assert "championship_title_ci" in failed


def test_evaluate_title_ci_includes_zero_denied():
    d = evaluate(_pass_artifact(championship_delta_lo=-0.029))
    assert d.promotable is False
    title = [b for b in d.bars if b.name == "championship_title_ci"][0]
    assert title.passed is False


def test_evaluate_complete_pass():
    d = evaluate(_pass_artifact())
    assert d.scoring_hash_ok is True
    assert d.scoring_hash_ok and scoring_hash() == REQUIRED_HASH
    assert d.promotable is True
    assert d.writes_pick_dispatch is False


def test_evaluate_refuses_live_write_even_when_bars_pass():
    d = evaluate(_pass_artifact(production_live=True))
    assert d.promotable is False
    assert d.writes_pick_dispatch is False


def test_evaluate_path_missing_file_denies(tmp_path):
    d = evaluate_path(tmp_path / "nope.json")
    assert d.promotable is False


def test_evaluate_path_reads_json(tmp_path):
    p = tmp_path / "art.json"
    p.write_text(json.dumps(_pass_artifact()))
    d = evaluate_path(p)
    assert d.promotable is True


def test_evaluate_never_imports_pick_dispatch():
    import ast
    from pathlib import Path

    from ppr_engine.paths import PACKAGE_DIR

    src = (PACKAGE_DIR / "promotion.py").read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "ppr_engine.pick_dispatch"
            assert not (node.module == "ppr_engine" and any(a.name == "pick_dispatch" for a in node.names))
        if isinstance(node, ast.Import):
            assert all("pick_dispatch" not in a.name for a in node.names)

