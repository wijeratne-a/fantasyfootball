"""AST isolation: foundations must not import frozen production writers."""

from __future__ import annotations

import ast
from pathlib import Path

from ppr_engine.foundations._paths import FORBIDDEN_IMPORT_MODULES, FORBIDDEN_IMPORT_SUBSTRINGS


def _package_dir() -> Path:
    return Path(__file__).resolve().parent


def iter_foundation_py() -> list[Path]:
    root = _package_dir()
    return sorted(p for p in root.rglob("*.py") if p.is_file())


def import_hits(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    hits: list[str] = []
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names = [mod] + [f"{mod}.{a.name}" for a in node.names]
            if mod in {"ppr_engine", "."} and any(a.name in FORBIDDEN_IMPORT_SUBSTRINGS for a in node.names):
                hits.append(f"{mod}.{[a.name for a in node.names]}")
        for name in names:
            if name in FORBIDDEN_IMPORT_MODULES:
                hits.append(name)
            for frag in FORBIDDEN_IMPORT_SUBSTRINGS:
                if frag in name.split("."):
                    hits.append(name)
    return sorted(set(hits))


def isolation_report() -> dict[str, list[str]]:
    offenders: dict[str, list[str]] = {}
    for path in iter_foundation_py():
        if path.name in {"isolation.py"}:
            # This file names the forbidden modules as strings, not imports.
            continue
        hits = import_hits(path)
        # isolation.py and _paths mention names as data; import_hits only sees Import nodes.
        if hits:
            offenders[path.name] = hits
    return offenders
