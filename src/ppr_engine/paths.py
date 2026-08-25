"""Project directories.

Resolve the repo root from the working directory (or by walking toward a
pyproject.toml named ppr-fantasy-engine). Do not use ``__file__`` — when the
package is installed editable-or-not under ``.venv``, that path is not the
project.
"""

from __future__ import annotations

from pathlib import Path


def find_root() -> Path:
    start = Path.cwd().resolve()
    candidates = [start, *start.parents]
    here = Path(__file__).resolve()
    candidates.extend(here.parents)
    seen: set[Path] = set()
    for p in candidates:
        if p in seen:
            continue
        seen.add(p)
        py = p / "pyproject.toml"
        if not py.exists():
            continue
        text = py.read_text(errors="ignore")
        if "ppr-fantasy-engine" in text or "ppr_engine" in text:
            return p
    return start


ROOT = find_root()
PACKAGE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
HTTP_CACHE_DIR = CACHE_DIR / "http"
OUTPUT_DIR = ROOT / "output"
REPORTS_DIR = ROOT / "reports"
SOURCES_PATH = DATA_DIR / "sources.json"


def ensure_dirs() -> None:
    for d in (CACHE_DIR, HTTP_CACHE_DIR, OUTPUT_DIR, REPORTS_DIR, DATA_DIR, CONFIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
