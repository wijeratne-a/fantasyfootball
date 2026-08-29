"""Minimal YAML subset loader so foundations do not add a PyYAML dependency."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _parse_scalar(raw: str) -> Any:
    s = raw.strip()
    if s.startswith('"') and s.endswith('"'):
        return s[1:-1]
    if s.startswith("'") and s.endswith("'"):
        return s[1:-1]
    if s.lower() in {"true", "yes"}:
        return True
    if s.lower() in {"false", "no"}:
        return False
    if s.lower() in {"null", "none", "~"}:
        return None
    try:
        if "." in s:
            return float(s)
        return int(s)
    except ValueError:
        return s


def load_simple_yaml(path: Path | str) -> dict[str, Any]:
    """Load a small indentation-based YAML mapping (maps, lists, scalars)."""
    lines = Path(path).read_text().splitlines()
    # Strip comments and blanks
    cleaned: list[tuple[int, str]] = []
    for line in lines:
        if "#" in line:
            in_str = False
            out = []
            for ch in line:
                if ch in {'"', "'"}:
                    in_str = not in_str
                if ch == "#" and not in_str:
                    break
                out.append(ch)
            line = "".join(out)
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        cleaned.append((indent, line.strip()))

    def parse_block(idx: int, indent: int) -> tuple[Any, int]:
        mapping: dict[str, Any] = {}
        sequence: list[Any] | None = None
        while idx < len(cleaned):
            ind, text = cleaned[idx]
            if ind < indent:
                break
            if ind > indent:
                raise ValueError(f"unexpected indent at {text!r}")
            if text.startswith("- "):
                if mapping:
                    raise ValueError("mixed map/list")
                if sequence is None:
                    sequence = []
                item = text[2:].strip()
                if idx + 1 < len(cleaned) and cleaned[idx + 1][0] > indent:
                    # nested after `- key:` form not used; treat as scalar or key: value
                    pass
                if ":" in item and not item.startswith("{"):
                    k, _, v = item.partition(":")
                    if v.strip() == "" and idx + 1 < len(cleaned) and cleaned[idx + 1][0] > indent:
                        child, idx = parse_block(idx + 1, cleaned[idx + 1][0])
                        sequence.append({k.strip(): child})
                        continue
                    sequence.append({k.strip(): _parse_scalar(v)})
                    idx += 1
                    continue
                sequence.append(_parse_scalar(item))
                idx += 1
                continue
            key, _, rest = text.partition(":")
            key = key.strip()
            rest = rest.strip()
            if rest == "" and idx + 1 < len(cleaned) and cleaned[idx + 1][0] > indent:
                child, idx = parse_block(idx + 1, cleaned[idx + 1][0])
                mapping[key] = child
                continue
            if rest == "":
                mapping[key] = None
                idx += 1
                continue
            if rest.startswith("[") and rest.endswith("]"):
                inner = rest[1:-1].strip()
                mapping[key] = [_parse_scalar(x.strip()) for x in inner.split(",") if x.strip()]
                idx += 1
                continue
            mapping[key] = _parse_scalar(rest)
            idx += 1
        if sequence is not None:
            return sequence, idx
        return mapping, idx

    body, _ = parse_block(0, cleaned[0][0] if cleaned else 0)
    if not isinstance(body, dict):
        raise ValueError("league config root must be a mapping")
    return body
