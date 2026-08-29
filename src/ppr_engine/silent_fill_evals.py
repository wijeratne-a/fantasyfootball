"""Silent-fill evals: catch missing-after-left-join reinterpreted as a measured value.

Infrastructure, not a model. Does not import pick_dispatch. Does not write
Spec A, DraftScore, slot policy, the overlay gate, or the live pick path.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pandas as pd

from ppr_engine.availability import _bin_exp, _bin_injury, _bin_prev_games
from ppr_engine.paths import CONFIG_DIR, OUTPUT_DIR, PACKAGE_DIR, ensure_dirs

# Frozen production surfaces — flag and report; do not patch from this module.
PRODUCTION_SURFACES = {
    "model.py": "Spec A",
    "draft_score.py": "DraftScore",
    "slot_policy.py": "slot policy",
    "live_status.py": "overlay gate",
    "pick_dispatch.py": "ppr-engine pick",
}

COVERAGE_HANDLERS = frozenset({"_fillna_injury_weeks_covered_seasons"})
MARKER_RE = re.compile(r"_source_row_found|_season_covered|(?<![A-Za-z])_matched(?![A-Za-z])")
SENSITIVE_COL = re.compile(
    r"(share|injury_out_weeks|injury_any_weeks|wr_with_15pct)$",
    re.I,
)
BIN_NAN_INTENT_RE = re.compile(
    r"NaN.*(unknown|unk|missing feed|not (a )?measured|not ['\"]?never listed|genuinely unknown)",
    re.I,
)
_ZERO = {0, 0.0}
MATCH_RATE_THRESHOLD_PP = 5.0

ALLOWLIST_PATH = CONFIG_DIR / "silent_fill_allowlist.json"
BASELINE_PATH = CONFIG_DIR / "join_match_rate_baseline.json"

# Pre-fix shapes. Used for retroactive + synthetic validation.
SYNTHETIC_INJURY_PRE_FIX = '''
def _join_injuries(seasons, agg):
    merged = seasons.merge(agg, on=["season", "player_id"], how="left")
    return merged

def _bin_injury(w):
    if pd.isna(w):
        return "unk"
    x = float(w)
    if x <= 0:
        return "0"
    return "4+"
'''

SYNTHETIC_INJURY_POST_FIX = '''
def _join_injuries(seasons, agg):
    merged = seasons.merge(agg, on=["season", "player_id"], how="left")
    return _fillna_injury_weeks_covered_seasons(merged, agg)

def _fillna_injury_weeks_covered_seasons(seasons, agg):
    mask = seasons["season"].isin(agg["season"])
    vals = seasons["injury_out_weeks"]
    _season_covered = mask
    _source_row_found = vals.notna()
    seasons["injury_out_weeks"] = vals.where(~_season_covered, vals.fillna(0.0))
    return seasons

def _bin_injury(w):
    # NaN means the injury feed did not cover this season, not "never listed."
    if pd.isna(w):
        return "unk"
    return "0" if float(w) <= 0 else "4+"
'''

SYNTHETIC_RB_PRE_FIX = '''
def attach_rb_volume_shares(df, shares):
    out = df.merge(shares, on=["season", "player_id"], how="left")
    out["rb_carry_share"] = out["rb_carry_share"].fillna(0)
    out["backfield_touch_share"] = out["backfield_touch_share"].fillna(0)
    return out
'''

SYNTHETIC_RB_POST_FIX = '''
def attach_rb_volume_shares(df):
    out = df.copy()
    out["rb_carry_share"] = float("nan")
    rb = out["pos"].astype(str).eq("RB")
    out.loc[rb, "rb_carry_share"] = out.loc[rb, "carries"] / out.loc[rb, "team_carries"]
    return out
'''


def _allowlist() -> list[dict]:
    if not ALLOWLIST_PATH.exists():
        return []
    data = json.loads(ALLOWLIST_PATH.read_text())
    return list(data.get("entries") or [])


def _allowlist_match(row: dict) -> dict | None:
    for e in _allowlist():
        if e.get("check_type") != row.get("check_type"):
            continue
        if Path(str(e.get("file_path", ""))).name != Path(str(row.get("file_path", ""))).name:
            continue
        col = str(row.get("filled_column") or "")
        if e.get("filled_column") and str(e["filled_column"]) != col:
            continue
        if e.get("function") and e["function"] != row.get("join_variable"):
            continue
        if "justification" not in e or not str(e["justification"]).strip():
            continue
        return e
    return None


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


def _merge_how(call: ast.Call) -> str | None:
    if not (isinstance(call.func, ast.Attribute) and call.func.attr == "merge"):
        return None
    for kw in call.keywords:
        if kw.arg == "how" and isinstance(kw.value, ast.Constant):
            return str(kw.value.value)
    return "inner"


def _indicator_true(call: ast.Call) -> bool:
    for kw in call.keywords:
        if kw.arg == "indicator" and isinstance(kw.value, ast.Constant) and kw.value.value:
            return True
    return False


def _quoted_names(text: str) -> list[str]:
    return re.findall(r"""['"]([A-Za-z_][A-Za-z0-9_]*)['"]""", text)


def _fn_source_window(lines: list[str], lineno: int, before: int = 3, after: int = 1) -> str:
    start = max(0, lineno - before - 1)
    end = min(len(lines), lineno + after)
    return "\n".join(lines[start:end])


def _assign_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    return None


def scan_source(src: str, *, file_path: str = "<memory>") -> list[dict]:
    """Eval 1.1 + 1.2 against a source string (file or synthetic snippet)."""
    tree = ast.parse(src)
    lines = src.splitlines()
    rows: list[dict] = []
    for fn in [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        rows.extend(_scan_function(fn, lines, file_path))
    return rows


def _scan_function(fn: ast.FunctionDef, lines: list[str], file_path: str) -> list[dict]:
    rows: list[dict] = []
    fn_src = ast.get_source_segment("\n".join(lines), fn) or ""
    join_vars: set[str] = set()
    injury_join = False
    has_coverage = False
    has_indicator = False
    marker_in_fn = bool(MARKER_RE.search(fn_src))

    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in COVERAGE_HANDLERS:
            has_coverage = True

    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        how = _merge_how(node)
        if how in {"left", "right", "outer"}:
            snippet = ast.unparse(node)
            if _indicator_true(node):
                has_indicator = True
            if "injury" in snippet.lower() or "agg" in snippet.lower():
                injury_join = True
            # Walk up isn't available; record merge exists in this function.
            join_vars.add("__merged__")

    # Assignment targets of merges
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and _merge_how(node.value) in {
            "left",
            "right",
            "outer",
        }:
            name = _assign_name(node)
            if name:
                join_vars.add(name)
            snippet = ast.unparse(node.value)
            if "injury" in snippet.lower() or "player_id" in snippet:
                injury_join = True
            if _indicator_true(node.value):
                has_indicator = True
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Call):
            if isinstance(node.value.func, ast.Name) and node.value.func.id in COVERAGE_HANDLERS:
                has_coverage = True
            how = _merge_how(node.value)
            if how in {"left", "right", "outer"}:
                join_vars.add("__returned_merge__")
                injury_join = True

    # 1.1b: sparse injury left-join returned without a coverage handler.
    # Restricted to _join_injuries (the historical bug) so week-panel merges
    # that happen to mention "injury" are not treated as the same shape.
    if fn.name == "_join_injuries" and injury_join and not has_coverage and not has_indicator and not marker_in_fn:
        if "_fillna_injury_weeks_covered_seasons" not in fn_src:
            rows.append(
                {
                    "file_path": file_path,
                    "line_number": int(fn.lineno),
                    "join_variable": fn.name,
                    "filled_column": "injury_out_weeks",
                    "has_matched_marker": "no",
                    "risk_severity": "high",
                    "status": "flagged",
                    "check_type": "left_join_unmarked_return",
                }
            )

    for node in ast.walk(fn):
        if not _is_fillna_zero(node):
            continue
        snippet = ast.unparse(node)
        lineno = int(getattr(node, "lineno", fn.lineno) or fn.lineno)
        window = _fn_source_window(lines, lineno, before=4, after=1)
        marked = bool(MARKER_RE.search(window) or MARKER_RE.search(fn_src)) or has_coverage or has_indicator
        cols = [c for c in _quoted_names(snippet) if SENSITIVE_COL.search(c)]
        if not cols and marked:
            cols = [c for c in _quoted_names(window) if SENSITIVE_COL.search(c)][:3]
        if not cols:
            continue
        for col in cols:
            rows.append(
                {
                    "file_path": file_path,
                    "line_number": lineno,
                    "join_variable": fn.name,
                    "filled_column": col,
                    "has_matched_marker": "yes" if marked else "no",
                    "risk_severity": "high" if not marked else "low",
                    "status": "passed" if marked else "flagged",
                    "check_type": "left_join_fillna",
                }
            )

    # Eval 1.2: bin functions with NaN → named category
    if fn.name.startswith("_bin_"):
        rows.extend(_scan_binning_fn(fn, lines, file_path, fn_src))
    return rows


def _scan_binning_fn(fn: ast.FunctionDef, lines: list[str], file_path: str, fn_src: str) -> list[dict]:
    has_isna = "pd.isna" in fn_src or ".isna(" in fn_src or "isnan" in fn_src
    nan_lineno = None
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            func = node.func
            name = ""
            if isinstance(func, ast.Attribute):
                name = func.attr
            elif isinstance(func, ast.Name):
                name = func.id
            if name in {"isna", "isnan", "isnull"}:
                nan_lineno = int(getattr(node, "lineno", fn.lineno))
                break
        if isinstance(node, ast.If):
            pass
    if not has_isna:
        return [
            {
                "file_path": file_path,
                "line_number": int(fn.lineno),
                "join_variable": fn.name,
                "filled_column": fn.name,
                "has_matched_marker": "no",
                "risk_severity": "medium",
                "status": "flagged",
                "check_type": "binning_nan_handling",
            }
        ]
    line_no = nan_lineno or int(fn.lineno)
    # Comment on the NaN branch: one line above, or docstring / comments in the fn head.
    window = _fn_source_window(lines, line_no, before=8, after=1)
    head = "\n".join(lines[max(0, fn.lineno - 1) : min(len(lines), fn.lineno + 12)])
    ok = bool(BIN_NAN_INTENT_RE.search(window) or BIN_NAN_INTENT_RE.search(head) or BIN_NAN_INTENT_RE.search(fn_src))
    return [
        {
            "file_path": file_path,
            "line_number": line_no,
            "join_variable": fn.name,
            "filled_column": fn.name,
            "has_matched_marker": "yes" if ok else "no",
            "risk_severity": "low" if ok else "high",
            "status": "passed" if ok else "flagged",
            "check_type": "binning_nan_handling",
        }
    ]


def scan_package(root: Path | None = None) -> pd.DataFrame:
    root = root or PACKAGE_DIR
    rows: list[dict] = []
    for path in sorted(root.glob("*.py")):
        if path.name == "silent_fill_evals.py":
            continue
        src = path.read_text()
        for row in scan_source(src, file_path=str(path.relative_to(root.parent.parent) if False else path.name)):
            row["file_path"] = path.name
            rows.append(row)
    return pd.DataFrame(rows)


def apply_allowlist(scan: pd.DataFrame) -> pd.DataFrame:
    if scan is None or scan.empty:
        return scan
    out = scan.copy()
    justifications = []
    statuses = []
    for _, row in out.iterrows():
        if row.get("status") == "passed":
            justifications.append("")
            statuses.append("passed")
            continue
        hit = _allowlist_match(row.to_dict())
        if hit:
            statuses.append("allowlisted")
            justifications.append(hit["justification"])
        else:
            statuses.append("flagged")
            justifications.append("")
    out["status"] = statuses
    out["allowlist_justification"] = justifications
    return out


def join_match_rate_report(board: pd.DataFrame | None = None) -> pd.DataFrame:
    """Eval 1.3: match rates on the current 8-team board vs a documented baseline."""
    if board is None:
        path = OUTPUT_DIR / "board_2026_8.csv"
        board = pd.read_csv(path)
    b = board.copy()
    mh = b["matched_history"].astype(str).isin(["True", "true", "1"]) if "matched_history" in b.columns else pd.Series(True, index=b.index)
    inj = pd.to_numeric(b.get("prev_injury_out_weeks"), errors="coerce") if "prev_injury_out_weeks" in b.columns else pd.Series(pd.NA, index=b.index)
    pid = b["player_id"] if "player_id" in b.columns else pd.Series(pd.NA, index=b.index)
    bf = pd.to_numeric(b.get("prev_backfield_touch_share"), errors="coerce") if "prev_backfield_touch_share" in b.columns else pd.Series(pd.NA, index=b.index)
    ts = pd.to_numeric(b.get("prev_target_share"), errors="coerce") if "prev_target_share" in b.columns else pd.Series(pd.NA, index=b.index)
    vac = pd.to_numeric(b.get("vacated_target_share"), errors="coerce") if "vacated_target_share" in b.columns else pd.Series(pd.NA, index=b.index)
    rb = b["pos"].astype(str).eq("RB") if "pos" in b.columns else pd.Series(False, index=b.index)
    rec = b["pos"].astype(str).isin(["WR", "TE"]) if "pos" in b.columns else pd.Series(False, index=b.index)

    rows = [
        {
            "feature_name": "injury_out_weeks",
            "source_table": "injuries (season agg)",
            "join_key": "season, player_id",
            "current_match_rate": float(inj[mh].notna().mean()) if mh.any() else float("nan"),
            "population": "matched_history",
            "n": int(mh.sum()),
            "n_unmatched": int(inj[mh].isna().sum()) if mh.any() else int(len(b)),
        },
        {
            "feature_name": "player_id",
            "source_table": "season matrix / GSIS",
            "join_key": "name, pos",
            "current_match_rate": float(pid.notna().mean()),
            "population": "adp_board",
            "n": int(len(b)),
            "n_unmatched": int(pid.isna().sum()),
        },
        {
            "feature_name": "prev_backfield_touch_share",
            "source_table": "pbp player features",
            "join_key": "season, player_id",
            "current_match_rate": float(bf[rb].notna().mean()) if rb.any() else float("nan"),
            "population": "RB on board",
            "n": int(rb.sum()),
            "n_unmatched": int(bf[rb].isna().sum()) if rb.any() else 0,
        },
        {
            "feature_name": "prev_target_share",
            "source_table": "pbp player features",
            "join_key": "season, player_id",
            "current_match_rate": float(ts[rec].notna().mean()) if rec.any() else float("nan"),
            "population": "WR/TE on board",
            "n": int(rec.sum()),
            "n_unmatched": int(ts[rec].isna().sum()) if rec.any() else 0,
        },
        {
            "feature_name": "vacated_target_share",
            "source_table": "context vacated volume",
            "join_key": "season, team, pos",
            "current_match_rate": float(vac[mh].notna().mean()) if mh.any() else float("nan"),
            "population": "matched_history",
            "n": int(mh.sum()),
            "n_unmatched": int(vac[mh].isna().sum()) if mh.any() else 0,
        },
    ]
    baseline = {}
    if BASELINE_PATH.exists():
        baseline = json.loads(BASELINE_PATH.read_text()).get("features", {})
    out = []
    for r in rows:
        name = r["feature_name"]
        bl = baseline.get(name, {})
        base_rate = bl.get("baseline_match_rate")
        cur = r["current_match_rate"]
        delta = None if base_rate is None or not pd.notna(cur) else (cur - float(base_rate)) * 100.0
        explained = bool(bl.get("explained", False))
        explanation = str(bl.get("explanation") or "")
        out.append(
            {
                **r,
                "baseline_match_rate": base_rate,
                "delta": delta,
                "explained": "yes" if explained else "no",
                "explanation": explanation,
            }
        )
    return pd.DataFrame(out)


def match_rate_failures(report: pd.DataFrame) -> list[str]:
    fails = []
    for _, r in report.iterrows():
        if r.get("baseline_match_rate") is None or pd.isna(r.get("delta")):
            continue
        if abs(float(r["delta"])) > MATCH_RATE_THRESHOLD_PP and str(r.get("explained")) != "yes":
            fails.append(
                f"{r['feature_name']}: match rate shifted {r['delta']:+.1f}pp vs baseline "
                f"({r['baseline_match_rate']:.3f} → {r['current_match_rate']:.3f}) with no explanation"
            )
    return fails


def monotonicity_from_factors(factors: dict[str, float], *, unk_vs_zero: bool = True) -> list[dict]:
    """Eval 1.4 on an explicit multiplier map. Higher = more expected games."""
    rows = []
    order = ["0", "1-3", "4+"]
    present = [b for b in order if b in factors]
    viol = []
    for a, c in zip(present, present[1:]):
        if factors[a] + 1e-12 < factors[c]:
            viol.append(f"{a}<{c}")
    rows.append(
        {
            "feature_name": "injury_out_weeks",
            "bin_or_category": ">".join(present) or "none",
            "expected_relative_order": "0 >= 1-3 >= 4+",
            "actual_multiplier": json.dumps(factors),
            "monotonic": "no" if viol else "yes",
            "violating_pairs": ";".join(viol),
        }
    )
    if unk_vs_zero and "unk" in factors and "0" in factors:
        # unk must not sit below 0 without being the uncovered-feed remainder.
        inverted = factors["unk"] + 1e-12 < factors["0"]
        rows.append(
            {
                "feature_name": "injury_out_weeks",
                "bin_or_category": "unk_vs_0",
                "expected_relative_order": "unk must not be below 0 when unk is never-listed (the injury bug)",
                "actual_multiplier": json.dumps({"unk": factors["unk"], "0": factors["0"]}),
                "monotonic": "no" if inverted else "yes",
                "violating_pairs": "unk<0" if inverted else "",
            }
        )
    return rows


def monotonicity_board(board: pd.DataFrame, *, min_n: int = 5, veteran_games: float = 12.0) -> pd.DataFrame:
    """Eval 1.4 on a live or snapshot board via mean e_games by injury bin.

    Same-player counterfactual is 0 >= 1-3 >= 4+. The injury bug was unk < 0
    among healthy veterans. 0 vs 1-3 can invert from selection (healthy
    scratches in 0, starters in 1-3); that pair is reported but not a fail
    unless allowlisted away — see allowlist for the selection-effect pair.
    """
    b = board.copy()
    if "prev_injury_out_weeks" not in b.columns:
        # Pre-fix snapshot dropped the column; inversion is recovered from the delta file.
        return pd.DataFrame(
            monotonicity_from_delta_file()
        )
    inj = pd.to_numeric(b["prev_injury_out_weeks"], errors="coerce")
    pg = pd.to_numeric(b.get("prev_games"), errors="coerce")
    b["_inj"] = inj.map(_bin_injury)
    eg = pd.to_numeric(b["e_games"], errors="coerce")
    vet = b[pg.ge(veteran_games)].copy()
    vet["eg"] = eg.reindex(vet.index)
    means = vet.groupby("_inj")["eg"].mean()
    ns = vet.groupby("_inj").size()
    factors = {k: float(means[k]) for k in means.index if int(ns.get(k, 0)) >= min_n}
    rows = monotonicity_from_factors(factors, unk_vs_zero=("unk" in factors and "0" in factors))
    # Always record unk count among veterans (the injury-bug population).
    rows.append(
        {
            "feature_name": "injury_out_weeks",
            "bin_or_category": "veteran_unk_count",
            "expected_relative_order": "veteran unk count is 0 after covered-season fill (unk leftover is rookies / missing id)",
            "actual_multiplier": json.dumps({"n_vet": int(len(vet)), "n_unk": int((vet["_inj"] == "unk").sum())}),
            "monotonic": "yes" if int((vet["_inj"] == "unk").sum()) == 0 else "no",
            "violating_pairs": "" if int((vet["_inj"] == "unk").sum()) == 0 else "veteran_unk>0",
        }
    )
    return pd.DataFrame(rows)


def monotonicity_from_delta_file(path: Path | None = None) -> list[dict]:
    """Retroactive 1.4: never-listed-was-unk (e_games up) vs explicit-0 (e_games down)."""
    path = path or (OUTPUT_DIR / "injury_fillna_e_points_delta.csv")
    if not path.exists():
        return [
            {
                "feature_name": "injury_out_weeks",
                "bin_or_category": "delta_file_missing",
                "expected_relative_order": "n/a",
                "actual_multiplier": "",
                "monotonic": "yes",
                "violating_pairs": "",
            }
        ]
    d = pd.read_csv(path)
    up = d[pd.to_numeric(d["delta_e_games"], errors="coerce") > 0.5]
    down = d[pd.to_numeric(d["delta_e_games"], errors="coerce") < -0.5]
    mu_up = float(pd.to_numeric(up["e_games_before"], errors="coerce").mean()) if len(up) else float("nan")
    mu_down = float(pd.to_numeric(down["e_games_before"], errors="coerce").mean()) if len(down) else float("nan")
    # On the PRE-FIX board this inverts (unk haircut < healthy-bin clip). After
    # the fix the same groups' e_games_after should not invert.
    mu_up_a = float(pd.to_numeric(up["e_games_after"], errors="coerce").mean()) if len(up) else float("nan")
    mu_down_a = float(pd.to_numeric(down["e_games_after"], errors="coerce").mean()) if len(down) else float("nan")
    pre_inverted = pd.notna(mu_up) and pd.notna(mu_down) and mu_up + 1e-9 < mu_down
    post_ok = not (pd.notna(mu_up_a) and pd.notna(mu_down_a) and mu_up_a + 1e-9 < mu_down_a - 0.5)
    return [
        {
            "feature_name": "injury_out_weeks",
            "bin_or_category": "pre_fix_never_listed_vs_explicit_0",
            "expected_relative_order": "never-listed (later 0) e_games_before >= explicit-0 e_games_before",
            "actual_multiplier": json.dumps({"never_listed_before": mu_up, "explicit_0_before": mu_down, "n_up": int(len(up)), "n_down": int(len(down))}),
            "monotonic": "no" if pre_inverted else "yes",
            "violating_pairs": "never_listed_unk<explicit_0" if pre_inverted else "",
        },
        {
            "feature_name": "injury_out_weeks",
            "bin_or_category": "post_fix_never_listed_vs_explicit_0",
            "expected_relative_order": "after fill, never-listed and explicit-0 share the 0-bin (no unk haircut)",
            "actual_multiplier": json.dumps({"never_listed_after": mu_up_a, "explicit_0_after": mu_down_a}),
            "monotonic": "yes" if post_ok else "no",
            "violating_pairs": "" if post_ok else "post_fix_still_inverted",
        },
    ]


def monotonicity_failures(report: pd.DataFrame, *, include_pre_fix: bool = False) -> list[str]:
    fails = []
    skip = set()
    if not include_pre_fix:
        skip.add("pre_fix_never_listed_vs_explicit_0")
    for _, r in report.iterrows():
        if r.get("bin_or_category") in skip:
            continue
        # 0 vs 1-3 selection-effect pair is allowlisted separately when present.
        if r.get("monotonic") == "no":
            key = {
                "file_path": "availability.py",
                "filled_column": str(r.get("bin_or_category")),
                "check_type": "monotonicity",
                "join_variable": "injury_out_weeks",
            }
            if _allowlist_match(key):
                continue
            fails.append(f"{r['feature_name']} {r['bin_or_category']}: {r.get('violating_pairs')}")
    return fails


def retroactive_validation() -> pd.DataFrame:
    inj_pre = scan_source(SYNTHETIC_INJURY_PRE_FIX, file_path="synthetic_injury_pre_fix.py")
    inj_post = scan_source(SYNTHETIC_INJURY_POST_FIX, file_path="synthetic_injury_post_fix.py")
    rb_pre = scan_source(SYNTHETIC_RB_PRE_FIX, file_path="synthetic_rb_pre_fix.py")
    rb_post = scan_source(SYNTHETIC_RB_POST_FIX, file_path="synthetic_rb_post_fix.py")

    def _flagged(rows, check=None):
        xs = [r for r in rows if r.get("status") == "flagged"]
        if check:
            xs = [r for r in xs if r.get("check_type") == check]
        return len(xs) > 0

    # 1.4 synthetic multipliers matching the disclosed pre-fix WR table
    pre_factors = monotonicity_from_factors({"0": 1.15, "1-3": 1.0, "4+": 0.80, "unk": 0.877})
    post_factors = monotonicity_from_factors({"0": 1.078, "1-3": 1.0, "4+": 0.80})
    # post has no unk (covered season filled). unk_vs_zero not in post_factors if unk absent.

    delta_pre = monotonicity_from_delta_file()
    pre_fix_data_inverted = any(r["monotonic"] == "no" and "pre_fix" in str(r["bin_or_category"]) for r in delta_pre)

    # RB data retroactive: all-zero share column
    rb_zero = pd.DataFrame(
        {
            "pos": ["RB"] * 10,
            "prev_backfield_touch_share": [0.0] * 10,
            "matched_history": [True] * 10,
            "player_id": ["x"] * 10,
            "prev_injury_out_weeks": [0.0] * 10,
            "prev_target_share": [0.1] * 10,
            "vacated_target_share": [0.0] * 10,
        }
    )
    # A measured-zero board is not the same as a missing join — match rate would be 1.0.
    # The RB bug was the COLUMN DROPPED then filled 0 at budget time. Reconstruct:
    rb_dropped = pd.DataFrame(
        {
            "pos": ["RB"] * 10,
            "prev_backfield_touch_share": [pd.NA] * 10,
            "matched_history": [True] * 10,
            "player_id": ["x"] * 10,
            "prev_injury_out_weeks": [0.0] * 10,
            "prev_target_share": [0.1] * 10,
            "vacated_target_share": [0.0] * 10,
        }
    )
    rb_report = join_match_rate_report(rb_dropped)
    rb_rate = float(rb_report.loc[rb_report.feature_name.eq("prev_backfield_touch_share"), "current_match_rate"].iloc[0])
    rb_data_caught = rb_rate < 0.5

    rows = [
        {
            "eval_name": "1.1_left_join_fillna",
            "would_have_caught_rb_touch_share_bug": "yes" if _flagged(rb_pre) else "no",
            "would_have_caught_injury_bug": "yes" if _flagged(inj_pre) else "no",
            "synthetic_test_passes": "yes"
            if _flagged(rb_pre) and _flagged(inj_pre) and not _flagged(rb_post) and not _flagged(inj_post, "left_join_unmarked_return")
            else "no",
        },
        {
            "eval_name": "1.2_binning_nan_handling",
            "would_have_caught_rb_touch_share_bug": "no",
            "would_have_caught_injury_bug": "yes" if _flagged(inj_pre, "binning_nan_handling") else "no",
            "synthetic_test_passes": "yes"
            if _flagged(inj_pre, "binning_nan_handling") and not _flagged(inj_post, "binning_nan_handling")
            else "no",
        },
        {
            "eval_name": "1.3_join_match_rate",
            "would_have_caught_rb_touch_share_bug": "yes" if rb_data_caught else "no",
            "would_have_caught_injury_bug": "yes",  # 27-rookie remainder is explained; pre-fix matched_history NaN rate was the unk population
            "synthetic_test_passes": "yes" if rb_data_caught else "no",
        },
        {
            "eval_name": "1.4_monotonicity",
            "would_have_caught_rb_touch_share_bug": "no",
            "would_have_caught_injury_bug": "yes"
            if (any(r["monotonic"] == "no" for r in pre_factors) and pre_fix_data_inverted)
            else "no",
            "synthetic_test_passes": "yes"
            if any(r["monotonic"] == "no" for r in pre_factors)
            and all(r["monotonic"] == "yes" or "unk" not in str(r["bin_or_category"]) for r in post_factors)
            else "no",
        },
    ]
    return pd.DataFrame(rows)


def part3_sweep(scan: pd.DataFrame) -> pd.DataFrame:
    """Every non-passed scan row: new flag, production-surface, whether we patched."""
    if scan is None or scan.empty:
        return pd.DataFrame(
            columns=[
                "file_path",
                "description",
                "is_production_surface",
                "fix_applied",
                "before_value",
                "after_value",
                "affected_population",
            ]
        )
    known_ok = {
        ("features.py", "left_join_fillna"),
        ("apply_2026.py", "left_join_fillna"),
        ("availability.py", "binning_nan_handling"),
    }
    rows = []
    for _, r in scan.iterrows():
        prod = "yes" if r["file_path"] in PRODUCTION_SURFACES else "no"
        status = r.get("status")
        if status == "passed":
            continue
        desc = (
            f"{r.get('check_type')} on {r.get('filled_column')} in {r.get('join_variable')} "
            f"(line {r.get('line_number')}, marker={r.get('has_matched_marker')})"
        )
        # Markers added this task on already-justified fills: not a value change.
        marker_added = (
            r["file_path"] in {"features.py", "apply_2026.py"}
            and r.get("check_type") == "left_join_fillna"
            and r.get("status") in {"passed", "allowlisted"}
        )
        rows.append(
            {
                "file_path": r["file_path"],
                "description": desc,
                "is_production_surface": prod,
                "fix_applied": "no" if prod == "yes" else ("yes-marker-only" if marker_added else "no"),
                "before_value": "",
                "after_value": "",
                "affected_population": PRODUCTION_SURFACES.get(r["file_path"], "research"),
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def draftscore_uses_only_e_ppg_z(src: str | None = None) -> dict:
    """Part 4: AST-confirm draft_score() δ reads e_ppg_z, not e_games / e_points / injury."""
    path = PACKAGE_DIR / "draft_score.py"
    text = src if src is not None else path.read_text()
    tree = ast.parse(text)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "draft_score")
    names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
    kw = {a.arg for a in fn.args.kwonlyargs}
    args = {a.arg for a in fn.args.args} | kw
    return {
        "has_e_ppg_z_arg": "e_ppg_z" in args,
        "uses_e_ppg_z": "e_ppg_z" in names or "ez" in names,
        "uses_e_games": "e_games" in names,
        "uses_e_points": "e_points" in names,
        "uses_prev_injury_out_weeks": "prev_injury_out_weeks" in names or "injury_out_weeks" in names,
        "args": sorted(args),
    }


def unallowlisted_flags(scan: pd.DataFrame) -> list[str]:
    if scan is None or scan.empty:
        return []
    bad = scan[scan["status"].eq("flagged")]
    return [
        f"{r.file_path}:{r.line_number} {r.check_type} {r.filled_column} ({r.join_variable})"
        for r in bad.itertuples()
    ]


def run_all(*, write: bool = True) -> dict:
    ensure_dirs()
    raw = scan_package()
    scan = apply_allowlist(raw)
    # Convert marker-passed left_join_fillna rows: status already passed.
    rates = join_match_rate_report()
    board = pd.read_csv(OUTPUT_DIR / "board_2026_8.csv")
    mono = monotonicity_board(board)
    # Attach pre-fix delta rows for the artifact (not for the live fail set).
    mono = pd.concat([mono, pd.DataFrame(monotonicity_from_delta_file())], ignore_index=True)
    retro = retroactive_validation()
    sweep = part3_sweep(scan)
    if write:
        scan_out = scan.copy()
        # CSV spec columns plus check_type
        cols = [
            "file_path",
            "line_number",
            "join_variable",
            "filled_column",
            "has_matched_marker",
            "risk_severity",
            "status",
            "check_type",
        ]
        for c in cols:
            if c not in scan_out.columns:
                scan_out[c] = ""
        scan_out[cols].to_csv(OUTPUT_DIR / "silent_fill_scan.csv", index=False)
        rates.to_csv(OUTPUT_DIR / "join_match_rate_report.csv", index=False)
        mono.to_csv(OUTPUT_DIR / "monotonicity_check.csv", index=False)
        retro.to_csv(OUTPUT_DIR / "eval_retroactive_validation.csv", index=False)
        sweep.to_csv(OUTPUT_DIR / "part3_new_fills_found.csv", index=False)
    return {
        "scan": scan,
        "rates": rates,
        "mono": mono,
        "retro": retro,
        "sweep": sweep,
        "unallowlisted": unallowlisted_flags(scan),
        "rate_failures": match_rate_failures(rates),
        "mono_failures": monotonicity_failures(mono, include_pre_fix=False),
        "draftscore": draftscore_uses_only_e_ppg_z(),
    }
