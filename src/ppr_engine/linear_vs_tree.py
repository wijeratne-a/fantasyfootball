"""Identical-input linear vs LightGBM diagnostic. Research only.

Arm A is PPG v4's shrunk lagged-component blend (`pred_blend_t2`), the strongest
current linear on the published ledger (MAE 2.846 vs prior-only 3.064 on n=6534).
points.py ridge lost to prior-only (3.263 vs 3.064), so it is not the comparison
target. Arm B is LightGBM on the same lagged columns `component_ppg` reads —
no added, removed, or extra-transformed features.

Does not import pick_dispatch, draft_score, or slot_policy.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ppr_engine.config import BACKTEST_SEASONS, SKILL_POSITIONS
from ppr_engine.ingest import load_table
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.ppg_v4 import (
    BOOT_SEED,
    N_BOOT,
    prepare_table,
    walk_forward,
    year_block_delta_ci,
)
from ppr_engine.projection_baseline import assign_cohort
from ppr_engine.scoring_spec import assert_locked_scoring, scoring_hash

MODEL_VERSION = "linear_vs_tree_2026.08.25_research"
REQUIRED_HASH = "dae0e05e986e5fe0"

# Exact columns consumed by ppg_v4.component_ppg (plus pos grouping / new_oc mix).
TREE_FEATURES = [
    "lag_games",
    "lag_ppg",
    "prior_ppg",
    "lag_sum_targets",
    "lag_sum_receptions",
    "lag_sum_receiving_yards",
    "lag_sum_receiving_tds",
    "lag_target_share",
    "lag_sum_carries",
    "lag_sum_rushing_yards",
    "lag_sum_rushing_tds",
    "lag_rb_carry_share",
    "lag_rb_target_share_of_rb",
    "lag_sum_passing_attempts",
    "lag_sum_passing_yards",
    "lag_sum_passing_tds",
    "lag_sum_interceptions",
    "lag_pass_att_share",
    "lag_sum_rushing_fumbles_lost",
    "lag_sum_receiving_fumbles_lost",
    "lag_sum_sack_fumbles_lost",
    "lag_dropback_on_field",
    "lag_pbp_inferred_route_share",
    "lag_snap_proxy_route_participation",
    "lag_team_dropbacks",
    "lag_tb_team_dropbacks_pg",
    "lag_tb_team_targets_pg",
    "lag_tb_team_rb_carries_pg",
    "lag_tb_team_rb_targets_pg",
    "lag_tb_team_pass_attempts_pg",
    "new_oc",
    "pos_QB",
    "pos_RB",
    "pos_WR",
    "pos_TE",
]

# +1 where football theory is directional. 0 otherwise (no age in this set).
_MONOTONE_PLUS = {
    "lag_target_share",
    "lag_sum_targets",
    "lag_sum_receptions",
    "lag_sum_carries",
    "lag_rb_carry_share",
    "lag_ppg",
    "prior_ppg",
    "lag_dropback_on_field",
    "lag_pbp_inferred_route_share",
    "lag_snap_proxy_route_participation",
}

COHORTS = (
    "veteran_all",
    "rookie",
    "year2_3_wr",
    "contingent_rb",
    "rb_committee",
    "veteran_injury_return",
    "veteran_role_change",
    "veteran_stable",
    "te_hierarchy",
    "qb_component",
    "other",
)


def _require_lightgbm():
    try:
        import lightgbm as lgb  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "LightGBM is an optional extra. Install with: uv sync --extra trees"
        ) from exc
    return __import__("lightgbm")


def _encode(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    pos = out["pos"].astype(str)
    for p in SKILL_POSITIONS:
        out[f"pos_{p}"] = pos.eq(p).astype(float)
    if "new_oc" in out.columns:
        out["new_oc"] = out["new_oc"].fillna(False).astype(bool).astype(float)
    else:
        out["new_oc"] = 0.0
    return out


def _xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    enc = _encode(df)
    cols = [c for c in TREE_FEATURES if c in enc.columns]
    x = enc[cols].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(enc["next_ppg"], errors="coerce")
    return x, y


def _monotone(cols: list[str]) -> list[int]:
    return [1 if c in _MONOTONE_PLUS else 0 for c in cols]


def _fit_lgb(train: pd.DataFrame):
    lgb = _require_lightgbm()
    x, y = _xy(train)
    m = y.notna()
    x, y = x.loc[m], y.loc[m]
    if len(y) < 80:
        return None
    cols = list(x.columns)
    years = sorted(pd.to_numeric(train.loc[m, "season"], errors="coerce").dropna().unique())
    params = {
        "objective": "regression",
        "metric": "l1",
        "max_depth": 3,
        "min_child_samples": 40,
        "lambda_l1": 0.1,
        "lambda_l2": 1.0,
        "learning_rate": 0.05,
        "verbosity": -1,
        "monotone_constraints": _monotone(cols),
        "force_row_wise": True,
    }
    dtrain_full = lgb.Dataset(x, label=y, feature_name=cols, free_raw_data=False)
    if len(years) >= 2:
        val_year = int(years[-1])
        tr_m = pd.to_numeric(train.loc[m, "season"], errors="coerce") < val_year
        va_m = pd.to_numeric(train.loc[m, "season"], errors="coerce") == val_year
        if int(tr_m.sum()) >= 80 and int(va_m.sum()) >= 30:
            dtr = lgb.Dataset(x.loc[tr_m.values], label=y.loc[tr_m.values], feature_name=cols)
            dva = lgb.Dataset(x.loc[va_m.values], label=y.loc[va_m.values], feature_name=cols, reference=dtr)
            model = lgb.train(
                params,
                dtr,
                num_boost_round=400,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(0)],
            )
            return model, cols
    model = lgb.train(params, dtrain_full, num_boost_round=200, callbacks=[lgb.log_evaluation(0)])
    return model, cols


def _predict_lgb(model_pack, hold: pd.DataFrame) -> np.ndarray:
    if model_pack is None:
        return np.full(len(hold), np.nan)
    model, cols = model_pack
    x, _ = _xy(hold)
    for c in cols:
        if c not in x.columns:
            x[c] = np.nan
    x = x[cols]
    pred = model.predict(x)
    return np.clip(np.asarray(pred, dtype=float), 0.0, 40.0)


def _arm_a_from_v4(hist: pd.DataFrame) -> pd.DataFrame:
    """Reuse the published v4 walk-forward (identical shrinkage blend) when present."""
    path = OUTPUT_DIR / "ppg_v4_oos_predictions.csv"
    if path.exists():
        print(f"  arm A reused from {path.name} (v4 pred_blend_t2, n=6534 ledger)", flush=True)
        oos_a = pd.read_csv(path)
    else:
        print("  arm A (v4 shrunk-linear blend, recomputing walk_forward) …", flush=True)
        oos_a, _ = walk_forward(hist)
    games = hist[["player_id", "season", "games"]].drop_duplicates(["player_id", "season"])
    oos_a["player_id"] = oos_a["player_id"].astype(str)
    games["player_id"] = games["player_id"].astype(str)
    oos_a["season"] = pd.to_numeric(oos_a["season"], errors="coerce")
    games["season"] = pd.to_numeric(games["season"], errors="coerce")
    if "games" not in oos_a.columns:
        oos_a = oos_a.merge(games, on=["player_id", "season"], how="left")
    return oos_a


def walk_forward_both(hist: pd.DataFrame) -> pd.DataFrame:
    """Arm A = v4 blend (existing walk_forward). Arm B = LightGBM on TREE_FEATURES."""
    oos_a = _arm_a_from_v4(hist)
    keep_a = oos_a[
        [
            c
            for c in (
                "player_id",
                "season",
                "pos",
                "cohort",
                "next_ppg",
                "prior_ppg",
                "pred_blend_t2",
                "games",
            )
            if c in oos_a.columns
        ]
    ].rename(columns={"pred_blend_t2": "arm_a"}).copy()
    print("  arm B (LightGBM max_depth=3) …", flush=True)
    years = [y for y in BACKTEST_SEASONS if y in set(pd.to_numeric(hist["season"], errors="coerce").dropna().astype(int))]
    parts = []
    for i, year in enumerate(years):
        print(f"  tree fold {year} ({i+1}/{len(years)})", flush=True)
        train = hist[pd.to_numeric(hist["season"], errors="coerce") < year]
        hold = hist[pd.to_numeric(hist["season"], errors="coerce") == year].copy()
        if train.empty or hold.empty:
            continue
        pack = _fit_lgb(train)
        hold["arm_b"] = _predict_lgb(pack, hold)
        parts.append(hold[["player_id", "season", "pos", "cohort", "next_ppg", "prior_ppg", "games", "arm_b"]])
    oos_b = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    keep_a["player_id"] = keep_a["player_id"].astype(str)
    oos_b["player_id"] = oos_b["player_id"].astype(str)
    keep_a["season"] = pd.to_numeric(keep_a["season"], errors="coerce")
    oos_b["season"] = pd.to_numeric(oos_b["season"], errors="coerce")
    out = keep_a.merge(oos_b, on=["player_id", "season"], how="inner", suffixes=("", "_b"))
    if "pos" not in out.columns and "pos_b" in out.columns:
        out["pos"] = out["pos_b"]
    if "cohort" not in out.columns and "cohort_b" in out.columns:
        out["cohort"] = out["cohort_b"]
    if "next_ppg" not in out.columns:
        out["next_ppg"] = out.get("next_ppg_b")
    out["ppg"] = pd.to_numeric(out["next_ppg"], errors="coerce")
    return out


def _cohort_mask(df: pd.DataFrame, name: str) -> pd.Series:
    if name == "ALL":
        return pd.Series(True, index=df.index)
    if name == "veteran_all":
        return df["prior_ppg"].notna()
    return df["cohort"].astype(str).eq(name)


def evaluate(oos: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pop = oos[oos["ppg"].notna() & oos["arm_a"].notna() & oos["arm_b"].notna()].copy()
    vets = pop[pop["prior_ppg"].notna()]
    groups = [("ALL", pop), ("veteran_all", vets)] + [
        (c, pop[pop["cohort"].astype(str).eq(c)]) for c in COHORTS if c != "veteran_all"
    ]
    for name, sub in groups:
        n = int(len(sub))
        if n < 30:
            continue
        mae_a = float((sub["arm_a"] - sub["ppg"]).abs().mean())
        mae_b = float((sub["arm_b"] - sub["ppg"]).abs().mean())
        dmean, dlo, dhi = year_block_delta_ci(sub, "arm_a", "arm_b", ycol="ppg", n_boot=N_BOOT, seed=BOOT_SEED)
        excl = bool(pd.notna(dlo) and pd.notna(dhi) and ((dhi < 0) or (dlo > 0)))
        if excl and dmean < 0:
            winner = "arm_b"
        elif excl and dmean > 0:
            winner = "arm_a"
        else:
            winner = "tie"
        rows.append(
            {
                "cohort": name,
                "n": n,
                "arm_a_mae": mae_a,
                "arm_b_mae": mae_b,
                "delta_b_minus_a": dmean,
                "delta_ci_lower": dlo,
                "delta_ci_upper": dhi,
                "year_block_bootstrap_n": N_BOOT,
                "winner": winner,
                "ci_excludes_zero": "yes" if excl else "no",
            }
        )
    return pd.DataFrame(rows)


def write_part1_report(diag: pd.DataFrame) -> None:
    ensure_dirs()
    all_row = diag[diag["cohort"].eq("ALL")].iloc[0].to_dict() if (diag["cohort"] == "ALL").any() else {}
    wins_b = diag[diag["winner"].eq("arm_b") & diag["ci_excludes_zero"].eq("yes")]
    lines = [
        "# Linear vs tree diagnostic",
        "",
        f"Generated {datetime.now(timezone.utc).isoformat()} · scoring `{scoring_hash()}` · {MODEL_VERSION}.",
        "",
        "**Arm A** = PPG v4 `pred_blend_t2` (shrunk lagged components blended with prior PPG). Chosen because it is the strongest current linear on the ledger (2.846 vs prior-only 3.064 on n=6534). `points.py` ridge lost to prior-only (3.263 vs 3.064) and is not the comparison target.",
        "",
        "**Arm B** = LightGBM `max_depth=3`, `min_child_samples=40`, `lambda_l1=0.1`, `lambda_l2=1.0`. Monotone +1 on target-share/receptions and carry-share/carries (and related volume lags). Early stopping uses only the last *training* year as validation — never the holdout year. Walk-forward `season < year`.",
        "",
        "Identical input columns: `TREE_FEATURES` in `linear_vs_tree.py` (the lagged fields `component_ppg` reads). No extra features.",
        "",
        "Research only. LightGBM is an optional `[trees]` extra. This result does not authorize adding trees to `points.py`, `ppg_v4.py`, or any production path.",
        "",
        "## Results",
        "",
        diag.to_string(index=False),
        "",
    ]
    if wins_b.empty:
        lines += [
            "## Verdict",
            "",
            "Arm B does **not** beat Arm A with a year-block CI excluding zero in aggregate or in any reported cohort. "
            "The documented MAE plateau is **signal-limited, not architecture-limited**.",
            "",
            "Recommendation: freeze on shrunk linear + (if separately validated) the volume simplex; deprioritize further model-family experiments; redirect remaining research toward feature acquisition (traveling OC profiles, role_rz_gap / red-zone share as a *future* candidate — not adopted here).",
            "",
        ]
    else:
        lines += [
            "## Verdict",
            "",
            "Arm B beat Arm A with a CI excluding zero in: " + ", ".join(wins_b["cohort"].astype(str)),
            "",
            "Do not generalize a cohort-specific tree win into a repo-wide architecture change. Promotion would still need championship simulation, disruption, and `promotion.evaluate()`. This diagnostic does not authorize that.",
            "",
        ]
    if all_row:
        lines.append(
            f"Pooled ALL: n={all_row.get('n')} MAE_A={all_row.get('arm_a_mae'):.3f} MAE_B={all_row.get('arm_b_mae'):.3f} "
            f"Δ={all_row.get('delta_b_minus_a'):.3f} CI [{all_row.get('delta_ci_lower'):.3f}, {all_row.get('delta_ci_upper'):.3f}] "
            f"winner={all_row.get('winner')} ci_excludes_zero={all_row.get('ci_excludes_zero')}."
        )
    path = REPORTS_DIR / "linear_vs_tree.md"
    path.write_text("\n".join(lines))
    print(f"  report → {path}")


def run_linear_vs_tree(n_teams: int = 8) -> pd.DataFrame:
    del n_teams  # CLI flag for consistency; diagnostic is league-scoring locked, not draft-size.
    assert_locked_scoring(where="linear_vs_tree")
    _require_lightgbm()
    ensure_dirs()
    matrix = load_table("feature_matrix")
    hist, _ = prepare_table(matrix)
    hist["cohort"] = assign_cohort(hist)
    hist["next_ppg"] = pd.to_numeric(hist.get("ppg"), errors="coerce")
    oos = walk_forward_both(hist)
    diag = evaluate(oos)
    path = OUTPUT_DIR / "linear_vs_tree_diagnostic.csv"
    diag.to_csv(path, index=False)
    print(f"  wrote {path} ({len(diag)} rows)")
    oos.to_csv(OUTPUT_DIR / "linear_vs_tree_oos.csv", index=False)
    write_part1_report(diag)
    (OUTPUT_DIR / "linear_vs_tree_meta.json").write_text(
        json.dumps(
            {
                "arm_a": "ppg_v4 pred_blend_t2",
                "arm_b": "lightgbm max_depth=3",
                "features": TREE_FEATURES,
                "scoring_hash": scoring_hash(),
                "n_oos": int(len(oos)),
            },
            indent=2,
        )
    )
    return diag
