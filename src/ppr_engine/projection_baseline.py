"""Baseline points board + cohort residual V3. Research-only. Does not change DraftScore."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ppr_engine.availability import e_games_leave_one_year, e_games_pooled
from ppr_engine.config import APPLY_SEASON, BACKTEST_SEASONS, LEAGUE_TEAMS, MIN_GAMES, SEASONS, SHRINK_K, SKILL_POSITIONS
from ppr_engine.ingest import load_table
from ppr_engine.lineup_ev import replacement_ppg
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.points import _fit_ridge
from ppr_engine.scoring_spec import assert_locked_scoring, scoring_hash, scoring_spec

MODEL_VERSION = "projection_baseline_v3_2026.08.22_research"
RESIDUAL_FEATURES = [
    "new_hc",
    "new_oc",
    "new_qb",
    "vacated_target_share",
    "vacated_touch_share",
    "next_man_target",
    "next_man_touch",
    "prev_injury_out_weeks",
    "career_year",
    "short_sample",
    "thin_wr_room",
    "ol_upgrade_proxy",
]
COHORTS = (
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


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _num(s) -> pd.Series:
    if s is None:
        return pd.Series(dtype=float)
    return pd.to_numeric(s, errors="coerce")


def _bool(s) -> pd.Series:
    if s is None:
        return pd.Series(False, dtype=bool)
    if isinstance(s, pd.Series):
        if s.dtype == bool:
            return s.fillna(False)
        return s.astype(str).str.lower().isin(["1", "true", "yes"])
    return pd.Series(False, dtype=bool)


def prior_ppg_col(df: pd.DataFrame) -> pd.Series:
    for c in ("prev_ppg", "ppg_prior"):
        if c in df.columns:
            return _num(df[c])
    return pd.Series(np.nan, index=df.index)


def prior_games_col(df: pd.DataFrame) -> pd.Series:
    for c in ("prev_games", "games_prior"):
        if c in df.columns:
            return _num(df[c])
    return pd.Series(np.nan, index=df.index)


def shrink_prior_ppg(df: pd.DataFrame, pos_mean: dict[str, float] | None = None) -> pd.Series:
    """James-Stein: (n * prior_ppg + k * pos_mean) / (n + k)."""
    ppg = prior_ppg_col(df)
    n = prior_games_col(df).fillna(0).clip(lower=0)
    if pos_mean is None:
        pos_mean = {
            pos: float(ppg[df["pos"].eq(pos)].median())
            for pos in SKILL_POSITIONS
            if df["pos"].eq(pos).any()
        }
    mu = df["pos"].map(lambda p: pos_mean.get(str(p), float(ppg.median()) if ppg.notna().any() else 10.0))
    k = float(SHRINK_K)
    out = (n * ppg + k * mu) / (n + k)
    return out.where(ppg.notna())


def assign_cohort(df: pd.DataFrame) -> pd.Series:
    ppg = prior_ppg_col(df)
    cy = _num(df["career_year"]) if "career_year" in df.columns else pd.Series(np.nan, index=df.index)
    inj = _num(df["prev_injury_out_weeks"]) if "prev_injury_out_weeks" in df.columns else pd.Series(0.0, index=df.index)
    tch = _num(df["prev_backfield_touch_share"]) if "prev_backfield_touch_share" in df.columns else pd.Series(np.nan, index=df.index)
    new_qb = _bool(df["new_qb"]) if "new_qb" in df.columns else pd.Series(False, index=df.index)
    new_oc = _bool(df["new_oc"]) if "new_oc" in df.columns else pd.Series(False, index=df.index)
    new_hc = _bool(df["new_hc"]) if "new_hc" in df.columns else pd.Series(False, index=df.index)
    short = _bool(df["short_sample"]) if "short_sample" in df.columns else pd.Series(False, index=df.index)
    y23 = _bool(df["year_2_or_3"]) if "year_2_or_3" in df.columns else (cy.ge(2) & cy.le(3))
    vacated_t = _num(df["vacated_target_share"]) if "vacated_target_share" in df.columns else pd.Series(0.0, index=df.index)
    vacated_u = _num(df["vacated_touch_share"]) if "vacated_touch_share" in df.columns else pd.Series(0.0, index=df.index)
    pos = df["pos"].astype(str)
    role_change = new_qb | new_oc | new_hc | vacated_t.fillna(0).gt(0.10) | vacated_u.fillna(0).gt(0.10)
    out = pd.Series("other", index=df.index, dtype=object)

    def take(mask: pd.Series, label: str) -> None:
        out.loc[out.eq("other") & mask.fillna(False)] = label

    take(ppg.isna() | cy.le(1) | (cy.isna() & short), "rookie")
    take(pos.eq("WR") & (y23 | cy.between(2, 3)), "year2_3_wr")
    take(pos.eq("RB") & (tch.fillna(1).lt(0.35) | short), "contingent_rb")
    take(pos.eq("RB") & tch.notna() & tch.lt(0.55) & tch.ge(0.35), "rb_committee")
    take(ppg.notna() & inj.fillna(0).ge(4), "veteran_injury_return")
    take(ppg.notna() & role_change, "veteran_role_change")
    take(ppg.notna() & ~role_change & inj.fillna(0).lt(4) & ~short & cy.ge(3), "veteran_stable")
    take(pos.eq("TE") & ppg.notna(), "te_hierarchy")
    take(pos.eq("QB") & ppg.notna(), "qb_component")
    return out


def _predict_delta(sub: pd.DataFrame, model: dict) -> np.ndarray:
    feats = list(model.get("features") or [])
    if model.get("kind") != "ridge" or not feats:
        return np.zeros(len(sub))
    med = model.get("medians") or {}
    cols = []
    for f in feats:
        raw = sub[f] if f in sub.columns else pd.Series(np.nan, index=sub.index)
        cols.append(pd.to_numeric(raw, errors="coerce").fillna(float(med.get(f, 0.0))).to_numpy(dtype=float))
    x = np.column_stack(cols)
    w = np.asarray(model["w"], dtype=float)
    if x.shape[1] != len(w):
        return np.zeros(len(sub))
    mu = np.asarray(model["mu"], dtype=float)
    sd = np.asarray(model["sd"], dtype=float)
    z = (x - mu) / np.where(sd < 1e-8, 1.0, sd)
    return model["intercept"] + z @ w


def walkforward_residual(matrix: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    hist = matrix[matrix["pos"].isin(SKILL_POSITIONS)].copy()
    hist["season"] = _num(hist["season"])
    hist["ppg"] = _num(hist["ppg"])
    hist["games"] = _num(hist["games"])
    hist["season_ppr"] = hist["ppg"] * hist["games"]
    hist["cohort"] = assign_cohort(hist)
    rows = []
    for year in [y for y in BACKTEST_SEASONS if y in set(hist["season"].dropna().astype(int))]:
        hold = hist[hist["season"] == year].copy()
        train = hist[hist["season"] < year]
        if hold.empty or train.empty:
            continue
        pos_mean = {
            pos: float(prior_ppg_col(train)[train["pos"].eq(pos)].median())
            for pos in SKILL_POSITIONS
            if train["pos"].eq(pos).any()
        }
        hold["shrunk_prior_ppg"] = shrink_prior_ppg(hold, pos_mean)
        hold["pred_e_games"] = e_games_leave_one_year(hold, train)
        hold["delta_actual"] = hold["ppg"] - prior_ppg_col(hold)
        hold["delta_hat"] = 0.0
        train["delta_actual"] = train["ppg"] - prior_ppg_col(train)
        for cohort in COHORTS:
            tr = train[(train["cohort"] == cohort) & train["delta_actual"].notna()]
            ho = hold[hold["cohort"] == cohort]
            if ho.empty:
                continue
            if len(tr) < 80:
                continue
            model = _fit_ridge(tr, RESIDUAL_FEATURES, ycol="delta_actual")
            hold.loc[ho.index, "delta_hat"] = _predict_delta(ho, model)
        hold["pred_baseline_ppg"] = hold["shrunk_prior_ppg"]
        hold["pred_v3_ppg"] = hold["shrunk_prior_ppg"] + hold["delta_hat"]
        hold["pred_zero_ppg"] = prior_ppg_col(hold)
        hold["pred_baseline_points"] = hold["pred_baseline_ppg"] * hold["pred_e_games"]
        hold["pred_v3_points"] = hold["pred_v3_ppg"] * hold["pred_e_games"]
        hold["pred_zero_points"] = hold["pred_zero_ppg"] * hold["pred_e_games"]
        rows.append(hold)
    oos = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return oos, _cohort_metrics(oos)


def _mae(y: pd.Series, p: pd.Series) -> float | None:
    m = y.notna() & p.notna()
    if not m.any():
        return None
    return float((p[m] - y[m]).abs().mean())


def _spearman(y: pd.Series, p: pd.Series) -> float | None:
    m = y.notna() & p.notna()
    if m.sum() < 8:
        return None
    return float(pd.Series(p[m]).corr(pd.Series(y[m]), method="spearman"))


def _cohort_metrics(oos: pd.DataFrame) -> pd.DataFrame:
    if oos.empty:
        return pd.DataFrame()
    rows = []
    groups = [("ALL", oos)] + [(c, oos[oos["cohort"] == c]) for c in COHORTS]
    for name, sub in groups:
        if sub.empty:
            continue
        d_act = _num(sub.get("delta_actual"))
        d_hat = _num(sub.get("delta_hat"))
        zero = pd.Series(0.0, index=sub.index)
        rows.append(
            {
                "cohort": name,
                "n": int(d_act.notna().sum()),
                "residual_mae_v3": _mae(d_act, d_hat),
                "residual_mae_zero": _mae(d_act, zero),
                "ppg_mae_baseline": _mae(_num(sub["ppg"]), _num(sub["pred_baseline_ppg"])),
                "ppg_mae_v3": _mae(_num(sub["ppg"]), _num(sub["pred_v3_ppg"])),
                "ppg_mae_zero_change": _mae(_num(sub["ppg"]), _num(sub["pred_zero_ppg"])),
                "points_mae_baseline": _mae(_num(sub["season_ppr"]), _num(sub["pred_baseline_points"])),
                "points_mae_v3": _mae(_num(sub["season_ppr"]), _num(sub["pred_v3_points"])),
                "spearman_baseline": _spearman(_num(sub["season_ppr"]), _num(sub["pred_baseline_points"])),
                "beats_zero_residual": False,
                "beats_baseline_ppg": False,
                "beats_baseline_points": False,
                "apply_on_current_board": False,
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["beats_zero_residual"] = out["residual_mae_v3"].lt(out["residual_mae_zero"])
    out["beats_baseline_ppg"] = out["ppg_mae_v3"].lt(out["ppg_mae_baseline"])
    out["beats_baseline_points"] = out["points_mae_v3"].lt(out["points_mae_baseline"])
    out["apply_on_current_board"] = (
        out["beats_zero_residual"] & out["beats_baseline_ppg"] & out["beats_baseline_points"] & out["cohort"].ne("ALL")
    )
    return out


def apply_current_board(board: pd.DataFrame, hist: pd.DataFrame, gates: pd.DataFrame) -> pd.DataFrame:
    out = board[board["pos"].isin(SKILL_POSITIONS)].copy()
    if "prev_ppg" not in out.columns and "ppg_prior" in out.columns:
        out["prev_ppg"] = _num(out["ppg_prior"])
    if "prev_games" not in out.columns and "games_prior" in out.columns:
        out["prev_games"] = _num(out["games_prior"])
    pos_mean = {
        pos: float(prior_ppg_col(hist)[hist["pos"].eq(pos)].median())
        for pos in SKILL_POSITIONS
        if hist["pos"].eq(pos).any()
    }
    out["cohort"] = assign_cohort(out)
    out["shrunk_prior_ppg"] = shrink_prior_ppg(out, pos_mean)
    out["expected_games"] = e_games_pooled(out, hist)
    out["delta_hat"] = 0.0
    apply = set(gates.loc[gates["apply_on_current_board"], "cohort"]) if not gates.empty else set()
    if apply:
        hist = hist.copy()
        hist["cohort"] = assign_cohort(hist)
        hist["delta_actual"] = _num(hist.get("ppg")) - prior_ppg_col(hist)
        for cohort in apply:
            tr = hist[(hist["cohort"] == cohort) & hist["delta_actual"].notna()]
            ho = out[out["cohort"] == cohort]
            if ho.empty or len(tr) < 80:
                continue
            model = _fit_ridge(tr, RESIDUAL_FEATURES, ycol="delta_actual")
            out.loc[ho.index, "delta_hat"] = _predict_delta(ho, model)
    has_prior = out["shrunk_prior_ppg"].notna()
    out["expected_ppg_active"] = out["shrunk_prior_ppg"] + out["delta_hat"]
    # Rookies / no prior: do not invent quality. Leave NA and label the hole.
    out.loc[~has_prior, "expected_ppg_active"] = np.nan
    out["expected_season_ppr"] = out["expected_ppg_active"] * out["expected_games"]
    repl = replacement_ppg(hist, LEAGUE_TEAMS)
    out["starter_value"] = out["expected_season_ppr"] - out["pos"].map(lambda p: repl.get(p, 0.0) * 14.0)
    out["projection_method"] = np.where(
        ~has_prior,
        "no_prior_ppg",
        np.where(out["delta_hat"].abs().gt(1e-9), "prior_ppg_x_expected_games_plus_v3_residual", "prior_ppg_x_expected_games"),
    )
    out["model_version"] = MODEL_VERSION
    out["scoring_hash"] = scoring_hash()
    out["feature_snapshot_at"] = utc_now().isoformat()
    return out


def write_report(gates: pd.DataFrame, board: pd.DataFrame, oos: pd.DataFrame) -> Path:
    spec = scoring_spec()
    shash = scoring_hash(spec)
    all_row = gates[gates["cohort"] == "ALL"].iloc[0].to_dict() if not gates.empty and (gates["cohort"] == "ALL").any() else {}
    applied = gates[gates["apply_on_current_board"]]["cohort"].tolist() if not gates.empty else []
    base = board[board["projection_method"].astype(str).str.contains("prior_ppg", na=False)]
    top = base.sort_values("expected_season_ppr", ascending=False).head(12)
    starter = board.dropna(subset=["starter_value"]).sort_values("starter_value", ascending=False).head(12)
    lines = [
        "# Baseline projection board and V3 residual gates",
        "",
        f"*Generated {utc_now().strftime('%Y-%m-%d %H:%M UTC')} · `{MODEL_VERSION}` · scoring `{shash}`*",
        "",
        "**Production stays unchanged.** V2 remains a research failure. This board uses the",
        "only method that currently wins veteran MAE: shrunk prior PPG × expected games.",
        "",
        "## Baseline (shipped research board)",
        "",
        "`expected_ppg_active = shrunk prior PPG`",
        "`expected_games = existing e_games cell model`",
        "`expected_season_ppr = expected_ppg_active × expected_games`",
        "`projection_method = prior_ppg_x_expected_games`",
        "",
        f"Walk-forward ALL: baseline season-PPR MAE **{_fmt(all_row.get('points_mae_baseline'))}**,",
        f"Spearman **{_fmt(all_row.get('spearman_baseline'))}**.",
        f"Zero-change (raw prior × e_games) PPG MAE **{_fmt(all_row.get('ppg_mae_zero_change'))}**;",
        f"shrunk baseline PPG MAE **{_fmt(all_row.get('ppg_mae_baseline'))}**.",
        "",
        "## V3 residual gates (must beat ΔPPG = 0)",
        "",
        "| Cohort | n | Residual MAE V3 | Residual MAE 0 | PPG MAE base | PPG MAE V3 | Points MAE base | Points MAE V3 | Apply |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in gates.iterrows():
        lines.append(
            f"| {r['cohort']} | {r['n']} | {_fmt(r['residual_mae_v3'])} | {_fmt(r['residual_mae_zero'])} | "
            f"{_fmt(r['ppg_mae_baseline'])} | {_fmt(r['ppg_mae_v3'])} | {_fmt(r['points_mae_baseline'])} | "
            f"{_fmt(r['points_mae_v3'])} | {'yes' if r['apply_on_current_board'] else 'no'} |"
        )
    lines += [
        "",
        f"Cohorts allowed to adjust the current board: **{', '.join(applied) if applied else 'none'}**.",
        "A cohort applies only if it beats zero-change residual MAE *and* improves PPG MAE *and* season-PPR MAE.",
        "",
        "## 2026 baseline raw points (players with a prior)",
        "",
        "| Player | Pos | ADP | Method | E[PPG] | E[G] | E[PPR] |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for _, r in top.iterrows():
        lines.append(
            f"| {r.get('name')} | {r.get('pos')} | {_fmt(r.get('adp'), 1)} | {r.get('projection_method')} | "
            f"{_fmt(r.get('expected_ppg_active'))} | {_fmt(r.get('expected_games'))} | {_fmt(r.get('expected_season_ppr'), 1)} |"
        )
    lines += [
        "",
        "## 2026 starter value (research)",
        "",
        "| Player | Pos | ADP | Starter value | E[PPR] |",
        "|---|---|---:|---:|---:|",
    ]
    for _, r in starter.iterrows():
        lines.append(
            f"| {r.get('name')} | {r.get('pos')} | {_fmt(r.get('adp'), 1)} | {_fmt(r.get('starter_value'), 1)} | {_fmt(r.get('expected_season_ppr'), 1)} |"
        )
    lines += [
        "",
        "## What this is not",
        "",
        "- Not a DraftScore input.",
        "- Not a replacement for `ppr-engine pick`.",
        "- Championship MC: `reports/projection_championship.md` (do not mix into DraftScore).",
        "- Not true-route TPRR/YPRR. Those remain the next data bottleneck for WR/TE/rookie cohorts.",
        "",
        "## Next tests",
        "",
        "1. True routes on year-2/3 WR and TE only.",
        "2. Residual V3 only on role-change + injury-return if those gates ever flip.",
        "",
    ]
    path = REPORTS_DIR / "projection_baseline_and_v3.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def _fmt(v, d: int = 2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    try:
        return f"{float(v):.{d}f}"
    except (TypeError, ValueError):
        return "—"


def run_projection_baseline() -> dict:
    ensure_dirs()
    assert_locked_scoring(where="projection_baseline")
    matrix = load_table("feature_matrix")
    print("  walk-forward baseline + V3 residuals…")
    oos, gates = walkforward_residual(matrix)
    hist = matrix[matrix["season"].isin(SEASONS) & matrix["pos"].isin(SKILL_POSITIONS)].copy()
    board_path = OUTPUT_DIR / "board_2026.csv"
    if not board_path.exists():
        raise SystemExit("missing output/board_2026.csv — run apply-2026 first")
    board = pd.read_csv(board_path)
    scored = apply_current_board(board, hist, gates)
    keep = [
        c
        for c in [
            "player_id",
            "name",
            "team",
            "pos",
            "adp",
            "adp_pos_rank",
            "cohort",
            "shrunk_prior_ppg",
            "delta_hat",
            "expected_ppg_active",
            "expected_games",
            "expected_season_ppr",
            "starter_value",
            "projection_method",
            "p_model",
            "e_ppg",
            "live_status",
            "model_version",
            "scoring_hash",
            "feature_snapshot_at",
        ]
        if c in scored.columns
    ]
    main = scored[keep].sort_values("expected_season_ppr", ascending=False, na_position="last")
    artifacts = {
        "projection_baseline_board_CURRENT.csv": main,
        "projection_baseline_raw_points_CURRENT.csv": main.dropna(subset=["expected_season_ppr"]),
        "projection_v3_residual_metrics.csv": gates,
        "projection_v3_walkforward.csv": oos[
            [
                c
                for c in [
                    "season",
                    "player_id",
                    "pos",
                    "cohort",
                    "ppg",
                    "games",
                    "season_ppr",
                    "shrunk_prior_ppg",
                    "delta_actual",
                    "delta_hat",
                    "pred_baseline_ppg",
                    "pred_v3_ppg",
                    "pred_baseline_points",
                    "pred_v3_points",
                ]
                if c in oos.columns
            ]
        ]
        if not oos.empty
        else pd.DataFrame(),
    }
    for name, df in artifacts.items():
        p = OUTPUT_DIR / name
        df.to_csv(p, index=False)
        print(f"  wrote {p} ({len(df)} rows)")
    lineage = {
        "model_version": MODEL_VERSION,
        "scoring_hash": scoring_hash(),
        "scoring_spec": scoring_spec(),
        "production_untouched": True,
        "v2_promoted": False,
        "applied_residual_cohorts": gates.loc[gates["apply_on_current_board"], "cohort"].tolist() if not gates.empty else [],
        "generated_at": utc_now().isoformat(),
    }
    (OUTPUT_DIR / "projection_baseline_lineage.json").write_text(json.dumps(lineage, indent=2, default=str))
    report = write_report(gates, scored, oos)
    print(f"  wrote {report}")
    applied = lineage["applied_residual_cohorts"]
    print(f"  residual cohorts applied: {applied or 'none'}")
    return {"gates": gates, "applied": applied, "report": str(report)}
