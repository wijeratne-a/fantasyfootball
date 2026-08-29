"""Team volume simplex. Research-only. Does not write pick_dispatch or DraftScore."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ppr_engine.config import APPLY_SEASON, SKILL_POSITIONS
from ppr_engine.ingest import load_table
from ppr_engine.paths import OUTPUT_DIR, ensure_dirs
from ppr_engine.pbp_features import attach_rb_volume_shares
from ppr_engine.projection_v2 import attach_prior_volume, team_opportunity_budgets
from ppr_engine.scoring_spec import assert_locked_scoring, scoring_hash

MODEL_VERSION = "volume_simplex_2026.08.25_research"
REQUIRED_HASH = "dae0e05e986e5fe0"
RESIDUAL_ID = "__residual__"
EPS = 1e-12


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    x = np.asarray(logits, dtype=float)
    if x.size == 0:
        return x
    t = max(float(temperature), EPS)
    z = (x - np.nanmax(x)) / t
    z = np.where(np.isfinite(z), z, -1e9)
    e = np.exp(z)
    s = e.sum()
    if not np.isfinite(s) or s <= 0:
        return np.full(x.shape, 1.0 / x.size)
    return e / s


def project_simplex(masses: np.ndarray, residual: float | None = None) -> np.ndarray:
    """Nonnegative masses → simplex. residual=None keeps leftover as an extra bucket."""
    m = np.clip(np.asarray(masses, dtype=float), 0.0, None)
    m = np.where(np.isfinite(m), m, 0.0)
    if residual is None:
        hole = max(1.0 - float(m.sum()), 0.0)
        vec = np.append(m, hole)
    else:
        vec = np.append(m, max(float(residual), 0.0))
    tot = float(vec.sum())
    if tot <= 0:
        n = vec.size
        return np.full(n, 1.0 / n)
    return vec / tot


def reconcile_group(
    player_ids: list[str],
    masses: np.ndarray,
    *,
    mode: str = "residual",
    temperature: float = 1.0,
    extra_mass: np.ndarray | None = None,
) -> pd.DataFrame:
    """Allocate a team × opportunity group.

    residual: listed masses keep their raw weight; leftover goes to a residual bucket
    so a 0.66 ADP-board sum is not silently inflated to 1.0.
    listed_softmax: softmax(log(mass + extra)) over listed IDs only (forces Σ=1).
    """
    ids = [str(x) for x in player_ids]
    m = np.clip(np.asarray(masses, dtype=float), 0.0, None)
    m = np.where(np.isfinite(m), m, 0.0)
    extra = np.zeros_like(m) if extra_mass is None else np.clip(np.asarray(extra_mass, dtype=float), 0.0, None)
    extra = np.where(np.isfinite(extra), extra, 0.0)
    raw = m + extra
    raw_sum = float(raw.sum())
    if mode == "listed_softmax":
        logits = np.log(raw + EPS)
        shares = softmax(logits, temperature=temperature)
        residual_share = 0.0
        listed = shares
    else:
        simplex = project_simplex(raw, residual=None)
        listed = simplex[:-1]
        residual_share = float(simplex[-1])
    rows = [
        {
            "player_id": pid,
            "raw_mass": float(raw[i]),
            "reconciled_share": float(listed[i]),
            "is_residual": False,
        }
        for i, pid in enumerate(ids)
    ]
    rows.append(
        {
            "player_id": RESIDUAL_ID,
            "raw_mass": max(1.0 - raw_sum, 0.0) if mode != "listed_softmax" else 0.0,
            "reconciled_share": residual_share,
            "is_residual": True,
        }
    )
    out = pd.DataFrame(rows)
    out["mode"] = mode
    out["raw_listed_sum"] = raw_sum
    out["listed_reconciled_sum"] = float(listed.sum())
    return out


def _team_caps(hist: pd.DataFrame, *, prior_season: int) -> pd.DataFrame:
    h = hist.copy()
    h["season"] = pd.to_numeric(h.get("season"), errors="coerce")
    h = h[h["season"].eq(prior_season)]
    if h.empty:
        return pd.DataFrame(columns=["team", "team_dropbacks", "team_rb_carries", "implied_games"])
    games = np.where(prior_season >= 2021, 17.0, 16.0)
    g = h.groupby(h["team"].astype(str), dropna=False)
    agg: dict[str, tuple[str, str]] = {}
    if "team_dropbacks" in h.columns:
        agg["team_dropbacks"] = ("team_dropbacks", "median")
    if "sum_targets" in h.columns:
        agg["team_targets"] = ("sum_targets", "sum")
    caps = g.agg(**agg).reset_index() if agg else g.size().rename("n").reset_index()
    rb = h[h["pos"].astype(str).eq("RB")]
    if rb.empty:
        caps["team_rb_carries"] = np.nan
    else:
        rb_car = rb.groupby(rb["team"].astype(str), dropna=False)["sum_carries"].sum().rename("team_rb_carries")
        caps = caps.merge(rb_car, left_on="team", right_index=True, how="left")
    caps["implied_games"] = games
    caps["targets_per_game"] = pd.to_numeric(caps.get("team_targets"), errors="coerce") / games
    caps["rb_carries_per_game"] = pd.to_numeric(caps.get("team_rb_carries"), errors="coerce") / games
    return caps


def reconcile_board(
    board: pd.DataFrame,
    hist: pd.DataFrame,
    *,
    prior_season: int | None = None,
    mode: str = "residual",
) -> pd.DataFrame:
    season = int(prior_season if prior_season is not None else APPLY_SEASON - 1)
    b = attach_prior_volume(board[board["pos"].isin(SKILL_POSITIONS)].copy(), hist, prior_season=season)
    b = attach_rb_volume_shares(b)
    caps = _team_caps(hist, prior_season=season)
    rows = []
    for team, g in b.groupby(b["team"].astype(str)):
        cap = caps[caps["team"].astype(str).eq(str(team))]
        dropbacks = float(cap["team_dropbacks"].iloc[0]) if not cap.empty and "team_dropbacks" in cap.columns else np.nan
        rb_carries = (
            float(cap["team_rb_carries"].iloc[0])
            if not cap.empty and "team_rb_carries" in cap.columns
            else np.nan
        )
        ts_col = "target_share_prior" if "target_share_prior" in g.columns else (
            "prev_target_share" if "prev_target_share" in g.columns else None
        )
        ts = pd.to_numeric(g[ts_col], errors="coerce").fillna(0.0) if ts_col else pd.Series(0.0, index=g.index)
        ids = g["player_id"].astype(str)
        if "name" in g.columns:
            ids = ids.where(g["player_id"].notna(), g["name"].astype(str) + "_unmatched")
        rec_ts = reconcile_group(ids.tolist(), ts.to_numpy(), mode=mode)
        rec_ts["kind"] = "target"
        rec_ts["team"] = team
        rec_ts["team_play_cap"] = dropbacks
        rows.append(rec_ts)
        rb = g[g["pos"].astype(str).eq("RB")]
        if rb.empty:
            continue
        cs_col = "prev_rb_carry_share" if "prev_rb_carry_share" in rb.columns else "rb_carry_share"
        cs = pd.to_numeric(rb[cs_col], errors="coerce").fillna(0.0) if cs_col in rb.columns else pd.Series(0.0, index=rb.index)
        rb_ids = rb["player_id"].astype(str)
        if "name" in rb.columns:
            rb_ids = rb_ids.where(rb["player_id"].notna(), rb["name"].astype(str) + "_unmatched")
        rec_cs = reconcile_group(rb_ids.tolist(), cs.to_numpy(), mode=mode)
        rec_cs["kind"] = "rb_carry"
        rec_cs["team"] = team
        rec_cs["team_play_cap"] = rb_carries
        rows.append(rec_cs)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    out["model_version"] = MODEL_VERSION
    out["scoring_hash"] = scoring_hash()
    out["feature_snapshot_at"] = utc_now().isoformat()
    return out


def leakage_table(reconciled: pd.DataFrame) -> pd.DataFrame:
    if reconciled.empty:
        return pd.DataFrame()
    rows = []
    for (team, kind, mode), g in reconciled.groupby(["team", "kind", "mode"], dropna=False):
        listed = g[~g["is_residual"]]
        resid = g[g["is_residual"]]
        raw = float(listed["raw_listed_sum"].iloc[0]) if not listed.empty else np.nan
        rec = float(listed["listed_reconciled_sum"].iloc[0]) if not listed.empty else np.nan
        rows.append(
            {
                "team": team,
                "kind": kind,
                "mode": mode,
                "raw_listed_sum": raw,
                "raw_leakage": float(1.0 - raw) if raw == raw else np.nan,
                "listed_reconciled_sum": rec,
                "residual_share": float(resid["reconciled_share"].sum()) if not resid.empty else 0.0,
                "abs_sum_minus_one": abs(float(g["reconciled_share"].sum()) - 1.0),
            }
        )
    return pd.DataFrame(rows).sort_values(["kind", "raw_listed_sum"])


def rb_carry_coverage_gap(board: pd.DataFrame, hist: pd.DataFrame, *, prior_season: int | None = None) -> pd.DataFrame:
    """Why ~20% of last-year team RB carries are not on the ADP board. Do not fabricate."""
    season = int(prior_season if prior_season is not None else APPLY_SEASON - 1)
    h = hist.copy()
    h["season"] = pd.to_numeric(h.get("season"), errors="coerce")
    h = attach_rb_volume_shares(h[h["season"].eq(season)])
    h_rb = h[h["pos"].astype(str).eq("RB")].copy()
    h_rb["player_id"] = h_rb["player_id"].astype(str)
    h_rb["car"] = pd.to_numeric(h_rb.get("sum_carries"), errors="coerce").fillna(0)
    b = board[board["pos"].astype(str).eq("RB")].copy()
    b = attach_prior_volume(b, hist, prior_season=season)
    b["player_id"] = b["player_id"].astype(str)
    on_ids = set(b.loc[~b["player_id"].isin(["nan", "None", ""]), "player_id"])
    off = h_rb[~h_rb["player_id"].isin(on_ids)].copy()
    total = float(h_rb["car"].sum())
    gap = float(off["car"].sum())

    def _cohort(r) -> str:
        car = float(r["car"] or 0)
        gp = pd.to_numeric(pd.Series([r.get("games")]), errors="coerce").iloc[0]
        cy = pd.to_numeric(pd.Series([r.get("career_year")]), errors="coerce").iloc[0]
        if pd.notna(cy) and float(cy) <= 1:
            return "rookie_prior_year_not_on_board"
        if pd.notna(gp) and float(gp) < 4:
            return "short_sample_not_on_board"
        if car < 20:
            return "depth_low_volume"
        if car < 80:
            return "committee_or_backup"
        return "featured_not_on_adp_board"

    off["gap_cohort"] = off.apply(_cohort, axis=1)
    g = off.groupby("gap_cohort", dropna=False).agg(count=("player_id", "size"), carries=("car", "sum")).reset_index()
    g["pct_of_gap"] = g["carries"] / gap if gap else np.nan
    g["pct_of_prior_year_rb_carries"] = g["carries"] / total if total else np.nan
    g["gap_carries_total"] = gap
    g["prior_year_rb_carries_total"] = total
    g["note"] = "Off-board prior-year RB carries. Residual bucket, not a fabricated share."
    return g.sort_values("carries", ascending=False)


def run_volume_simplex() -> dict:
    ensure_dirs()
    h = assert_locked_scoring(where="volume_simplex")
    matrix = load_table("feature_matrix")
    board_path = OUTPUT_DIR / "board_2026.csv"
    if not board_path.exists():
        raise SystemExit("missing output/board_2026.csv — run apply-2026 first")
    board = pd.read_csv(board_path)
    hist = matrix[matrix["pos"].isin(SKILL_POSITIONS)].copy()
    budgets = team_opportunity_budgets(board, hist=hist)
    rec_residual = reconcile_board(board, hist, mode="residual")
    rec_force = reconcile_board(board, hist, mode="listed_softmax")
    rec = pd.concat([rec_residual, rec_force], ignore_index=True)
    leak = leakage_table(rec)
    budgets.to_csv(OUTPUT_DIR / "projection_v2_team_opportunity_budgets_CURRENT.csv", index=False)
    rec.to_csv(OUTPUT_DIR / "volume_simplex_CURRENT.csv", index=False)
    leak.to_csv(OUTPUT_DIR / "volume_simplex_team_CURRENT.csv", index=False)
    gap = rb_carry_coverage_gap(board, hist)
    gap.to_csv(OUTPUT_DIR / "rb_carry_coverage_gap.csv", index=False)
    ts = leak[(leak["kind"] == "target") & (leak["mode"] == "residual")]
    cs = leak[(leak["kind"] == "rb_carry") & (leak["mode"] == "residual")]
    mean_ts = float(ts["raw_listed_sum"].mean()) if not ts.empty else float("nan")
    mean_cs = float(cs["raw_listed_sum"].mean()) if not cs.empty else float("nan")
    mean_abs = float(leak["abs_sum_minus_one"].mean()) if not leak.empty else float("nan")
    n_missing_rb = int(budgets["rb_touch_column_missing"].sum()) if "rb_touch_column_missing" in budgets.columns else -1
    print(
        f"  volume simplex {MODEL_VERSION}: target listed mean Σ={mean_ts:.4f} "
        f"(leak {1.0 - mean_ts:.2%}); RB carry listed mean Σ={mean_cs:.4f}; "
        f"reconciled |Σ-1| mean={mean_abs:.4f}; RB-zero teams={n_missing_rb}"
    )
    print("  research-only — not wired into pick_dispatch / DraftScore")
    return {
        "model_version": MODEL_VERSION,
        "scoring_hash": h,
        "mean_listed_target_share": mean_ts,
        "mean_listed_rb_carry_share": mean_cs,
        "mean_abs_sum_minus_one": mean_abs,
        "n_teams_rb_column_missing": n_missing_rb,
    }
