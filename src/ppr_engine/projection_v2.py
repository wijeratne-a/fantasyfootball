"""Projection V2 — research-only expected-PPR layer. Does not change production."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ppr_engine.availability import e_games_leave_one_year, e_games_pooled
from ppr_engine.config import (
    APPLY_SEASON,
    BACKTEST_SEASONS,
    LEAGUE_TEAMS,
    MIN_GAMES,
    SEASONS,
    SKILL_POSITIONS,
)
from ppr_engine.names import norm_name
from ppr_engine.pbp_features import attach_rb_volume_shares
from ppr_engine.draft_sim import snake_slots
from ppr_engine.ingest import load_table
from ppr_engine.lineup_ev import replacement_ppg
from ppr_engine.live_status import OVERRIDE_PATH, load_overrides
from ppr_engine.paths import DATA_DIR, OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.points import (
    EP_FEATURES,
    _fit_ridge,
    e_ppg_leave_one_year,
    fit_e_ppg,
    predict_e_ppg,
)
from ppr_engine.scoring_spec import assert_locked_scoring, scoring_hash, scoring_spec

MODEL_VERSION = "projection_v2_2026.08.22_research"
# Route columns are snap-derived proxies. Do not treat as charted routes.
V2_FEATURES: dict[str, list[str]] = {
    "QB": EP_FEATURES["QB"]
    + [
        "prev_injury_out_weeks",
        "short_sample",
        "new_hc",
        "new_oc",
        "new_qb",
        "career_year",
    ],
    "RB": EP_FEATURES["RB"]
    + [
        "prev_injury_out_weeks",
        "short_sample",
        "new_hc",
        "vacated_touch_share",
        "ol_upgrade_proxy",
    ],
    "WR": EP_FEATURES["WR"]
    + [
        "prev_injury_out_weeks",
        "short_sample",
        "new_qb",
        "new_oc",
        "vacated_target_share",
        "thin_wr_room",
    ],
    "TE": EP_FEATURES["TE"]
    + [
        "prev_injury_out_weeks",
        "short_sample",
        "new_oc",
        "vacated_target_share",
        "thin_wr_room",
    ],
}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _num(s, default=np.nan) -> pd.Series:
    return pd.to_numeric(s, errors="coerce") if s is not None else pd.Series(dtype=float)


def _season_ppr(df: pd.DataFrame) -> pd.Series:
    if "season_ppr" in df.columns:
        out = _num(df["season_ppr"])
        if out.notna().any():
            return out
    ppg = _num(df["ppg"]) if "ppg" in df.columns else pd.Series(np.nan, index=df.index)
    games = _num(df["games"]) if "games" in df.columns else pd.Series(np.nan, index=df.index)
    return ppg * games


def _eligible(df: pd.DataFrame) -> pd.Series:
    g = _num(df["games"]) if "games" in df.columns else pd.Series(MIN_GAMES, index=df.index)
    return g.ge(MIN_GAMES)


def _features_for(pos: str) -> list[str]:
    return list(dict.fromkeys(V2_FEATURES.get(pos, EP_FEATURES.get(pos, []))))


def fit_v2_ppg(train: pd.DataFrame) -> dict[str, dict]:
    models = {}
    for pos in SKILL_POSITIONS:
        sub = train[train["pos"] == pos]
        models[pos] = _fit_ridge(sub, _features_for(pos), ycol="ppg")
    return models


def _ensure_model_features(df: pd.DataFrame, models: dict[str, dict]) -> pd.DataFrame:
    """Missing trained columns stay NA so `_design` fills train medians — not intercept-only."""
    out = df.copy()
    for m in models.values():
        for f in m.get("features") or []:
            if f not in out.columns:
                out[f] = np.nan
    return out


def _predict_ridge_aligned(sub: pd.DataFrame, model: dict) -> np.ndarray:
    """Predict without dropping constant-after-fill columns (board often lacks some prev_*)."""
    if model.get("kind") != "ridge":
        return np.full(len(sub), float(model.get("mean", 12.0)))
    feats = list(model.get("features") or [])
    if not feats:
        return np.full(len(sub), float(model.get("intercept", 12.0)))
    med = model.get("medians") or {}
    cols = []
    for f in feats:
        raw = sub[f] if f in sub.columns else pd.Series(np.nan, index=sub.index)
        x = pd.to_numeric(raw, errors="coerce").fillna(float(med.get(f, 0.0)))
        cols.append(x.to_numpy(dtype=float))
    x = np.column_stack(cols)
    mu = np.asarray(model["mu"], dtype=float)
    sd = np.asarray(model["sd"], dtype=float)
    w = np.asarray(model["w"], dtype=float)
    if x.shape[1] != len(w):
        return np.full(len(sub), float(model.get("intercept", 12.0)))
    z = (x - mu) / np.where(sd < 1e-8, 1.0, sd)
    return model["intercept"] + z @ w


def predict_v2_ppg(df: pd.DataFrame, models: dict[str, dict]) -> pd.Series:
    ready = _ensure_model_features(df, models)
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for pos in SKILL_POSITIONS:
        mask = ready["pos"] == pos
        if not mask.any() or pos not in models:
            continue
        out.loc[mask] = np.clip(_predict_ridge_aligned(ready.loc[mask], models[pos]), 0.0, 45.0)
    return out


def _adp_lookup(train: pd.DataFrame) -> dict:
    y = _season_ppr(train)
    rank = _num(train["adp_pos_rank"]) if "adp_pos_rank" in train.columns else pd.Series(np.nan, index=train.index)
    tmp = train.assign(_y=y, _r=rank.round())
    tmp = tmp[tmp["_y"].notna() & tmp["_r"].notna()]
    by_rank = tmp.groupby(["pos", "_r"])["_y"].mean().to_dict()
    by_pos = tmp.groupby("pos")["_y"].mean().to_dict()
    return {"rank": by_rank, "pos": by_pos}


def _predict_adp(df: pd.DataFrame, lookup: dict) -> pd.Series:
    rank = _num(df["adp_pos_rank"]) if "adp_pos_rank" in df.columns else pd.Series(np.nan, index=df.index)
    out = []
    for i, pos, r in zip(df.index, df["pos"].astype(str), rank):
        key = (pos, float(round(r)) if pd.notna(r) else None)
        if key[1] is not None and (pos, key[1]) in lookup["rank"]:
            out.append(lookup["rank"][(pos, key[1])])
        else:
            out.append(lookup["pos"].get(pos, np.nan))
    return pd.Series(out, index=df.index, dtype=float)


def _pos_mean_lookup(train: pd.DataFrame) -> dict:
    y = _season_ppr(train)
    cy = _num(train["career_year"]) if "career_year" in train.columns else pd.Series(np.nan, index=train.index)
    tmp = train.assign(_y=y, _cy=cy)
    by_pos = tmp.groupby("pos")["_y"].mean().to_dict()
    tmp["_bin"] = pd.cut(tmp["_cy"], bins=[-1, 1, 3, 7, 99], labels=["0-1", "2-3", "4-7", "8+"])
    by_age = tmp.groupby(["pos", "_bin"], observed=False)["_y"].mean().to_dict()
    return {"pos": by_pos, "age": by_age}


def _predict_pos_mean(df: pd.DataFrame, lookup: dict, *, age: bool) -> pd.Series:
    cy = _num(df.get("career_year"))
    bins = pd.cut(cy, bins=[-1, 1, 3, 7, 99], labels=["0-1", "2-3", "4-7", "8+"])
    out = []
    for pos, b in zip(df["pos"].astype(str), bins):
        if age and (pos, b) in lookup["age"] and pd.notna(lookup["age"][(pos, b)]):
            out.append(lookup["age"][(pos, b)])
        else:
            out.append(lookup["pos"].get(pos, np.nan))
    return pd.Series(out, index=df.index, dtype=float)


def _metrics(y: pd.Series, pred: pd.Series) -> dict:
    m = y.notna() & pred.notna()
    if not m.any():
        return {"n": 0, "mae": None, "rmse": None, "bias": None, "spearman": None}
    err = pred[m] - y[m]
    spear = None
    if m.sum() >= 8:
        spear = float(pd.Series(pred[m]).corr(pd.Series(y[m]), method="spearman"))
    return {
        "n": int(m.sum()),
        "mae": float(err.abs().mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "bias": float(err.mean()),
        "spearman": spear,
    }


def _coverage(y: pd.Series, lo: pd.Series, hi: pd.Series) -> float | None:
    m = y.notna() & lo.notna() & hi.notna()
    if not m.any():
        return None
    return float(((y[m] >= lo[m]) & (y[m] <= hi[m])).mean())


def walkforward(matrix: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Leave-one-year-out player forecasts. No current-season contemporaneous features."""
    hist = matrix[matrix["pos"].isin(SKILL_POSITIONS)].copy()
    hist["season"] = _num(hist["season"])
    hist["season_ppr"] = _season_ppr(hist)
    if "adp_pos_rank" not in hist.columns or hist["adp_pos_rank"].isna().all():
        from ppr_engine.market import adp_pos_rank

        hist["adp_pos_rank"] = adp_pos_rank(hist)
    rows = []
    residual = {p: [] for p in SKILL_POSITIONS}
    games_resid = {p: [] for p in SKILL_POSITIONS}
    years = [y for y in BACKTEST_SEASONS if y in set(hist["season"].dropna().astype(int))]
    for year in years:
        hold = hist[hist["season"] == year].copy()
        train = hist[hist["season"] < year]
        if hold.empty or train.empty:
            continue
        train_el = train[_eligible(train)]
        if train_el.empty:
            continue
        v2_models = fit_v2_ppg(train_el)
        prod_models = fit_e_ppg(train_el)
        hold["pred_v2_ppg"] = predict_v2_ppg(hold, v2_models)
        hold["pred_prod_ppg"] = predict_e_ppg(hold, prod_models)
        hold["pred_e_games"] = e_games_leave_one_year(hold, train)
        hold["pred_v2_points"] = hold["pred_v2_ppg"] * hold["pred_e_games"]
        hold["pred_prod_points"] = hold["pred_prod_ppg"] * hold["pred_e_games"]
        prev_ppg = _num(hold.get("prev_ppg"))
        prev_games = _num(hold.get("prev_games"))
        hold["pred_prior_ppg"] = prev_ppg
        hold["pred_prior_points"] = prev_ppg * prev_games
        hold["pred_prior_x_egames"] = prev_ppg * hold["pred_e_games"]
        pos_lu = _pos_mean_lookup(train)
        hold["pred_pos_mean"] = _predict_pos_mean(hold, pos_lu, age=False)
        hold["pred_age_mean"] = _predict_pos_mean(hold, pos_lu, age=True)
        hold["pred_adp_points"] = _predict_adp(hold, _adp_lookup(train))
        actual_ppg = _num(hold.get("ppg"))
        actual_games = _num(hold.get("games"))
        for pos in SKILL_POSITIONS:
            m = hold["pos"].eq(pos) & hold["pred_v2_points"].notna() & hold["season_ppr"].notna()
            residual[pos].extend((hold.loc[m, "season_ppr"] - hold.loc[m, "pred_v2_points"]).tolist())
            gm = hold["pos"].eq(pos) & hold["pred_e_games"].notna() & actual_games.notna()
            games_resid[pos].extend((actual_games[gm] - hold.loc[gm, "pred_e_games"]).tolist())
        want = [
            "season",
            "player_id",
            "player_name",
            "pos",
            "team",
            "adp",
            "adp_pos_rank",
            "season_ppr",
            "ppg",
            "games",
            "pred_v2_ppg",
            "pred_prod_ppg",
            "pred_e_games",
            "pred_v2_points",
            "pred_prod_points",
            "pred_prior_ppg",
            "pred_prior_points",
            "pred_prior_x_egames",
            "pred_pos_mean",
            "pred_age_mean",
            "pred_adp_points",
            "new_hc",
            "new_qb",
            "year_2_or_3",
            "short_sample",
        ]
        keep = hold[[c for c in want if c in hold.columns]].copy()
        if "player_name" in keep.columns:
            keep = keep.rename(columns={"player_name": "player"})
        rows.append(keep)
    oos = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    quant = {}
    gsd = {}
    for pos in SKILL_POSITIONS:
        r = np.asarray(residual[pos], dtype=float)
        r = r[np.isfinite(r)]
        quant[pos] = {
            q: float(np.quantile(r, q / 100.0)) if len(r) else 0.0 for q in (10, 25, 50, 75, 90)
        }
        gr = np.asarray(games_resid[pos], dtype=float)
        gr = gr[np.isfinite(gr)]
        gsd[pos] = float(np.std(gr)) if len(gr) > 8 else 3.0
    metric_rows = []
    models = {
        "v2": "pred_v2_points",
        "prod_e_ppg": "pred_prod_points",
        "prior_points": "pred_prior_points",
        "prior_x_egames": "pred_prior_x_egames",
        "pos_mean": "pred_pos_mean",
        "age_mean": "pred_age_mean",
        "adp_empirical": "pred_adp_points",
    }
    for name, col in models.items():
        if oos.empty or col not in oos.columns:
            continue
        for pos in ["ALL", *SKILL_POSITIONS]:
            sub = oos if pos == "ALL" else oos[oos["pos"] == pos]
            met = _metrics(_num(sub["season_ppr"]), _num(sub[col]))
            ppg_mae = None
            games_mae = None
            if name == "v2" and "ppg" in sub.columns:
                ppg_mae = _metrics(_num(sub["ppg"]), _num(sub["pred_v2_ppg"])).get("mae")
                games_mae = _metrics(_num(sub["games"]), _num(sub["pred_e_games"])).get("mae")
            elif name == "prod_e_ppg":
                ppg_mae = _metrics(_num(sub["ppg"]), _num(sub["pred_prod_ppg"])).get("mae")
                games_mae = _metrics(_num(sub["games"]), _num(sub["pred_e_games"])).get("mae")
            metric_rows.append(
                {
                    "model": name,
                    "pos": pos,
                    "n": met["n"],
                    "season_ppr_mae": met["mae"],
                    "season_ppr_rmse": met["rmse"],
                    "bias": met["bias"],
                    "spearman": met["spearman"],
                    "ppg_mae": ppg_mae,
                    "games_mae": games_mae,
                }
            )
    metrics = pd.DataFrame(metric_rows)
    extras = {"quantiles": quant, "games_sd": gsd}
    return oos, metrics, extras


def _intervals(ppg: pd.Series, games: pd.Series, pos: pd.Series, quant: dict) -> pd.DataFrame:
    base = _num(ppg) * _num(games)
    out = pd.DataFrame(index=ppg.index)
    for q in (10, 25, 50, 75, 90):
        adj = pos.map(lambda p: quant.get(str(p), {}).get(q, 0.0))
        out[f"p{q}_season_ppr"] = (base + adj).clip(lower=0.0)
    return out


def _p_active(games: pd.Series, pos: pd.Series, gsd: dict) -> pd.DataFrame:
    from math import erf, sqrt

    out = pd.DataFrame(index=games.index)
    mu = _num(games)
    for k, col in ((8, "p_active_8_plus"), (12, "p_active_12_plus"), (15, "p_active_15_plus")):
        vals = []
        for m, p in zip(mu, pos.astype(str)):
            sd = max(float(gsd.get(p, 3.0)), 0.75)
            if not np.isfinite(m):
                vals.append(np.nan)
                continue
            z = (k - 0.5 - float(m)) / sd
            vals.append(0.5 * (1.0 - erf(z / sqrt(2.0))))
        out[col] = vals
    return out


def _elite_cutoff(train: pd.DataFrame) -> dict[str, float]:
    from ppr_engine.config import ELITE_N

    y = _season_ppr(train)
    cut = {}
    for pos in SKILL_POSITIONS:
        sub = y[train["pos"].eq(pos) & _eligible(train)].dropna().sort_values(ascending=False)
        k = int(ELITE_N.get(pos, 12))
        cut[pos] = float(sub.iloc[min(k - 1, len(sub) - 1)]) if len(sub) else np.nan
    return cut


def _p_elite_v2(points: pd.Series, pos: pd.Series, cutoff: dict, quant: dict) -> pd.Series:
    from math import erf, sqrt

    vals = []
    for pt, p in zip(_num(points), pos.astype(str)):
        c = cutoff.get(p)
        if not np.isfinite(pt) or c is None or not np.isfinite(c):
            vals.append(np.nan)
            continue
        q10 = float(quant.get(p, {}).get(10, -40))
        q90 = float(quant.get(p, {}).get(90, 40))
        sd = max((q90 - q10) / 2.56, 8.0)
        z = (c - float(pt)) / sd
        vals.append(0.5 * (1.0 - erf(z / sqrt(2.0))))
    return pd.Series(vals, index=points.index, dtype=float)


def feature_importance(models: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for pos, m in models.items():
        if m.get("kind") != "ridge":
            continue
        w = np.asarray(m["w"], dtype=float)
        feats = m.get("features") or []
        for f, wi in zip(feats, w):
            rows.append({"pos": pos, "feature": f, "weight": float(wi), "abs_weight": abs(float(wi))})
    return pd.DataFrame(rows).sort_values(["pos", "abs_weight"], ascending=[True, False])


def _first_num(df: pd.DataFrame, names: tuple[str, ...]) -> pd.Series:
    """First present numeric column. Missing columns stay all-NaN, never a silent 0."""
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for name in names:
        if name not in df.columns:
            continue
        s = _num(df[name])
        out = out.where(out.notna(), s)
    return out


def attach_prior_volume(board: pd.DataFrame, hist: pd.DataFrame, *, prior_season: int | None = None) -> pd.DataFrame:
    """Join N-1 usage onto a slim 2026 board. apply_2026 drops several prev_* volume cols."""
    out = board.copy()
    if hist is None or hist.empty or "player_id" not in out.columns:
        return out
    season = int(prior_season if prior_season is not None else APPLY_SEASON - 1)
    h = hist.copy()
    h["season"] = pd.to_numeric(h.get("season"), errors="coerce")
    h = h[h["season"].eq(season)]
    if h.empty:
        return out
    h = attach_rb_volume_shares(h)
    keep = [
        c
        for c in [
            "player_id",
            "target_share",
            "backfield_touch_share",
            "rb_carry_share",
            "rb_target_share",
            "sum_carries",
            "sum_targets",
            "team",
        ]
        if c in h.columns
    ]
    if "player_id" not in keep:
        return out
    prior = h[keep].drop_duplicates("player_id", keep="first").rename(
        columns={c: f"hist_{c}" for c in keep if c != "player_id"}
    )
    out["player_id"] = out["player_id"].astype(str)
    prior["player_id"] = prior["player_id"].astype(str)
    out = out.merge(prior, on="player_id", how="left")
    # Injured / missed N-1: ADP names with no player_id still may have an earlier NFL season.
    if "name" in out.columns and "pos" in out.columns:
        need = pd.Series(True, index=out.index)
        if "hist_sum_carries" in out.columns:
            need = out["hist_sum_carries"].isna()
        elif "hist_target_share" in out.columns:
            need = out["hist_target_share"].isna()
        if need.any():
            h2 = hist.copy()
            h2["season"] = pd.to_numeric(h2.get("season"), errors="coerce")
            h2 = h2[h2["season"].le(season)]
            name_col = "player_name" if "player_name" in h2.columns else ("name" if "name" in h2.columns else None)
            if name_col and not h2.empty:
                h2["name_norm"] = h2[name_col].map(norm_name)
                h2 = attach_rb_volume_shares(h2)
                h2 = h2.sort_values("season").drop_duplicates(["name_norm", "pos"], keep="last")
                keep2 = [c for c in keep if c in h2.columns]
                extra_cols = keep2 + ["name_norm"]
                if "pos" in h2.columns:
                    extra_cols = extra_cols + ["pos"]
                extra = h2[extra_cols].rename(
                    columns={c: f"hist_{c}" for c in keep2 if c != "player_id"}
                )
                extra = extra.rename(columns={"player_id": "hist_player_id_namejoin"})
                out["_name_norm"] = out["name"].map(norm_name)
                dup_keys = [c for c in ["name_norm", "pos"] if c in extra.columns]
                extra = extra.drop_duplicates(dup_keys, keep="last") if dup_keys else extra
                tmp = out.loc[need, ["_name_norm", "pos"]].reset_index()
                hit = tmp.merge(
                    extra,
                    left_on=["_name_norm", "pos"],
                    right_on=["name_norm", "pos"],
                    how="left",
                ).set_index("index")
                for c in hit.columns:
                    if c in {"_name_norm", "name_norm", "pos", "hist_player_id_namejoin"}:
                        continue
                    if c not in out.columns:
                        out[c] = pd.Series(pd.NA, index=out.index, dtype=object)
                    cur = out.loc[hit.index, c]
                    incoming = hit[c]
                    out.loc[hit.index, c] = cur.where(cur.notna(), incoming)
                if "hist_player_id_namejoin" in hit.columns:
                    if "hist_player_id_namejoin" not in out.columns:
                        out["hist_player_id_namejoin"] = pd.Series(pd.NA, index=out.index, dtype=object)
                    cur = out.loc[hit.index, "hist_player_id_namejoin"]
                    out.loc[hit.index, "hist_player_id_namejoin"] = cur.where(
                        cur.notna(), hit["hist_player_id_namejoin"]
                    )
                    pid = out["player_id"].astype(str)
                    bad = pid.isin(["nan", "None", ""]) | out["player_id"].isna()
                    out.loc[bad, "player_id"] = out.loc[bad, "hist_player_id_namejoin"]
                out = out.drop(columns=["_name_norm"], errors="ignore")
    aliases = {
        "target_share_prior": ("hist_target_share",),
        "prev_target_share": ("hist_target_share",),
        "prev_backfield_touch_share": ("hist_backfield_touch_share",),
        "prev_rb_carry_share": ("hist_rb_carry_share",),
        "prev_rb_target_share": ("hist_rb_target_share",),
        "prev_sum_carries": ("hist_sum_carries",),
        "prev_sum_targets": ("hist_sum_targets",),
    }
    for dest, srcs in aliases.items():
        src_val = None
        for src in srcs:
            if src in out.columns:
                src_val = _num(out[src])
                break
        if src_val is None:
            continue
        if dest not in out.columns:
            out[dest] = src_val
        else:
            dest_s = _num(out[dest])
            out[dest] = dest_s.where(dest_s.notna(), src_val)
    return out


def team_opportunity_budgets(
    board: pd.DataFrame,
    hist: pd.DataFrame | None = None,
    *,
    prior_season: int | None = None,
) -> pd.DataFrame:
    """Reconcile implied team targets / RB carries. Proxies only — not true routes.

    Does not fill missing shares with 0. RB carry share is RB carries / team RB
    carries on the joined prior-season roster, not backfield_touch_share.
    """
    b = board[board["pos"].isin(SKILL_POSITIONS)].copy()
    if hist is not None and not hist.empty:
        b = attach_prior_volume(b, hist, prior_season=prior_season)
        h = hist.copy()
        h["season"] = pd.to_numeric(h.get("season"), errors="coerce")
        season = int(prior_season if prior_season is not None else APPLY_SEASON - 1)
        h = attach_rb_volume_shares(h[h["season"].eq(season)])
    else:
        h = pd.DataFrame()
        b = attach_rb_volume_shares(b)
    ts = _first_num(b, ("target_share_prior", "prev_target_share", "target_share"))
    bf = _first_num(b, ("prev_backfield_touch_share", "backfield_touch_share"))
    rb_cs = _first_num(b, ("prev_rb_carry_share", "rb_carry_share"))
    rows = []
    for team, g in b.groupby(b["team"].astype(str)):
        rb = g[g["pos"].eq("RB")]
        ts_g = ts.reindex(g.index)
        tgt = float(ts_g.fillna(0).sum())
        n_ts = int(ts_g.notna().sum())
        bf_rb = bf.reindex(rb.index)
        cs_rb = rb_cs.reindex(rb.index)
        n_bf = int(bf_rb.notna().sum())
        n_cs = int(cs_rb.notna().sum())
        if h.empty or "pos" not in h.columns or "team" not in h.columns:
            hist_rb = pd.DataFrame()
        else:
            hist_rb = h[(h["pos"].astype(str).eq("RB")) & (h["team"].astype(str).eq(str(team)))]
        team_rb_carries = (
            float(pd.to_numeric(hist_rb["sum_carries"], errors="coerce").sum())
            if not hist_rb.empty and "sum_carries" in hist_rb.columns
            else np.nan
        )
        car_col = "prev_sum_carries" if "prev_sum_carries" in rb.columns else (
            "sum_carries" if "sum_carries" in rb.columns else None
        )
        board_rb_carries = float(pd.to_numeric(rb[car_col], errors="coerce").sum()) if car_col else np.nan
        coverage = (
            board_rb_carries / team_rb_carries
            if team_rb_carries and np.isfinite(team_rb_carries) and team_rb_carries > 0
            else np.nan
        )
        rows.append(
            {
                "team": team,
                "n_skill": int(len(g)),
                "n_rb": int(len(rb)),
                "n_with_target_share": n_ts,
                "n_rb_with_backfield_share": n_bf,
                "n_rb_with_carry_share": n_cs,
                "implied_target_share_sum": tgt,
                "target_share_leakage": float(1.0 - tgt) if n_ts else np.nan,
                "implied_rb_touch_share_sum": float(bf_rb.sum()) if n_bf else np.nan,
                "implied_rb_carry_share_sum": float(cs_rb.sum()) if n_cs else np.nan,
                "board_rb_carry_coverage": float(coverage) if coverage == coverage else np.nan,
                "target_share_overallocated": bool(n_ts and tgt > 1.15),
                "rb_touch_overallocated": bool(n_bf and float(bf_rb.sum()) > 1.15),
                "rb_carry_overallocated": bool(n_cs and float(cs_rb.sum()) > 1.15),
                "rb_touch_column_missing": bool(len(rb) > 0 and n_bf == 0 and n_cs == 0),
                "note": (
                    "Prior-year shares on the ADP board; not a current-season volume forecast. "
                    "implied_rb_carry_share_sum is RB carries / team RB carries among boarded RBs. "
                    "implied_rb_touch_share_sum is backfield_touch_share (carries+targets)/(rushes+targets)."
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("implied_target_share_sum", ascending=False)


def live_availability_table() -> pd.DataFrame:
    ov = load_overrides()
    if ov is None or ov.empty:
        return pd.DataFrame()
    cur = ov[pd.to_numeric(ov.get("season"), errors="coerce") == APPLY_SEASON].copy()
    cur["layer"] = "annotation_only"
    cur["production_use"] = False
    cur["reason"] = "overlay_gate production=false; no PIT availability backtest promotion"
    return cur


def context_quality() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "source": "nflverse injuries (historical)",
                "layer": "availability_history",
                "usable": "research",
                "note": "Weekly reports → injury_out_weeks. Current-year feed incomplete.",
            },
            {
                "source": "data/injury_overrides.csv",
                "layer": "live_annotation",
                "usable": "annotation_only",
                "note": "Manual, timestamped. Failed overlay gate. Not a DraftScore input.",
            },
            {
                "source": "snap_counts → route_participation",
                "layer": "season_projection",
                "usable": "proxy_only",
                "note": "Not true routes. Named as proxy in V2 features.",
            },
            {
                "source": "coach_flags / new_hc / new_oc / new_qb",
                "layer": "season_projection",
                "usable": "tested_as_flags",
                "note": "Binary continuity flags, not coach-tendency shrinkage.",
            },
            {
                "source": "schedules / dvp_by_defense / upcoming_sos",
                "layer": "weekly_simulation",
                "usable": "research",
                "note": "Not used as a dominant season-points feature in V2.",
            },
            {
                "source": "ol_upgrade_proxy",
                "layer": "season_projection",
                "usable": "weak_proxy",
                "note": "No pass-block/run-block win rates. Do not treat as OL rank.",
            },
            {
                "source": "vacated_volume",
                "layer": "role_change",
                "usable": "research",
                "note": "Vacated shares are not reconciled team budgets in production.",
            },
            {
                "source": "FFC ADP snapshots",
                "layer": "market",
                "usable": "production_cost",
                "note": "Used for cost/availability and ADP baseline, not the raw V2 target.",
            },
        ]
    )


def _drivers(row: pd.Series, models: dict[str, dict]) -> str:
    pos = str(row.get("pos") or "")
    m = models.get(pos) or {}
    if m.get("kind") != "ridge":
        return "position mean fallback"
    feats = m.get("features") or []
    w = np.asarray(m.get("w") or [], dtype=float)
    if not len(feats):
        return "position mean fallback"
    order = np.argsort(-np.abs(w))[:3]
    bits = []
    for i in order:
        f = feats[i]
        val = row.get(f)
        bits.append(f"{f}={val if pd.notna(val) else 'NA'}")
    return "; ".join(bits)


def _confidence(row: pd.Series) -> str:
    holes = 0
    if pd.isna(row.get("player_id")):
        holes += 2
    if pd.isna(row.get("adp")):
        holes += 1
    if pd.isna(row.get("prev_ppg")) and pd.isna(row.get("ppg_prior")):
        holes += 1
    if bool(row.get("short_sample")):
        holes += 1
    if str(row.get("live_status") or "") in {"pup", "ir", "out", "suspension", "questionable"}:
        holes += 1
    if holes >= 3:
        return "low"
    if holes >= 1:
        return "medium"
    return "high"


def apply_current_board(
    board: pd.DataFrame,
    hist: pd.DataFrame,
    models: dict[str, dict],
    extras: dict,
) -> pd.DataFrame:
    out = board[board["pos"].isin(SKILL_POSITIONS)].copy()
    if "prev_ppg" not in out.columns and "ppg_prior" in out.columns:
        out["prev_ppg"] = _num(out["ppg_prior"])
    if "prev_games" not in out.columns and "games_prior" in out.columns:
        out["prev_games"] = _num(out["games_prior"])
    out["expected_ppg_active"] = predict_v2_ppg(out, models)
    out["expected_games"] = e_games_pooled(out, hist)
    miss = out["expected_ppg_active"].isna()
    fallback = _num(out["e_ppg"]) if "e_ppg" in out.columns else _num(out.get("prev_ppg"))
    out.loc[miss, "expected_ppg_active"] = fallback.reindex(out.index)[miss]
    out["expected_season_ppr"] = out["expected_ppg_active"] * out["expected_games"]
    iv = _intervals(out["expected_ppg_active"], out["expected_games"], out["pos"], extras["quantiles"])
    out = pd.concat([out, iv], axis=1)
    pa = _p_active(out["expected_games"], out["pos"], extras["games_sd"])
    out = pd.concat([out, pa], axis=1)
    cut = _elite_cutoff(hist)
    out["p_elite_v2"] = _p_elite_v2(out["expected_season_ppr"], out["pos"], cut, extras["quantiles"])
    repl = replacement_ppg(hist, LEAGUE_TEAMS)
    out["starter_value"] = out["expected_season_ppr"] - out["pos"].map(lambda p: repl.get(p, 0.0) * 14.0)
    out["projection_confidence"] = [_confidence(r) for _, r in out.iterrows()]
    out["main_projection_drivers"] = [_drivers(r, models) for _, r in out.iterrows()]
    out["projection_uncertainty_source"] = out.apply(
        lambda r: "; ".join(
            x
            for x in [
                "snap_route_proxy",
                "oos_residual_quantiles",
                "availability_cell_model",
                f"live:{r.get('live_status')}" if str(r.get("live_status") or "") not in ("", "nan") else "",
            ]
            if x
        ),
        axis=1,
    )
    out["model_version"] = MODEL_VERSION
    out["feature_snapshot_at"] = utc_now().isoformat()
    out["scoring_hash"] = scoring_hash()
    return out


def draft_value_by_pick(board: pd.DataFrame, *, slot: int = 1, n_teams: int = 8) -> pd.DataFrame:
    """Take-now vs expected next-pick replacement. ADP is cost, not the forecast."""
    skill = board[board["pos"].isin(SKILL_POSITIONS) & board["expected_season_ppr"].notna()].copy()
    skill = skill.sort_values("expected_season_ppr", ascending=False)
    rows = []
    for rnd, overall, who in snake_slots(n_teams, 15):
        if who != slot:
            continue
        gap = 2 * (n_teams - slot) + 1 if rnd % 2 == 1 else 2 * slot - 1
        top = skill.head(40)
        nxt = skill.head(40 + max(gap, 1)).tail(max(gap, 1))
        best_next = float(nxt["starter_value"].max()) if not nxt.empty else 0.0
        for _, r in top.iterrows():
            rows.append(
                {
                    "overall_pick": overall,
                    "round": rnd,
                    "player": r.get("name") or r.get("player"),
                    "pos": r.get("pos"),
                    "adp_current": r.get("adp"),
                    "expected_season_ppr": r.get("expected_season_ppr"),
                    "starter_value": r.get("starter_value"),
                    "take_now_value": float(r.get("starter_value") or 0) - best_next,
                    "best_next_starter_value": best_next,
                    "scoring_hash": scoring_hash(),
                }
            )
        if len(rows) > 200:
            break
    return pd.DataFrame(rows)


def roster_points_sim(oos: pd.DataFrame) -> pd.DataFrame:
    """Realized season-PPR of slot-1 15-round roster. Not title probability."""
    rows = []
    for year, g in oos.groupby("season"):
        pool = g[g["adp"].notna() & g["season_ppr"].notna() & g["pos"].isin(SKILL_POSITIONS)].copy()
        if len(pool) < 80:
            continue
        for label, key, ascending in (
            ("v2", "pred_v2_points", False),
            ("prod_e_ppg", "pred_prod_points", False),
            ("adp", "adp", True),
        ):
            if key not in pool.columns:
                continue
            remaining = pool.sort_values(key, ascending=ascending)
            hero = []
            others_adp = pool.sort_values("adp")
            taken = set()
            for rnd, overall, who in snake_slots(8, 15):
                if who == 1:
                    cand = remaining[~remaining["player_id"].astype(str).isin(taken)]
                    if cand.empty:
                        break
                    pick = cand.iloc[0]
                else:
                    cand = others_adp[~others_adp["player_id"].astype(str).isin(taken)]
                    if cand.empty:
                        break
                    pick = cand.iloc[0]
                taken.add(str(pick["player_id"]))
                if who == 1:
                    hero.append(float(pick["season_ppr"]))
            rows.append(
                {
                    "season": int(year),
                    "picker": label,
                    "slot": 1,
                    "n_picks": len(hero),
                    "realized_season_ppr_sum": float(sum(hero)) if hero else None,
                    "note": "ADP-greedy opponents; realized season totals, not championship MC",
                }
            )
    return pd.DataFrame(rows)


def _promotion(metrics: pd.DataFrame, champ: pd.DataFrame) -> str:
    if metrics.empty:
        return "research-only"
    v2 = metrics[(metrics["model"] == "v2") & (metrics["pos"] == "ALL")]
    prod = metrics[(metrics["model"] == "prod_e_ppg") & (metrics["pos"] == "ALL")]
    adp = metrics[(metrics["model"] == "adp_empirical") & (metrics["pos"] == "ALL")]
    if v2.empty or prod.empty:
        return "research-only"
    v2_mae = float(v2.iloc[0]["season_ppr_mae"] or 1e9)
    prod_mae = float(prod.iloc[0]["season_ppr_mae"] or 1e9)
    adp_mae = float(adp.iloc[0]["season_ppr_mae"] or 1e9) if not adp.empty else 1e9
    better_player = v2_mae < prod_mae * 0.98 and v2_mae < adp_mae
    champ_ok = False
    if champ is not None and not champ.empty and "realized_season_ppr_sum" in champ.columns:
        pivot = champ.pivot_table(index="season", columns="picker", values="realized_season_ppr_sum")
        if "v2" in pivot.columns and "prod_e_ppg" in pivot.columns:
            champ_ok = bool(pivot["v2"].mean() >= pivot["prod_e_ppg"].mean())
    if better_player and champ_ok:
        return "partially promotable"
    return "research-only"


def write_report(
    *,
    verdict: str,
    spec: dict,
    shash: str,
    metrics: pd.DataFrame,
    oos: pd.DataFrame,
    board: pd.DataFrame,
    champ: pd.DataFrame,
    context: pd.DataFrame,
    lineage: dict,
) -> Path:
    def _row(model: str, pos: str = "ALL") -> dict:
        hit = metrics[(metrics["model"] == model) & (metrics["pos"] == pos)]
        return hit.iloc[0].to_dict() if not hit.empty else {}

    v2 = _row("v2")
    prod = _row("prod_e_ppg")
    adp = _row("adp_empirical")
    prior = _row("prior_x_egames")
    top = board.sort_values("expected_season_ppr", ascending=False).head(15)
    lines = [
        "# Projection V2 build and audit",
        "",
        f"*Generated {utc_now().strftime('%Y-%m-%d %H:%M UTC')} · model `{MODEL_VERSION}` · scoring `{shash}`*",
        "",
        f"**Executive verdict: {verdict}**",
        "",
        "Projection V2 is a **parallel research layer**. It does not replace Spec A `p_model`,",
        "production `e_ppg`, DraftScore, slot policy, or the live overlay gate.",
        "",
        "## Targets and scoring",
        "",
        "Target: `E[SeasonPPR] = E[PPG | active] × E[GamesActive]` using the configured full-PPR function.",
        "",
        f"- Spec: `{spec.get('version')}` · hash `{shash}`",
        f"- Pass TD {spec.get('pass_td')}, rec {spec.get('rec')}, rush/rec TD {spec.get('rush_td')}/{spec.get('rec_td')}",
        "- DST/K are not on the preseason skill board (stream weekly).",
        "",
        "## Walk-forward player forecast (2011–2025, leave-one-year)",
        "",
        "| Model | n | Season PPR MAE | RMSE | Bias | Spearman | PPG MAE | Games MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in ("v2", "prod_e_ppg", "prior_x_egames", "prior_points", "adp_empirical", "pos_mean", "age_mean"):
        r = _row(m)
        if not r:
            continue
        lines.append(
            f"| {m} | {r.get('n')} | {_fmt(r.get('season_ppr_mae'))} | {_fmt(r.get('season_ppr_rmse'))} | "
            f"{_fmt(r.get('bias'))} | {_fmt(r.get('spearman'))} | {_fmt(r.get('ppg_mae'))} | {_fmt(r.get('games_mae'))} |"
        )
    lines += [
        "",
        "By position (V2 vs production e_ppg MAE):",
        "",
        "| Pos | V2 MAE | Prod e_ppg MAE | ADP MAE | V2 Spearman |",
        "|---|---:|---:|---:|---:|",
    ]
    for pos in SKILL_POSITIONS:
        a, b, c = _row("v2", pos), _row("prod_e_ppg", pos), _row("adp_empirical", pos)
        lines.append(
            f"| {pos} | {_fmt(a.get('season_ppr_mae'))} | {_fmt(b.get('season_ppr_mae'))} | "
            f"{_fmt(c.get('season_ppr_mae'))} | {_fmt(a.get('spearman'))} |"
        )
    if oos is not None and not oos.empty:
        lo = oos["pred_v2_points"] + oos["pos"].map(lambda p: lineage.get("quantiles", {}).get(p, {}).get(10, 0))
        hi = oos["pred_v2_points"] + oos["pos"].map(lambda p: lineage.get("quantiles", {}).get(p, {}).get(90, 0))
        cov = _coverage(_num(oos["season_ppr"]), lo, hi)
        lines += ["", f"OOS 10–90 interval coverage: **{_fmt(cov, 3) if cov is not None else '—'}** (target ~0.80).", ""]
    lines += [
        "## Live data sources",
        "",
        "| Source | Recommended use | Why |",
        "|---|---|---|",
    ]
    for _, r in context.iterrows():
        lines.append(f"| {r['source']} | {r['usable']} | {r['note']} |")
    lines += [
        "",
        "Official PUP/IR/out/suspension are **manual-review / BLOCKED at pick time**, not V2 haircuts.",
        "A point-in-time injury overlay backtest is still required before availability features go live.",
        "",
        "## Context features — observed role",
        "",
        "- Coaching: binary `new_hc` / `new_oc` / `new_qb` only. No coach-history shrinkage table.",
        "- Routes: **snap proxies**. Not combined with charted routes.",
        "- OL/DL: `ol_upgrade_proxy` only. No win-rate grades.",
        "- Schedule / coverage: reserved for weekly sim; not a season-points driver here.",
        "- Transactions: vacated shares exist; team budgets are a reconciliation check, not a volume model.",
        "",
        "## Draft / championship comparison",
        "",
        "Paired **slot-1 snake vs ADP-greedy others**, scored as realized season-PPR sum of the 15 picks.",
        "This is **not** Monte Carlo title probability and is not a promotion-quality championship test.",
        "",
    ]
    if champ is not None and not champ.empty:
        summ = champ.groupby("picker")["realized_season_ppr_sum"].mean()
        lines.append("| Picker | Mean realized season-PPR (slot 1) |")
        lines.append("|---|---:|")
        for k, v in summ.items():
            lines.append(f"| {k} | {_fmt(v, 1)} |")
        lines.append("")
    else:
        lines.append("Championship proxy table was empty.", "")
    lines += [
        "## Current-year raw expected-PPR (top 15)",
        "",
        "| Rank | Player | Pos | ADP | E[PPG] | E[G] | E[PPR] | P10 | P90 | Conf |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for i, (_, r) in enumerate(top.iterrows(), start=1):
        lines.append(
            f"| {i} | {r.get('name') or r.get('player')} | {r.get('pos')} | {_fmt(r.get('adp'), 1)} | "
            f"{_fmt(r.get('expected_ppg_active'))} | {_fmt(r.get('expected_games'))} | "
            f"{_fmt(r.get('expected_season_ppr'), 1)} | {_fmt(r.get('p10_season_ppr'), 1)} | "
            f"{_fmt(r.get('p90_season_ppr'), 1)} | {r.get('projection_confidence')} |"
        )
    lines += [
        "",
        "## Promotion decision",
        "",
        f"Verdict remains **{verdict}**.",
        "",
        "- Production queue / `ppr-engine pick` stays the draft-day path.",
        "- Use the V2 raw-points board as a **research view** of who the points model likes.",
        "- Do not override slot policy, reach windows, or official PUP/out blocks with V2 totals.",
        "",
        "## Rollback",
        "",
        "Delete `output/projection_v2_*.csv` and `reports/projection_v2_build_and_audit.md`.",
        "Production files are untouched. No `overlay_gate` or `slot_policy` change.",
        "",
        "## Limitations",
        "",
        "1. No true-route ingest; TPRR/YPRR remain snap-derived.",
        "2. No draft-weekend historical injury archive for official-only PIT overlays.",
        "3. No coach-tendency shrinkage or OL pass/run split grades.",
        "4. Intervals are residual quantiles, not a full hierarchical Bayesian model.",
        "5. Championship evidence is a realized-points snake proxy, not MC titles vs human/adversarial fields.",
        "",
    ]
    path = REPORTS_DIR / "projection_v2_build_and_audit.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def _fmt(v, d: int = 2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    try:
        return f"{float(v):.{d}f}"
    except (TypeError, ValueError):
        return "—"


def run_projection_v2() -> dict:
    ensure_dirs()
    spec = scoring_spec()
    shash = assert_locked_scoring(where="projection_v2")
    matrix = load_table("feature_matrix")
    print("  walk-forward Projection V2…")
    oos, metrics, extras = walkforward(matrix)
    hist = matrix[matrix["season"].isin(SEASONS) & matrix["pos"].isin(SKILL_POSITIONS)].copy()
    hist_el = hist[_eligible(hist)]
    models = fit_v2_ppg(hist_el)
    board_path = OUTPUT_DIR / "board_2026.csv"
    if not board_path.exists():
        raise SystemExit("missing output/board_2026.csv — run apply-2026 first")
    board = pd.read_csv(board_path)
    scored = apply_current_board(board, hist, models, extras)
    raw = scored.sort_values("expected_season_ppr", ascending=False)
    starter = scored.sort_values("starter_value", ascending=False)
    draft = draft_value_by_pick(scored, slot=1, n_teams=8)
    uncertainty = scored[
        [
            c
            for c in [
                "name",
                "pos",
                "expected_season_ppr",
                "p10_season_ppr",
                "p50_season_ppr",
                "p90_season_ppr",
                "projection_confidence",
                "projection_uncertainty_source",
                "main_projection_drivers",
            ]
            if c in scored.columns
        ]
    ].copy()
    budgets = team_opportunity_budgets(scored, hist=hist)
    live = live_availability_table()
    ctx = context_quality()
    champ = roster_points_sim(oos)
    fi = feature_importance(models)
    verdict = _promotion(metrics, champ)
    main_cols = [
        "player_id",
        "name",
        "team",
        "pos",
        "bye",
        "adp",
        "adp_pos_rank",
        "expected_ppg_active",
        "expected_games",
        "expected_season_ppr",
        "p10_season_ppr",
        "p25_season_ppr",
        "p50_season_ppr",
        "p75_season_ppr",
        "p90_season_ppr",
        "p_active_8_plus",
        "p_active_12_plus",
        "p_active_15_plus",
        "starter_value",
        "p_model",
        "p_elite_v2",
        "p_market",
        "mispricing",
        "projection_confidence",
        "data_completeness",
        "live_status",
        "live_effect",
        "main_projection_drivers",
        "model_version",
        "feature_snapshot_at",
        "scoring_hash",
    ]
    main = scored[[c for c in main_cols if c in scored.columns]].rename(
        columns={
            "name": "player",
            "pos": "position",
            "adp": "adp_current",
            "p_model": "p_elite_spec_a",
            "live_status": "live_status_annotation",
        }
    )
    lineage = {
        "model_version": MODEL_VERSION,
        "scoring_spec": spec,
        "scoring_hash": shash,
        "feature_snapshot_at": utc_now().isoformat(),
        "production_untouched": True,
        "overlay_production": False,
        "route_data": "snap_proxy_not_true_routes",
        "quantiles": extras.get("quantiles"),
        "games_sd": extras.get("games_sd"),
        "verdict": verdict,
        "sources": [
            {"name": "feature_matrix", "path": "data/cache/feature_matrix.parquet"},
            {"name": "board_2026", "path": "output/board_2026.csv"},
            {"name": "injury_overrides", "path": str(OVERRIDE_PATH)},
        ],
    }
    artifacts = {
        "projection_v2_board_CURRENT.csv": main,
        "projection_v2_raw_points_rankings_CURRENT.csv": raw[
            [c for c in ["name", "pos", "team", "adp", "expected_ppg_active", "expected_games", "expected_season_ppr", "p10_season_ppr", "p90_season_ppr"] if c in raw.columns]
        ],
        "projection_v2_starter_value_rankings_CURRENT.csv": starter[
            [c for c in ["name", "pos", "adp", "expected_season_ppr", "starter_value", "expected_ppg_active"] if c in starter.columns]
        ],
        "projection_v2_draft_value_by_pick_CURRENT.csv": draft,
        "projection_v2_uncertainty_CURRENT.csv": uncertainty,
        "projection_v2_team_opportunity_budgets_CURRENT.csv": budgets,
        "projection_v2_live_availability_CURRENT.csv": live,
        "projection_v2_context_quality_CURRENT.csv": ctx,
        "projection_v2_model_comparison.csv": metrics,
        "projection_v2_walkforward_metrics.csv": oos,
        "projection_v2_championship_backtest.csv": champ,
        "projection_v2_feature_importance.csv": fi,
    }
    for name, df in artifacts.items():
        p = OUTPUT_DIR / name
        df.to_csv(p, index=False)
        print(f"  wrote {p} ({len(df)} rows)")
    (OUTPUT_DIR / "projection_v2_data_lineage.json").write_text(json.dumps(lineage, indent=2, default=str))
    report = write_report(
        verdict=verdict,
        spec=spec,
        shash=shash,
        metrics=metrics,
        oos=oos,
        board=scored,
        champ=champ,
        context=ctx,
        lineage=lineage,
    )
    print(f"  wrote {report}")
    print(f"  verdict: {verdict}")
    return {"verdict": verdict, "scoring_hash": shash, "report": str(report), "metrics": metrics}
