"""PPG v4: position-specific component model + route-tier ablation. Research-only."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ppr_engine.config import (
    APPLY_SEASON,
    BACKTEST_SEASONS,
    FUM_LOST_PTS,
    INT_PTS,
    MIN_GAMES,
    PASS_TD_PTS,
    PASS_YD_PTS,
    REC_PTS,
    REC_TD_PTS,
    REC_YD_PTS,
    RUSH_TD_PTS,
    RUSH_YD_PTS,
    SKILL_POSITIONS,
)
from ppr_engine.ingest import load_table
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.points import e_ppg_leave_one_year
from ppr_engine.projection_baseline import assign_cohort, prior_ppg_col
from ppr_engine.route_labels import ROUTE_TYPE_TAXONOMY, TIER1_SEASON_AGGREGATES, attach_snap_proxy_aliases, relabel_map_frame
from ppr_engine.scoring_spec import scoring_hash, scoring_spec

MODEL_VERSION = "ppg_v4_2026.08.25_research"
REQUIRED_HASH = "dae0e05e986e5fe0"
K_VOL_GRID = [4, 8, 12, 16, 24]
K_TD_GRID = [12, 20, 30, 40, 60]
W_GRID = [round(x * 0.1, 1) for x in range(0, 11)]
N_BOOT = 400
BOOT_SEED = 2026
SHIFT_COLS = [
    "ppg",
    "games",
    "ppr_pts",
    "sum_receptions",
    "sum_receiving_yards",
    "sum_receiving_tds",
    "sum_targets",
    "sum_rushing_yards",
    "sum_rushing_tds",
    "sum_carries",
    "sum_passing_yards",
    "sum_passing_tds",
    "sum_passing_attempts",
    "sum_interceptions",
    "sum_passing_interceptions",
    "sum_rushing_fumbles_lost",
    "sum_receiving_fumbles_lost",
    "sum_sack_fumbles_lost",
    "target_share",
    "backfield_touch_share",
    "offense_snap_pct",
    "route_participation",
    "tprr",
    "yprr",
    "route_rate_per_dropback",
    "snap_proxy_route_participation",
    "snap_proxy_routes",
    "snap_proxy_tprr",
    "snap_proxy_yprr",
    "team_dropbacks",
    "pace_plays_per_game",
    "pass_rate",
    "sack_rate",
    "proe_pp",
    "dropback_on_field",
    "pbp_inferred_route_share",
    "team_dropbacks_part",
    "ngs_avg_sep",
    "ngs_yacoe",
    "ngs_ryoe_per_att",
    "pass_down_snap_share",
    "pass_down_carries",
    "rb_carry_share",
    "rb_target_share_of_rb",
    "pass_att_share",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _n(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def confirm_scoring() -> str:
    h = scoring_hash()
    if h != REQUIRED_HASH:
        raise SystemExit(
            f"Scoring hash mismatch: code={h} required={REQUIRED_HASH}. Stopped. spec={scoring_spec()}"
        )
    spec = scoring_spec()
    assert abs(float(spec["rec"]) - REC_PTS) < 1e-12
    assert abs(float(spec["rec_yd"]) - REC_YD_PTS) < 1e-12
    assert abs(float(spec["rush_yd"]) - RUSH_YD_PTS) < 1e-12
    assert abs(float(spec["pass_yd"]) - PASS_YD_PTS) < 1e-12
    assert abs(float(spec["pass_td"]) - PASS_TD_PTS) < 1e-12
    assert abs(float(spec["rush_td"]) - RUSH_TD_PTS) < 1e-12
    assert abs(float(spec["rec_td"]) - REC_TD_PTS) < 1e-12
    assert abs(float(spec["int"]) - INT_PTS) < 1e-12
    assert abs(float(spec["fum_lost"]) - FUM_LOST_PTS) < 1e-12
    return h


def shrink_series(rate: pd.Series, n: pd.Series, mu: pd.Series, k: float, fill_missing: bool = True) -> pd.Series:
    rate = pd.to_numeric(rate, errors="coerce")
    n = pd.to_numeric(n, errors="coerce").fillna(0.0).clip(lower=0.0)
    mu = pd.to_numeric(mu, errors="coerce")
    blended = (n * rate + k * mu) / (n + k)
    if fill_missing:
        return blended.where(rate.notna(), mu)
    return blended.where(rate.notna())


def _metrics(y: pd.Series, p: pd.Series) -> dict:
    m = y.notna() & p.notna()
    if int(m.sum()) < 1:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "spearman": np.nan, "r2": np.nan}
    yy = y[m].astype(float)
    pp = p[m].astype(float)
    err = pp - yy
    spear = float(pd.Series(pp).corr(pd.Series(yy), method="spearman")) if int(m.sum()) >= 8 else np.nan
    ss_res = float((err**2).sum())
    ss_tot = float(((yy - yy.mean()) ** 2).sum())
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-9 else np.nan
    return {
        "n": int(m.sum()),
        "mae": float(err.abs().mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "spearman": spear,
        "r2": r2,
    }


def year_block_delta_ci(
    df: pd.DataFrame,
    pred_a: str,
    pred_b: str,
    ycol: str = "ppg",
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> tuple[float, float, float]:
    """CI on MAE(b)-MAE(a). Negative mean => b better."""
    sub = df[df[pred_a].notna() & df[pred_b].notna() & df[ycol].notna()].copy()
    if sub.empty:
        return (np.nan, np.nan, np.nan)
    years = sorted(pd.to_numeric(sub["season"], errors="coerce").dropna().unique())
    if len(years) < 2:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    grouped = {int(y): sub[pd.to_numeric(sub["season"], errors="coerce") == y] for y in years}
    deltas = []
    ylist = [int(y) for y in years]
    for _ in range(n_boot):
        draw = rng.choice(ylist, size=len(ylist), replace=True)
        parts = [grouped[y] for y in draw]
        boot = pd.concat(parts, ignore_index=True)
        mae_a = float((boot[pred_a] - boot[ycol]).abs().mean())
        mae_b = float((boot[pred_b] - boot[ycol]).abs().mean())
        deltas.append(mae_b - mae_a)
    arr = np.array(deltas, dtype=float)
    return float(arr.mean()), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def _lag_player(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["player_id", "season"]).copy()
    for c in SHIFT_COLS:
        if c not in out.columns:
            continue
        out[f"lag_{c}"] = out.groupby("player_id")[c].shift(1)
    return out


def _team_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["season", "team"], dropna=False)
    team = g.agg(
        team_dropbacks=("team_dropbacks", "median"),
        team_pace=("pace_plays_per_game", "median"),
        team_pass_rate=("pass_rate", "median"),
        team_sack_rate=("sack_rate", "median"),
        team_proe=("proe_pp", "median"),
        team_games=("games", "max"),
    ).reset_index()
    tgt = df.copy()
    ts = _n(tgt, "target_share").replace(0, np.nan)
    tgt["_team_tgt"] = _n(tgt, "sum_targets") / ts
    team_tgt = tgt.groupby(["season", "team"], dropna=False)["_team_tgt"].median().rename("team_targets")
    team = team.merge(team_tgt, on=["season", "team"], how="left")
    rb = df[df["pos"].eq("RB")].groupby(["season", "team"], dropna=False).agg(
        team_rb_carries=("sum_carries", "sum"),
        team_rb_targets=("sum_targets", "sum"),
    )
    team = team.merge(rb, on=["season", "team"], how="left")
    qb = df[df["pos"].eq("QB")].groupby(["season", "team"], dropna=False).agg(
        team_pass_attempts=("sum_passing_attempts", "sum"),
    )
    team = team.merge(qb, on=["season", "team"], how="left")
    team["implied_games"] = np.where(
        pd.to_numeric(team["season"], errors="coerce").ge(2021), 17.0, 16.0
    )
    for c in (
        "team_dropbacks",
        "team_targets",
        "team_rb_carries",
        "team_rb_targets",
        "team_pass_attempts",
    ):
        team[f"{c}_pg"] = team[c] / team["implied_games"].replace(0, np.nan)
    return team


def _attach_lag_team(df: pd.DataFrame, team: pd.DataFrame) -> pd.DataFrame:
    lag = team.copy()
    lag["season"] = pd.to_numeric(lag["season"], errors="coerce") + 1
    lag = lag.rename(columns={c: f"lag_tb_{c}" for c in lag.columns if c not in {"season", "team"}})
    return df.merge(lag, on=["season", "team"], how="left")


def _attach_participation(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    info = {"available": False, "n_rows": 0, "seasons": [], "error": None}
    try:
        from ppr_engine.participation_routes import ingest_participation_dropbacks

        part = ingest_participation_dropbacks(refresh=False)
    except Exception as exc:  # noqa: BLE001
        info["error"] = str(exc)
        return df, info
    if part is None or part.empty:
        info["error"] = "empty participation_dropbacks"
        return df, info
    info["available"] = True
    info["n_rows"] = int(len(part))
    info["seasons"] = sorted(pd.to_numeric(part["season"], errors="coerce").dropna().astype(int).unique().tolist())
    keep = [
        c
        for c in (
            "season",
            "player_id",
            "dropback_on_field",
            "pbp_inferred_route_share",
            "team_dropbacks_part",
            "route_measurement_tier",
            "is_true_route_metric",
            "te_pass_block_excluded",
        )
        if c in part.columns
    ]
    out = df.merge(part[keep], on=["season", "player_id"], how="left", suffixes=("", "_part"))
    return out, info


def prepare_table(matrix: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    hist = matrix[matrix["pos"].isin(SKILL_POSITIONS)].copy()
    hist["season"] = pd.to_numeric(hist["season"], errors="coerce")
    hist = attach_snap_proxy_aliases(hist)
    hist, part_info = _attach_participation(hist)
    team = _team_table(hist)
    tn = team.rename(columns={c: c if c in {"season", "team"} else f"tb_{c}" for c in team.columns})
    hist = hist.merge(tn, on=["season", "team"], how="left")
    hist["rb_carry_share"] = _n(hist, "sum_carries") / _n(hist, "tb_team_rb_carries").replace(0, np.nan)
    hist["rb_target_share_of_rb"] = _n(hist, "sum_targets") / _n(hist, "tb_team_rb_targets").replace(0, np.nan)
    hist["pass_att_share"] = _n(hist, "sum_passing_attempts") / _n(hist, "tb_team_pass_attempts").replace(0, np.nan)
    hist = _lag_player(hist)
    hist = _attach_lag_team(hist, team)
    hist["prior_ppg"] = prior_ppg_col(hist)
    hist["next_ppg"] = _n(hist, "ppg")
    hist["cohort"] = assign_cohort(hist)
    hist["lag_route_measurement_tier"] = np.where(
        _n(hist, "lag_pbp_inferred_route_share").notna(),
        "pbp_participation_on_field",
        np.where(_n(hist, "lag_snap_proxy_route_participation").notna(), "snap_proxy", None),
    )
    # Team-level committee: no RB cleared 60% backfield share prior year.
    rb = hist[hist["pos"].eq("RB")]
    mx = rb.groupby(["season", "team"])["lag_backfield_touch_share"].max().rename("lag_team_max_rb_share")
    hist = hist.merge(mx, on=["season", "team"], how="left")
    hist["rb_committee_team"] = hist["lag_team_max_rb_share"].notna() & hist["lag_team_max_rb_share"].lt(0.60)
    # TE target hierarchy rank on prior targets among team TEs.
    te = hist[hist["pos"].eq("TE")].copy()
    te["te_tgt_rank"] = te.groupby(["season", "team"])["lag_sum_targets"].rank(ascending=False, method="min")
    hist = hist.merge(te[["player_id", "season", "te_tgt_rank"]], on=["player_id", "season"], how="left")
    if "new_oc" in hist.columns:
        hist["new_oc"] = hist["new_oc"].fillna(False).astype(bool)
    else:
        hist["new_oc"] = False
    return hist, part_info


def _pos_means(train: pd.DataFrame) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    g = _n(train, "lag_games").replace(0, np.nan)
    for pos in SKILL_POSITIONS:
        t = train[train["pos"].eq(pos)]
        gg = g.reindex(t.index)
        def pg(col: str) -> pd.Series:
            return _n(t, col) / gg

        rec = _n(t, "lag_sum_receptions")
        tgt = _n(t, "lag_sum_targets")
        car = _n(t, "lag_sum_carries")
        att = _n(t, "lag_sum_passing_attempts")
        rec_yd = _n(t, "lag_sum_receiving_yards")
        rush_yd = _n(t, "lag_sum_rushing_yards")
        pass_yd = _n(t, "lag_sum_passing_yards")
        fum = (
            _n(t, "lag_sum_rushing_fumbles_lost").fillna(0)
            + _n(t, "lag_sum_receiving_fumbles_lost").fillna(0)
            + _n(t, "lag_sum_sack_fumbles_lost").fillna(0)
        )
        ints = _n(t, "lag_sum_interceptions")
        ints = ints.where(ints.abs().gt(0), _n(t, "lag_sum_passing_interceptions"))
        drop_on = _n(t, "lag_dropback_on_field")
        snap_r = _n(t, "lag_snap_proxy_route_participation") * _n(t, "lag_team_dropbacks")
        out[pos] = {
            "ypa": float((pass_yd / att.replace(0, np.nan)).median()),
            "pass_td_rate": float((_n(t, "lag_sum_passing_tds") / att.replace(0, np.nan)).median()),
            "int_rate": float((ints / att.replace(0, np.nan)).median()),
            "ypc": float((rush_yd / car.replace(0, np.nan)).median()),
            "rush_td_rate": float((_n(t, "lag_sum_rushing_tds") / car.replace(0, np.nan)).median()),
            "catch_rate": float((rec / tgt.replace(0, np.nan)).median()),
            "ypr": float((rec_yd / rec.replace(0, np.nan)).median()),
            "rec_td_tgt": float((_n(t, "lag_sum_receiving_tds") / tgt.replace(0, np.nan)).median()),
            "td_per_touch": float(
                ((_n(t, "lag_sum_rushing_tds") + _n(t, "lag_sum_receiving_tds")) / (car.fillna(0) + rec.fillna(0)).replace(0, np.nan)).median()
            ),
            "fum_rate": float((fum / (car.fillna(0) + rec.fillna(0) + att.fillna(0)).replace(0, np.nan)).median()),
            "tprr_snap": float((tgt / snap_r.replace(0, np.nan)).median()),
            "tprr_pbp": float((tgt / drop_on.replace(0, np.nan)).median()),
            "route_share_snap": float(_n(t, "lag_snap_proxy_route_participation").median()),
            "route_share_pbp": float(_n(t, "lag_pbp_inferred_route_share").median()),
            "target_share": float(_n(t, "lag_target_share").median()),
            "ppg": float(_n(t, "lag_ppg").median()),
            "tgt_pg": float(pg("lag_sum_targets").median()),
            "car_pg": float(pg("lag_sum_carries").median()),
            "att_pg": float(pg("lag_sum_passing_attempts").median()),
            "rush_att_pg": float(pg("lag_sum_carries").median()),
            "dropbacks_pg": float(_n(t, "lag_tb_team_dropbacks_pg").median()) if "lag_tb_team_dropbacks_pg" in t.columns else np.nan,
        }
        for k, v in list(out[pos].items()):
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                out[pos][k] = 0.0
    return out


def _rookie_volume_lookup(train: pd.DataFrame) -> pd.DataFrame:
    rook = train[train["cohort"].eq("rookie")].copy()
    g = _n(rook, "games").replace(0, np.nan)
    rook["tgt_pg"] = _n(rook, "sum_targets") / g
    rook["car_pg"] = _n(rook, "sum_carries") / g
    rook["att_pg"] = _n(rook, "sum_passing_attempts") / g
    rook["ppg_act"] = _n(rook, "ppg")
    grp = (
        rook.groupby(["pos", "draft_round"], dropna=False)[["tgt_pg", "car_pg", "att_pg", "ppg_act"]]
        .median()
        .reset_index()
    )
    return grp


def component_ppg(
    df: pd.DataFrame,
    route_tier: str,
    k_vol: float,
    k_td: float,
    means: dict[str, dict[str, float]],
    rookie_lu: pd.DataFrame | None = None,
) -> pd.Series:
    """Stage 1-3: projected PPG when active. route_tier in {snap_proxy, pbp_on_field, none}."""
    g = _n(df, "lag_games").replace(0, np.nan)
    pos = df["pos"].astype(str)
    mu = lambda key: pos.map(lambda p: means.get(p, {}).get(key, np.nan))

    att = _n(df, "lag_sum_passing_attempts")
    car = _n(df, "lag_sum_carries")
    tgt = _n(df, "lag_sum_targets")
    rec = _n(df, "lag_sum_receptions")
    rec_yd = _n(df, "lag_sum_receiving_yards")
    rush_yd = _n(df, "lag_sum_rushing_yards")
    pass_yd = _n(df, "lag_sum_passing_yards")
    ints = _n(df, "lag_sum_interceptions")
    ints = ints.where(ints.abs().gt(0), _n(df, "lag_sum_passing_interceptions"))
    fum = (
        _n(df, "lag_sum_rushing_fumbles_lost").fillna(0)
        + _n(df, "lag_sum_receiving_fumbles_lost").fillna(0)
        + _n(df, "lag_sum_sack_fumbles_lost").fillna(0)
    )
    touches = car.fillna(0) + rec.fillna(0)

    ypa = shrink_series(pass_yd / att.replace(0, np.nan), att, mu("ypa"), k_vol)
    pass_td_rate = shrink_series(_n(df, "lag_sum_passing_tds") / att.replace(0, np.nan), att, mu("pass_td_rate"), k_td)
    int_rate = shrink_series(ints / att.replace(0, np.nan), att, mu("int_rate"), k_td)
    ypc = shrink_series(rush_yd / car.replace(0, np.nan), car, mu("ypc"), k_vol)
    rush_td_rate = shrink_series(_n(df, "lag_sum_rushing_tds") / car.replace(0, np.nan), car, mu("rush_td_rate"), k_td)
    catch = shrink_series(rec / tgt.replace(0, np.nan), tgt, mu("catch_rate"), k_vol)
    ypr = shrink_series(rec_yd / rec.replace(0, np.nan), rec, mu("ypr"), k_vol)
    rec_td_tgt = shrink_series(_n(df, "lag_sum_receiving_tds") / tgt.replace(0, np.nan), tgt, mu("rec_td_tgt"), k_td)
    td_touch = shrink_series(
        (_n(df, "lag_sum_rushing_tds") + _n(df, "lag_sum_receiving_tds")) / touches.replace(0, np.nan),
        touches,
        mu("td_per_touch"),
        k_td,
    )
    fum_rate = shrink_series(fum / (touches + att.fillna(0)).replace(0, np.nan), touches + att.fillna(0), mu("fum_rate"), k_td)

    new_oc = df["new_oc"].fillna(False).astype(bool) if "new_oc" in df.columns else pd.Series(False, index=df.index)
    mix = np.where(new_oc, 0.30, 0.0)
    league_db = float(_n(df, "lag_tb_team_dropbacks_pg").median()) if "lag_tb_team_dropbacks_pg" in df.columns else 35.0
    league_tgt = float(_n(df, "lag_tb_team_targets_pg").median()) if "lag_tb_team_targets_pg" in df.columns else 35.0
    league_rush = float(_n(df, "lag_tb_team_rb_carries_pg").median()) if "lag_tb_team_rb_carries_pg" in df.columns else 25.0
    league_rb_tgt = float(_n(df, "lag_tb_team_rb_targets_pg").median()) if "lag_tb_team_rb_targets_pg" in df.columns else 8.0
    if not np.isfinite(league_db):
        league_db = 35.0
    if not np.isfinite(league_tgt):
        league_tgt = 35.0
    if not np.isfinite(league_rush):
        league_rush = 25.0
    if not np.isfinite(league_rb_tgt):
        league_rb_tgt = 8.0

    db_pg = _n(df, "lag_tb_team_dropbacks_pg").fillna(league_db)
    tgt_pg_team = _n(df, "lag_tb_team_targets_pg").fillna(league_tgt)
    rb_car_pg = _n(df, "lag_tb_team_rb_carries_pg").fillna(league_rush)
    rb_tgt_pg = _n(df, "lag_tb_team_rb_targets_pg").fillna(league_rb_tgt)
    att_team_pg = _n(df, "lag_tb_team_pass_attempts_pg")
    db_pg = (1 - mix) * db_pg + mix * league_db
    tgt_pg_team = (1 - mix) * tgt_pg_team + mix * league_tgt
    rb_car_pg = (1 - mix) * rb_car_pg + mix * league_rush
    rb_tgt_pg = (1 - mix) * rb_tgt_pg + mix * league_rb_tgt

    # Route share + TPRR by tier. Missing stays null (no zero-fill).
    if route_tier == "pbp_on_field":
        route_share = _n(df, "lag_pbp_inferred_route_share")
        routes_prior = _n(df, "lag_dropback_on_field")
        tprr_raw = tgt / routes_prior.replace(0, np.nan)
        tprr = shrink_series(tprr_raw, routes_prior, mu("tprr_pbp"), k_vol, fill_missing=False)
        route_share = shrink_series(route_share, g.fillna(0), mu("route_share_pbp"), k_vol, fill_missing=False)
    elif route_tier == "snap_proxy":
        route_share = _n(df, "lag_snap_proxy_route_participation")
        routes_prior = route_share * _n(df, "lag_team_dropbacks")
        tprr_raw = tgt / routes_prior.replace(0, np.nan)
        tprr = shrink_series(tprr_raw, routes_prior, mu("tprr_snap"), k_vol, fill_missing=False)
        route_share = shrink_series(route_share, g.fillna(0), mu("route_share_snap"), k_vol, fill_missing=False)
    else:
        route_share = pd.Series(np.nan, index=df.index)
        tprr = pd.Series(np.nan, index=df.index)

    tgt_share = shrink_series(_n(df, "lag_target_share"), g.fillna(0), mu("target_share"), k_vol)
    proj_routes_pg = route_share * db_pg
    proj_tgt_from_routes = proj_routes_pg * tprr
    proj_tgt_from_share = tgt_share * tgt_pg_team
    persist_tgt = tgt / g
    proj_tgt_pg = proj_tgt_from_routes.where(proj_tgt_from_routes.notna(), proj_tgt_from_share)
    proj_tgt_pg = proj_tgt_pg.where(proj_tgt_pg.notna(), persist_tgt)

    carry_share = shrink_series(_n(df, "lag_rb_carry_share"), g.fillna(0), pd.Series(0.25, index=df.index), k_vol)
    rb_tgt_share = shrink_series(_n(df, "lag_rb_target_share_of_rb"), g.fillna(0), pd.Series(0.25, index=df.index), k_vol)
    att_share = shrink_series(_n(df, "lag_pass_att_share"), g.fillna(0), pd.Series(0.85, index=df.index), k_vol)

    proj_att_pg = (att_share * att_team_pg).where(att_share.notna() & att_team_pg.notna(), att / g)
    proj_rush_att_pg = car / g
    proj_car_pg = (carry_share * rb_car_pg).where(df["pos"].eq("RB") & carry_share.notna() & rb_car_pg.notna(), proj_rush_att_pg)
    proj_rb_tgt = (rb_tgt_share * rb_tgt_pg).where(df["pos"].eq("RB"))
    proj_tgt_pg = proj_tgt_pg.where(~df["pos"].eq("RB"), proj_rb_tgt.where(proj_rb_tgt.notna(), persist_tgt))

    # Rookies: replace volume with draft-round historical means; keep position-mean efficiency.
    is_rook = df["cohort"].eq("rookie") | df["prior_ppg"].isna()
    if rookie_lu is not None and not rookie_lu.empty and is_rook.any():
        lu = rookie_lu.rename(columns={"tgt_pg": "rk_tgt", "car_pg": "rk_car", "att_pg": "rk_att"})
        merged = df.loc[is_rook, ["pos", "draft_round"]].merge(lu, on=["pos", "draft_round"], how="left")
        pos_lu = lu.groupby("pos")[["rk_tgt", "rk_car", "rk_att"]].median()
        for col, dest in (("rk_tgt", proj_tgt_pg), ("rk_car", proj_car_pg), ("rk_att", proj_att_pg)):
            pass
        rk_tgt = merged["rk_tgt"].to_numpy()
        rk_car = merged["rk_car"].to_numpy()
        rk_att = merged["rk_att"].to_numpy()
        idx = df.index[is_rook]
        fallback_tgt = pos.map(lambda p: means.get(p, {}).get("tgt_pg", np.nan))
        fallback_car = pos.map(lambda p: means.get(p, {}).get("car_pg", np.nan))
        fallback_att = pos.map(lambda p: means.get(p, {}).get("att_pg", np.nan))
        tgt_vals = pd.Series(rk_tgt, index=idx)
        car_vals = pd.Series(rk_car, index=idx)
        att_vals = pd.Series(rk_att, index=idx)
        proj_tgt_pg.loc[idx] = tgt_vals.fillna(fallback_tgt.loc[idx])
        proj_car_pg.loc[idx] = car_vals.fillna(fallback_car.loc[idx])
        proj_att_pg.loc[idx] = att_vals.fillna(fallback_att.loc[idx])

    proj_rec = proj_tgt_pg * catch
    proj_rec_yd = proj_rec * ypr
    proj_rec_td = rec_td_tgt * proj_tgt_pg
    proj_rush_yd = proj_car_pg * ypc
    proj_rush_td = rush_td_rate * proj_car_pg
    # RB TD split: use td_per_touch on carries+rec
    rb_touches = proj_car_pg.fillna(0) + proj_rec.fillna(0)
    proj_rush_td = proj_rush_td.where(~df["pos"].eq("RB"), td_touch * proj_car_pg)
    proj_rec_td = proj_rec_td.where(~df["pos"].eq("RB"), td_touch * proj_rec)
    proj_pass_yd = proj_att_pg * ypa
    proj_pass_td = proj_att_pg * pass_td_rate
    proj_int = proj_att_pg * int_rate
    proj_fum = fum_rate * (proj_car_pg.fillna(0) + proj_rec.fillna(0) + proj_att_pg.fillna(0))

    qb = df["pos"].eq("QB")
    rec_like = ~qb
    rec_pts = REC_PTS * proj_rec + REC_YD_PTS * proj_rec_yd + REC_TD_PTS * proj_rec_td
    rush_pts = RUSH_YD_PTS * proj_rush_yd + RUSH_TD_PTS * proj_rush_td
    pass_pts = PASS_YD_PTS * proj_pass_yd + PASS_TD_PTS * proj_pass_td + INT_PTS * proj_int
    fum_pts = FUM_LOST_PTS * proj_fum
    ppg = rush_pts.fillna(0) + fum_pts.fillna(0)
    ppg = ppg + rec_like.astype(float) * rec_pts.fillna(0)
    ppg = ppg + qb.astype(float) * pass_pts.fillna(0)
    vol_ok = np.where(
        qb,
        proj_att_pg.notna(),
        np.where(df["pos"].eq("RB"), proj_car_pg.notna() | proj_tgt_pg.notna(), proj_tgt_pg.notna()),
    )
    ppg = ppg.where(pd.Series(vol_ok, index=df.index))
    return ppg.clip(lower=0.0, upper=45.0)


def _choose_k(train: pd.DataFrame, route_tier: str) -> tuple[float, float, pd.DataFrame]:
    """Pick k_vol, k_td on the last train year (walk-forward; no future years)."""
    years = sorted(pd.to_numeric(train["season"], errors="coerce").dropna().astype(int).unique())
    years = [int(y) for y in years if int(y) >= min(BACKTEST_SEASONS)]
    best = (8.0, 20.0)
    best_mae = np.inf
    curve_rows = []
    if len(years) < 2:
        return best[0], best[1], pd.DataFrame()
    y = years[-1]
    tr = train[pd.to_numeric(train["season"], errors="coerce") < y]
    ho = train[pd.to_numeric(train["season"], errors="coerce") == y]
    if tr.empty or ho.empty:
        return best[0], best[1], pd.DataFrame()
    means = _pos_means(tr)
    lu = _rookie_volume_lookup(tr)
    for kv in K_VOL_GRID:
        for kt in K_TD_GRID:
            p = component_ppg(ho, route_tier, kv, kt, means, lu)
            m = p.notna() & ho["next_ppg"].notna()
            if not m.any():
                continue
            mae = float((p[m] - ho.loc[m, "next_ppg"]).abs().mean())
            curve_rows.append({"route_tier": route_tier, "k_vol": kv, "k_td": kt, "ppg_mae": mae, "n": int(m.sum())})
            if mae < best_mae:
                best_mae = mae
                best = (float(kv), float(kt))
    return best[0], best[1], pd.DataFrame(curve_rows)


def _choose_w(train: pd.DataFrame, comp_col: str, pos: str | None = None) -> float:
    sub = train if pos is None else train[train["pos"].eq(pos)]
    sub = sub[sub[comp_col].notna() & sub["prior_ppg"].notna() & sub["next_ppg"].notna()]
    if sub.empty:
        return 0.0
    best_w, best_mae = 0.0, np.inf
    for w in W_GRID:
        pred = w * sub[comp_col] + (1 - w) * sub["prior_ppg"]
        mae = float((pred - sub["next_ppg"]).abs().mean())
        if mae < best_mae:
            best_mae = mae
            best_w = float(w)
    return best_w


def _ngs_residual(train: pd.DataFrame, hold: pd.DataFrame, pred_col: str) -> pd.Series:
    out = pd.Series(np.nan, index=hold.index, dtype=float)
    for pos in SKILL_POSITIONS:
        tr = train[train["pos"].eq(pos)].copy()
        ho = hold[hold["pos"].eq(pos)]
        if pos == "RB":
            feats = ["lag_ngs_ryoe_per_att"]
        else:
            feats = ["lag_ngs_avg_sep", "lag_ngs_yacoe"]
        for f in feats:
            if f not in tr.columns:
                tr[f] = np.nan
            if f not in ho.columns:
                continue
        tr = tr[tr[pred_col].notna() & tr["next_ppg"].notna()]
        mask_tr = tr[feats].notna().all(axis=1)
        tr = tr[mask_tr]
        if len(tr) < 40:
            continue
        y = (tr["next_ppg"] - tr[pred_col]).to_numpy(dtype=float)
        x = np.column_stack([np.ones(len(tr))] + [tr[f].to_numpy(dtype=float) for f in feats])
        try:
            coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        except np.linalg.LinAlgError:
            continue
        ho_m = ho[pred_col].notna() & ho[feats].notna().all(axis=1)
        if not ho_m.any():
            continue
        xh = np.column_stack([np.ones(int(ho_m.sum()))] + [ho.loc[ho_m, f].to_numpy(dtype=float) for f in feats])
        resid = xh @ coef
        out.loc[ho.index[ho_m]] = ho.loc[ho_m, pred_col].to_numpy(dtype=float) + resid
    return out


def isolated_prior_baseline(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    vets = df[df["prior_ppg"].notna() & df["next_ppg"].notna() & df["season"].isin(BACKTEST_SEASONS)]
    for pos in ["ALL", *SKILL_POSITIONS]:
        sub = vets if pos == "ALL" else vets[vets["pos"].eq(pos)]
        met = _metrics(sub["next_ppg"], sub["prior_ppg"])
        rows.append({"model_name": "prior_ppg_only", "pos": pos, **met, "route_tier_used": "n/a", "optimal_blend_weight_w": 0.0})
    return pd.DataFrame(rows)


def walk_forward(hist: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    years = [y for y in BACKTEST_SEASONS if y in set(pd.to_numeric(hist["season"], errors="coerce").dropna().astype(int))]
    fold_k = []
    hold_parts = []
    k_curves = []
    print("  isolated prior-PPG baseline…", flush=True)
    for i, year in enumerate(years):
        print(f"  fold {year} ({i+1}/{len(years)})", flush=True)
        train = hist[hist["season"] < year]
        hold = hist[hist["season"] == year].copy()
        if train.empty or hold.empty:
            continue
        means = _pos_means(train)
        lu = _rookie_volume_lookup(train)
        kv3, kt3, curve3 = _choose_k(train, "snap_proxy")
        kv2, kt2, curve2 = _choose_k(train, "pbp_on_field")
        if not curve3.empty:
            curve3 = curve3.copy()
            curve3["fold_year"] = year
            k_curves.append(curve3)
        if not curve2.empty:
            curve2 = curve2.copy()
            curve2["fold_year"] = year
            k_curves.append(curve2)
        hold["pred_comp_t3"] = component_ppg(hold, "snap_proxy", kv3, kt3, means, lu)
        hold["pred_comp_t2"] = component_ppg(hold, "pbp_on_field", kv2, kt2, means, lu)
        train_c = train[train["season"].isin(BACKTEST_SEASONS)].copy()
        w_by_pos = {p: 0.0 for p in SKILL_POSITIONS}
        w2_by_pos = {p: 0.0 for p in SKILL_POSITIONS}
        if not train_c.empty:
            train_c["pred_comp_t3"] = component_ppg(train_c, "snap_proxy", kv3, kt3, means, lu)
            train_c["pred_comp_t2"] = component_ppg(train_c, "pbp_on_field", kv2, kt2, means, lu)
            for pos in SKILL_POSITIONS:
                w_by_pos[pos] = _choose_w(train_c, "pred_comp_t3", pos)
                w2_by_pos[pos] = _choose_w(train_c, "pred_comp_t2", pos)
        hold["w_t3"] = hold["pos"].map(w_by_pos)
        hold["w_t2"] = hold["pos"].map(w2_by_pos)
        hold["pred_blend_t3"] = hold["w_t3"] * hold["pred_comp_t3"] + (1 - hold["w_t3"]) * hold["prior_ppg"]
        hold["pred_blend_t2"] = hold["w_t2"] * hold["pred_comp_t2"] + (1 - hold["w_t2"]) * hold["prior_ppg"]
        hold["pred_blend_t3"] = hold["pred_blend_t3"].fillna(hold["prior_ppg"])
        hold["pred_blend_t2"] = hold["pred_blend_t2"].fillna(hold["prior_ppg"])
        # Rookies: no prior_ppg. Blend is 100% component vs positional-mean fallback.
        rook = hold["prior_ppg"].isna()
        pos_mean_ppg = hold["pos"].map(lambda p: means.get(p, {}).get("ppg", np.nan))
        hold.loc[rook, "pred_blend_t3"] = hold.loc[rook, "pred_comp_t3"]
        hold.loc[rook, "pred_blend_t2"] = hold.loc[rook, "pred_comp_t2"]
        hold["pred_rookie_fallback"] = pos_mean_ppg
        hold.loc[~rook, "pred_rookie_fallback"] = np.nan
        fold_k.append(
            {
                "season": year,
                "k_vol_t3": kv3,
                "k_td_t3": kt3,
                "k_vol_t2": kv2,
                "k_td_t2": kt2,
                **{f"w_t3_{p}": w_by_pos[p] for p in SKILL_POSITIONS},
                **{f"w_t2_{p}": w2_by_pos[p] for p in SKILL_POSITIONS},
            }
        )
        hold_parts.append(hold)
    oos = pd.concat(hold_parts, ignore_index=False)
    print("  production e_ppg walk-forward…", flush=True)
    oos["pred_prod_e_ppg"] = e_ppg_leave_one_year(oos, hist)
    print("  NGS residual subset…", flush=True)
    ngs_parts = []
    for year in years:
        train = oos[oos["season"] < year]
        hold = oos[oos["season"] == year]
        if train.empty or hold.empty:
            continue
        pred = _ngs_residual(train, hold, "pred_blend_t3")
        ngs_parts.append(pred)
    if ngs_parts:
        oos["pred_ngs_resid"] = pd.concat(ngs_parts)
    else:
        oos["pred_ngs_resid"] = np.nan
    meta = {
        "folds": pd.DataFrame(fold_k),
        "k_curves": pd.concat(k_curves, ignore_index=True) if k_curves else pd.DataFrame(),
    }
    return oos, meta


def _row(model: str, pos: str, y: pd.Series, p: pd.Series, tier: str, w: float | None) -> dict:
    met = _metrics(y, p)
    return {
        "model_name": model,
        "pos": pos,
        **met,
        "ppg_mae": met["mae"],
        "ppg_rmse": met["rmse"],
        "ppg_spearman": met["spearman"],
        "ppg_r2": met["r2"],
        "route_tier_used": tier,
        "optimal_blend_weight_w": w if w is not None else np.nan,
    }


def comparison_table(oos: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    w3 = {p: float(folds[f"w_t3_{p}"].median()) if not folds.empty and f"w_t3_{p}" in folds.columns else np.nan for p in SKILL_POSITIONS}
    w2 = {p: float(folds[f"w_t2_{p}"].median()) if not folds.empty and f"w_t2_{p}" in folds.columns else np.nan for p in SKILL_POSITIONS}
    specs = [
        ("prior_ppg_only", "prior_ppg", "n/a", 0.0),
        ("component_tier3_snap_proxy", "pred_comp_t3", "snap_proxy", np.nan),
        ("component_tier2_pbp_derived", "pred_comp_t2", "pbp_participation_on_field", np.nan),
        ("component_tier1_charted", None, "unavailable", np.nan),
        ("component_blend_tier3", "pred_blend_t3", "snap_proxy", np.nan),
        ("component_blend_tier2", "pred_blend_t2", "pbp_participation_on_field", np.nan),
        ("prod_e_ppg_current", "pred_prod_e_ppg", "snap_proxy", np.nan),
        ("ngs_residual_subset_only", "pred_ngs_resid", "ngs_tracking_adjacent", np.nan),
    ]
    for pos in ["ALL", *SKILL_POSITIONS]:
        sub = oos if pos == "ALL" else oos[oos["pos"].eq(pos)]
        # Veteran-comparable sample for models that use prior PPG; NGS keeps its own coverage.
        vets = sub[sub["prior_ppg"].notna() & sub["next_ppg"].notna()]
        for name, col, tier, w_fixed in specs:
            ww = w_fixed
            if name == "component_blend_tier3":
                ww = w3.get(pos, float(np.nanmean(list(w3.values())))) if pos != "ALL" else float(np.nanmean(list(w3.values())))
            if name == "component_blend_tier2":
                ww = w2.get(pos, float(np.nanmean(list(w2.values())))) if pos != "ALL" else float(np.nanmean(list(w2.values())))
            if col is None:
                rows.append(
                    {
                        "model_name": name,
                        "pos": pos,
                        "n": 0,
                        "mae": np.nan,
                        "rmse": np.nan,
                        "spearman": np.nan,
                        "r2": np.nan,
                        "ppg_mae": np.nan,
                        "ppg_rmse": np.nan,
                        "ppg_spearman": np.nan,
                        "ppg_r2": np.nan,
                        "route_tier_used": "unavailable",
                        "optimal_blend_weight_w": np.nan,
                    }
                )
                continue
            use = vets if name != "ngs_residual_subset_only" else sub[sub[col].notna() & sub["next_ppg"].notna()]
            # Tier 2: evaluate on rows where the prediction exists (participation coverage).
            if "tier2" in name:
                use = use[use[col].notna()]
            rows.append(_row(name, pos, use["next_ppg"], use[col] if col != "prior_ppg" else use["prior_ppg"], tier, ww))
    return pd.DataFrame(rows)


def cohort_table(oos: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    frames = []
    cohorts = [
        "veteran_stable",
        "veteran_role_change",
        "veteran_injury_return",
        "rookie",
        "year2_3_wr",
        "rb_committee",
        "te_hierarchy",
        "qb_component",
    ]
    for coh in cohorts:
        sub = oos[oos["cohort"].eq(coh)].copy()
        if coh == "rb_committee":
            extra = oos[oos["rb_committee_team"].fillna(False) & oos["pos"].eq("RB")]
            sub = pd.concat([sub, extra]).drop_duplicates(["player_id", "season"])
        if sub.empty:
            continue
        tab = comparison_table(sub, folds)
        tab["cohort"] = coh
        frames.append(tab)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def blend_curves(oos: pd.DataFrame) -> pd.DataFrame:
    rows = []
    vets = oos[oos["prior_ppg"].notna() & oos["next_ppg"].notna()]
    for pos in SKILL_POSITIONS:
        sub = vets[vets["pos"].eq(pos)]
        for tier, col in (("snap_proxy", "pred_comp_t3"), ("pbp_participation_on_field", "pred_comp_t2")):
            use = sub[sub[col].notna()]
            for w in W_GRID:
                pred = w * use[col] + (1 - w) * use["prior_ppg"]
                met = _metrics(use["next_ppg"], pred)
                rows.append(
                    {
                        "pos": pos,
                        "cohort": "veteran_all",
                        "route_tier": tier,
                        "w": w,
                        "ppg_mae": met["mae"],
                        "ppg_rmse": met["rmse"],
                        "n": met["n"],
                    }
                )
    return pd.DataFrame(rows)


def route_ablation(oos: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pos in SKILL_POSITIONS:
        if pos == "QB":
            continue
        for cohort, mask in (
            ("ALL", oos["pos"].eq(pos)),
            ("veteran_stable", oos["pos"].eq(pos) & oos["cohort"].eq("veteran_stable")),
            ("veteran_role_change", oos["pos"].eq(pos) & oos["cohort"].eq("veteran_role_change")),
            ("rookie", oos["pos"].eq(pos) & oos["cohort"].eq("rookie")),
        ):
            sub = oos[mask & oos["next_ppg"].notna() & oos["pred_comp_t3"].notna() & oos["pred_comp_t2"].notna()]
            if pos != "QB" and cohort != "rookie":
                sub = sub[sub["prior_ppg"].notna()]
            if sub.empty:
                continue
            for tier, col in (("snap_proxy", "pred_comp_t3"), ("pbp_participation_on_field", "pred_comp_t2"), ("charted_true_routes", None)):
                if col is None:
                    rows.append(
                        {
                            "tier": "charted_true_routes",
                            "position": pos,
                            "cohort": cohort,
                            "ppg_mae": np.nan,
                            "ppg_rmse": np.nan,
                            "delta_vs_tier3": np.nan,
                            "ci_low": np.nan,
                            "ci_high": np.nan,
                            "n": 0,
                            "note": "unavailable",
                        }
                    )
                    continue
                met = _metrics(sub["next_ppg"], sub[col])
                dmean = dlo = dhi = np.nan
                if col == "pred_comp_t2":
                    dmean, dlo, dhi = year_block_delta_ci(sub, "pred_comp_t3", "pred_comp_t2")
                rows.append(
                    {
                        "tier": tier,
                        "position": pos,
                        "cohort": cohort,
                        "ppg_mae": met["mae"],
                        "ppg_rmse": met["rmse"],
                        "delta_vs_tier3": 0.0 if col == "pred_comp_t3" else dmean,
                        "ci_low": dlo if col == "pred_comp_t2" else np.nan,
                        "ci_high": dhi if col == "pred_comp_t2" else np.nan,
                        "n": met["n"],
                        "note": "",
                    }
                )
    return pd.DataFrame(rows)


def te_blocking_test(oos: pd.DataFrame) -> pd.DataFrame:
    te = oos[oos["pos"].eq("TE") & oos["prior_ppg"].notna() & oos["next_ppg"].notna()].copy()
    tprr = _n(te, "lag_snap_proxy_tprr")
    med = float(tprr.median()) if tprr.notna().any() else np.nan
    snap = _n(te, "lag_snap_proxy_route_participation")
    te["blocking_te"] = snap.gt(0.70) & tprr.lt(med)
    rows = []
    for label, sub in (("te_all", te), ("blocking_te_high_snap_low_tprr", te[te["blocking_te"].fillna(False)])):
        use = sub[sub["pred_comp_t3"].notna() & sub["pred_comp_t2"].notna()]
        if use.empty:
            continue
        m3 = _metrics(use["next_ppg"], use["pred_comp_t3"])
        m2 = _metrics(use["next_ppg"], use["pred_comp_t2"])
        dmean, dlo, dhi = year_block_delta_ci(use, "pred_comp_t3", "pred_comp_t2")
        rows.append(
            {
                "group": label,
                "n": m3["n"],
                "tier3_mae": m3["mae"],
                "tier2_mae": m2["mae"],
                "delta_vs_tier3": dmean,
                "ci_low": dlo,
                "ci_high": dhi,
                "snap_gt_70_and_tprr_below_median": label != "te_all",
                "te_pass_block_excluded_in_tier2": False,
            }
        )
    return pd.DataFrame(rows)


def receiving_rb_test(oos: pd.DataFrame) -> pd.DataFrame:
    rb = oos[oos["pos"].eq("RB") & oos["prior_ppg"].notna() & oos["next_ppg"].notna()].copy()
    tgt = _n(rb, "lag_sum_targets") / _n(rb, "lag_games").replace(0, np.nan)
    car = _n(rb, "lag_sum_carries") / _n(rb, "lag_games").replace(0, np.nan)
    pds = _n(rb, "lag_pass_down_snap_share")
    recv = (tgt.gt(tgt.median()) if tgt.notna().any() else pd.Series(False, index=rb.index)) & (
        car.lt(car.median()) if car.notna().any() else True
    )
    if pds.notna().any():
        recv = recv | pds.gt(float(pds.median()))
    rb["receiving_rb"] = recv.fillna(False)
    rows = []
    for label, sub in (("rb_all", rb), ("receiving_rb", rb[rb["receiving_rb"]])):
        use = sub[sub["pred_comp_t3"].notna() & sub["pred_comp_t2"].notna()]
        if use.empty:
            continue
        m3 = _metrics(use["next_ppg"], use["pred_comp_t3"])
        m2 = _metrics(use["next_ppg"], use["pred_comp_t2"])
        dmean, dlo, dhi = year_block_delta_ci(use, "pred_comp_t3", "pred_comp_t2")
        rows.append(
            {
                "group": label,
                "n": m3["n"],
                "tier3_mae": m3["mae"],
                "tier2_mae": m2["mae"],
                "delta_vs_tier3": dmean,
                "ci_low": dlo,
                "ci_high": dhi,
            }
        )
    return pd.DataFrame(rows)


def write_feasibility(part_info: dict, diag: pd.DataFrame | None) -> Path:
    lines = [
        "# Route-tier feasibility",
        "",
        f"Generated {utc_now().isoformat()} for `{MODEL_VERSION}`.",
        "Production DraftScore / Spec A / slot policy / pick queue were not modified.",
        "",
        "## Scoring lock",
        f"Hash `{scoring_hash()}` matches `scoring.ppr_points` / `{REQUIRED_HASH}`.",
        "",
        "## Tier 1 — charted true routes",
        "**Not available in this repository.** No vendor file with per-player `is_true_route`, `route_type`, and `alignment` on every eligible receiver.",
        "",
        "NGS cached tables have `avg_separation`, YACOE (~12% lagged player-seasons) and RYOE (~4%). Those are tracking-adjacent residuals on *targeted* or *rushing* players, not route vs. block on every snap. They are **not** Tier 1.",
        "",
        "nflverse participation `route` is **the primary (targeted) receiver's route type** on that play (`CORNER`, `GO`, `SLANT`, …). It is not a roster of who ran a route vs blocked.",
        "",
        "FTN charting (nflverse `load_ftn_charting`, 2022+) is play-level (screen, RPO, motion) and does **not** list route-runners vs pass-blockers.",
        "",
        "Target schema when a charting vendor is licensed:",
        "",
        "```",
        "player_id, game_id, play_id, is_true_route, route_type, alignment, was_targeted",
        "```",
        "",
        "Route-type taxonomy (do not reverse-engineer from Tier 2/3):",
        "",
    ]
    for family, types in ROUTE_TYPE_TAXONOMY.items():
        lines.append(f"- **{family}:** {', '.join(types)}")
    lines += [
        "",
        "Required player-season aggregates once Tier 1 exists: " + ", ".join(TIER1_SEASON_AGGREGATES) + ".",
        "",
        "## Tier 2 — PBP / participation inferred routes",
        "",
        "### Cached `pbp_slim`",
        "63 columns. **No** `route`, `pass_block`, `was_pressure`, alignment, or offense-player list.",
        "Present: `receiver_player_id` (targeted player only), `qb_dropback`, `pass`, `sack`.",
        "**Cannot** build `is_route_inferred = eligible AND not pass-blocker` from `pbp_slim` alone.",
        "",
        "### nflverse `load_participation()` (2016+)",
        "`ingest.py` already called this inside `ingest_coverage_rates`, then **threw away** the player-play file after computing league single-high / two-high rates. Raw participation was not cached as a player-route table.",
        "",
        "Participation columns that exist: `offense_players`, `offense_positions`, `was_pressure` (QB pressure, not assignment), `route` (targeted receiver only). **No pass-block assignment column.**",
        "",
        "What we can build today (now ingested as `participation_dropbacks`): skill-position players on the field for a PBP dropback. Provenance:",
        "",
        "- `route_measurement_tier`: `pbp_participation_on_field`",
        "- `is_true_route_metric`: false",
        "- `te_pass_block_excluded`: false",
        "- `is_route_inferred`: on-field for a dropback at WR/TE/RB — **does not** distinguish blocking TEs/RBs from route-runners",
        "",
        "This is still better than `snap% × team_dropbacks` because it is dropback-specific on-field presence, not overall offensive snap rate assumed constant across run and pass.",
        "",
        f"Ingest status: available={part_info.get('available')} n_player_seasons={part_info.get('n_rows')} seasons={part_info.get('seasons')} error={part_info.get('error')}",
        "",
    ]
    if diag is not None and not diag.empty:
        lines.append("### Per-season diagnostics")
        lines.append("")
        show = diag.copy()
        keep = [c for c in ["season", "participation_plays", "dropbacks_in_pbp", "dropbacks_matched", "skill_on_field_rows", "route_nonempty_rate", "has_pass_block_col", "missing_week_rate", "missing_team_rate", "error"] if c in show.columns]
        lines.append(_df_md(show[keep]))
        lines.append("")
    lines += [
        "## Tier 3 — snap-percentage proxy (production today)",
        "`route_participation = offense_snap_pct`. `tprr` / `yprr` divide by `snap% × team_dropbacks`.",
        "Always labeled `snap_proxy`. TE/RB pass-blocking is **not** excluded.",
        "",
        "## Tier 4",
        "If snaps and participation are both missing, route fields stay **null**. Never zero-filled.",
        "",
        "## Highest-leverage unused ingest",
        "Participation was already downloaded for coverage rates and discarded. Caching player-season dropback-on-field rates is the zero-cost fix. It is **not** true route-vs-block for TE/RB.",
        "",
        "The next paid investment, if any, is charted true routes with as-of/PIT archives — not more coach flags.",
        "",
    ]
    path = OUTPUT_DIR / "route_tier_feasibility.md"
    path.write_text("\n".join(lines) + "\n")
    (REPORTS_DIR / "route_tier_feasibility.md").write_text("\n".join(lines) + "\n")
    return path


def _df_md(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return ""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for rec in df.itertuples(index=False):
        cells = []
        for v in rec:
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                cells.append("—")
            elif isinstance(v, float):
                cells.append(f"{v:.4f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _fmt(x, nd=3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:.{nd}f}"


def write_report(
    oos: pd.DataFrame,
    cmp: pd.DataFrame,
    cohorts: pd.DataFrame,
    ablation: pd.DataFrame,
    te_tab: pd.DataFrame,
    rb_tab: pd.DataFrame,
    curves: pd.DataFrame,
    folds: pd.DataFrame,
    part_info: dict,
    board_note: str,
) -> Path:
    def grab(model: str, pos: str, frame: pd.DataFrame | None = None) -> pd.Series:
        f = cmp if frame is None else frame
        hit = f[(f["model_name"] == model) & (f["pos"] == pos)]
        if hit.empty:
            return pd.Series(dtype=float)
        return hit.iloc[0]

    lines = [
        "# PPG v4 build and audit",
        "",
        f"Research-only `{MODEL_VERSION}`. Scoring hash `{scoring_hash()}`. Production Spec A, DraftScore, slot policy, overlay gate, and `ppr-engine pick` were **not** modified.",
        "",
        "## 1. Isolated PPG-only baseline (the number to beat)",
        "",
        "Target is next-season PPG when active. Predictor is prior-season PPG. Same player-seasons as the rest of the veteran table (walk-forward 2011–2025).",
        "",
        "| Position | n | MAE | RMSE | Spearman | R² |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pos in ["ALL", *SKILL_POSITIONS]:
        r = grab("prior_ppg_only", pos)
        if r.empty:
            continue
        lines.append(f"| {pos} | {int(r['n'])} | {_fmt(r['ppg_mae'])} | {_fmt(r['ppg_rmse'])} | {_fmt(r['ppg_spearman'])} | {_fmt(r['ppg_r2'])} |")
    lines += [
        "",
        "Season-total `prior_ppg × e_games` MAE 45.05 is a different metric (games mixed in). Do not compare PPG MAE to that number.",
        "",
        "## 2. Is Tier 2 route data available and was it unused?",
        "",
        f"nflverse `load_participation()` **was already ingested** for league coverage rates and **discarded** at the player-play level. Player-season dropback-on-field rates are now cached (`participation_dropbacks`): available={part_info.get('available')} n={part_info.get('n_rows')} seasons={part_info.get('seasons')}.",
        "",
        "**This is not blocker-excluded true routes.** Participation has no pass-block assignment. `route` is the targeted receiver only. Cached `pbp_slim` cannot fill that gap. See `output/route_tier_feasibility.md`.",
        "",
        "Tier 1 charted routes: **unavailable**. NGS sep/YACOE/RYOE are tracking residuals on a small subset, not `is_true_route`.",
        "",
        "## 3. Tier 3 → Tier 2 isolated PPG MAE (everything else held fixed)",
        "",
        "Controlled ablation: same shrinkage, same team budgets, same blend machinery. Only `projected_route_share` / TPRR denominator changes (snap%×dropbacks vs dropback-on-field).",
        "",
        "| Position | n | Tier 3 MAE | Tier 2 MAE | Δ (t2−t3) | 95% year-block CI |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for pos in ["RB", "WR", "TE"]:
        sub = ablation[(ablation["position"] == pos) & (ablation["cohort"] == "ALL") & (ablation["tier"] == "pbp_participation_on_field")]
        t3 = ablation[(ablation["position"] == pos) & (ablation["cohort"] == "ALL") & (ablation["tier"] == "snap_proxy")]
        if sub.empty or t3.empty:
            lines.append(f"| {pos} | — | — | — | — | unavailable |")
            continue
        s = sub.iloc[0]
        t = t3.iloc[0]
        ci = f"[{_fmt(s['ci_low'])}, {_fmt(s['ci_high'])}]"
        includes0 = (pd.notna(s["ci_low"]) and pd.notna(s["ci_high"]) and s["ci_low"] <= 0 <= s["ci_high"])
        note = " CI includes 0 — directionally suggestive, not proven" if includes0 else ""
        lines.append(f"| {pos} | {int(s['n'])} | {_fmt(t['ppg_mae'])} | {_fmt(s['ppg_mae'])} | {_fmt(s['delta_vs_tier3'])} | {ci}{note} |")
    lines += [
        "",
        "## 4. Full component + blend vs prior PPG",
        "",
        "| Position | prior MAE | blend t3 MAE | blend t2 MAE | prod e_ppg MAE | median w (t3) | median w (t2) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pos in ["ALL", *SKILL_POSITIONS]:
        a = grab("prior_ppg_only", pos)
        b = grab("component_blend_tier3", pos)
        c = grab("component_blend_tier2", pos)
        d = grab("prod_e_ppg_current", pos)
        if a.empty:
            continue
        lines.append(
            f"| {pos} | {_fmt(a['ppg_mae'])} | {_fmt(b.get('ppg_mae'))} | {_fmt(c.get('ppg_mae'))} | {_fmt(d.get('ppg_mae'))} | {_fmt(b.get('optimal_blend_weight_w'), 2)} | {_fmt(c.get('optimal_blend_weight_w'), 2)} |"
        )
    lines += [
        "",
        "If optimal `w` is 0 or ~0.1, the component model adds nothing on that position: keep prior PPG.",
        "",
        "## 5. Cohorts where the component model can beat prior PPG",
        "",
        "Rookies have no prior PPG. Fallback is train positional-mean PPG vs component volume from draft-round history × position-mean efficiency.",
        "",
        "| Cohort | Position | prior/fallback MAE | blend t3 | blend t2 | n |",
        "|---|---|---:|---:|---:|---:|",
    ]
    if not cohorts.empty:
        for coh in ["rookie", "veteran_role_change", "veteran_stable", "veteran_injury_return", "year2_3_wr", "rb_committee", "te_hierarchy", "qb_component"]:
            sub = cohorts[cohorts["cohort"] == coh]
            for pos in ["ALL", *SKILL_POSITIONS]:
                ss = sub[sub["pos"] == pos]
                if ss.empty:
                    continue
                prior = ss[ss["model_name"] == "prior_ppg_only"]
                b3 = ss[ss["model_name"] == "component_blend_tier3"]
                b2 = ss[ss["model_name"] == "component_blend_tier2"]
                if prior.empty:
                    continue
                n = int(prior.iloc[0]["n"])
                if n < 20:
                    continue
                lines.append(
                    f"| {coh} | {pos} | {_fmt(prior.iloc[0]['ppg_mae'])} | {_fmt(b3.iloc[0]['ppg_mae'] if not b3.empty else np.nan)} | {_fmt(b2.iloc[0]['ppg_mae'] if not b2.empty else np.nan)} | {n} |"
                )
    lines += ["", "## 6. TE blocking exclusion and receiving-RB tests", ""]
    if te_tab is not None and not te_tab.empty:
        lines.append(_df_md(te_tab))
        lines.append("")
        lines.append("Tier 2 still does **not** exclude pass-block snaps. If the blocking-TE subgroup does not improve more than TE overall, the mechanism (blocking contamination) is unproven with this proxy.")
        lines.append("")
    if rb_tab is not None and not rb_tab.empty:
        lines.append(_df_md(rb_tab))
        lines.append("")
    ngs = grab("ngs_residual_subset_only", "ALL")
    lines += [
        "## NGS residual subset",
        "",
        f"Covered n={int(ngs['n']) if not ngs.empty else 0}, MAE={_fmt(ngs.get('ppg_mae') if not ngs.empty else np.nan)}. Coverage is lagged sep/YACOE ~12% and RYOE ~4% of player-seasons — too small to re-rate a full draft board. Missing NGS is left null, never imputed.",
        "",
        "## 7. Verdict",
        "",
    ]
    ship_rows = []
    for pos in SKILL_POSITIONS:
        prior = grab("prior_ppg_only", pos)
        b3 = grab("component_blend_tier3", pos)
        b2 = grab("component_blend_tier2", pos)
        cands = [("prior_ppg_only", prior, "n/a")]
        if not b3.empty and pd.notna(b3.get("ppg_mae")):
            cands.append(("component_blend_tier3", b3, "snap_proxy"))
        if not b2.empty and pd.notna(b2.get("ppg_mae")):
            cands.append(("component_blend_tier2", b2, "pbp_participation_on_field"))
        best_name, best, tier = min(cands, key=lambda x: x[1]["ppg_mae"] if pd.notna(x[1].get("ppg_mae")) else np.inf)
        imp = float(prior["ppg_mae"] - best["ppg_mae"]) if pd.notna(best.get("ppg_mae")) else np.nan
        # Promotion: must beat prior on the position with a meaningful margin; w not ~0.
        w = best.get("optimal_blend_weight_w", 0)
        if best_name == "prior_ppg_only" or (pd.notna(w) and w <= 0.15) or (pd.notna(imp) and imp <= 0.02):
            decision = "keep prior PPG (research-only / reject v4)"
            best_name = "prior_ppg_only"
            best = prior
            tier = "n/a" if pos == "QB" else tier
            imp = 0.0
        else:
            decision = "research-only; not wired to production"
        ship_rows.append((pos, best_name, best.get("ppg_mae"), imp, tier if pos != "QB" else "n/a (volume-driven)", decision))
    lines += [
        "| Position | Best model | PPG MAE | Improvement vs prior_ppg_only | Route tier used | Ship decision |",
        "|---|---|---:|---:|---|---|",
    ]
    for row in ship_rows:
        lines.append(f"| {row[0]} | {row[1]} | {_fmt(row[2])} | {_fmt(row[3])} | {row[4]} | {row[5]} |")
    lines += [
        "",
        board_note,
        "",
        "ppg_v4 is **not** mixed into DraftScore. Keep `E[SeasonPPR] = E[PPG|active] × E[GamesActive]` with the existing `e_games` workstream. If nothing here beats prior PPG with a CI excluding zero, the engine should keep using **prior PPG × e_games** for veterans.",
        "",
        "Artifacts: `output/ppg_v4_model_comparison.csv`, `output/ppg_v4_cohort_results.csv`, `output/route_tier_ablation.csv`, `output/te_blocking_exclusion_test.csv`, `output/receiving_rb_route_tier_test.csv`, `output/ppg_v4_blend_weight_curves.csv`, `output/route_field_relabel_map.csv`, `output/route_tier_feasibility.md`.",
        "",
    ]
    path = REPORTS_DIR / "ppg_v4_build_and_audit.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def current_board_note(oos: pd.DataFrame, cmp: pd.DataFrame) -> str:
    """If any cohort is promotable, name current-board players who would change. Default: none."""
    return (
        "No production board swap. Current `board_2026.csv` `exp_ppg` / `ppg_prior` stay as they are. "
        "If a later gate promotes v4 for a named cohort only, re-score that cohort's `e_ppg` in a research board — not in `ppr-engine pick`."
    )


def run_ppg_v4() -> dict:
    ensure_dirs()
    h = confirm_scoring()
    print(f"  scoring hash {h} OK", flush=True)
    relabel = relabel_map_frame()
    relabel.to_csv(OUTPUT_DIR / "route_field_relabel_map.csv", index=False)
    print("  loading feature matrix…", flush=True)
    matrix = load_table("feature_matrix")
    hist, part_info = prepare_table(matrix)
    try:
        diag = load_table("participation_dropback_diagnostics")
    except FileNotFoundError:
        diag = pd.DataFrame()
    write_feasibility(part_info, diag if not diag.empty else None)
    print("  walk-forward component model…", flush=True)
    oos, meta = walk_forward(hist)
    folds = meta["folds"]
    base = isolated_prior_baseline(hist)
    print("  isolated prior PPG (veterans):", flush=True)
    print(base.to_string(index=False), flush=True)
    cmp = comparison_table(oos, folds)
    # Ensure required column names and order-ish
    cmp.to_csv(OUTPUT_DIR / "ppg_v4_model_comparison.csv", index=False)
    coh = cohort_table(oos, folds)
    coh.to_csv(OUTPUT_DIR / "ppg_v4_cohort_results.csv", index=False)
    ab = route_ablation(oos)
    ab.to_csv(OUTPUT_DIR / "route_tier_ablation.csv", index=False)
    te_tab = te_blocking_test(oos)
    te_tab.to_csv(OUTPUT_DIR / "te_blocking_exclusion_test.csv", index=False)
    rb_tab = receiving_rb_test(oos)
    rb_tab.to_csv(OUTPUT_DIR / "receiving_rb_route_tier_test.csv", index=False)
    curves = blend_curves(oos)
    curves.to_csv(OUTPUT_DIR / "ppg_v4_blend_weight_curves.csv", index=False)
    if not folds.empty:
        folds.to_csv(OUTPUT_DIR / "ppg_v4_fold_hyperparams.csv", index=False)
    if not meta["k_curves"].empty:
        meta["k_curves"].to_csv(OUTPUT_DIR / "ppg_v4_k_sensitivity.csv", index=False)
    oos_out = oos[
        [
            c
            for c in [
                "season",
                "player_id",
                "player_name",
                "pos",
                "team",
                "cohort",
                "next_ppg",
                "prior_ppg",
                "pred_comp_t3",
                "pred_comp_t2",
                "pred_blend_t3",
                "pred_blend_t2",
                "pred_prod_e_ppg",
                "pred_ngs_resid",
                "pred_rookie_fallback",
                "w_t3",
                "w_t2",
                "lag_snap_proxy_route_participation",
                "lag_pbp_inferred_route_share",
            ]
            if c in oos.columns
        ]
    ]
    oos_out.to_csv(OUTPUT_DIR / "ppg_v4_oos_predictions.csv", index=False)
    note = current_board_note(oos, cmp)
    path = write_report(oos, cmp, coh, ab, te_tab, rb_tab, curves, folds, part_info, note)
    print(f"  wrote {path}", flush=True)
    return {"scoring_hash": h, "n_oos": int(len(oos)), "participation": part_info, "report": str(path)}
