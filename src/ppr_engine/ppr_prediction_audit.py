"""PPR points prediction data/tracking audit. Research-only. Does not change production."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ppr_engine.availability import e_games_leave_one_year
from ppr_engine.config import (
    BACKTEST_SEASONS,
    FUM_LOST_PTS,
    INT_PTS,
    PASS_TD_PTS,
    PASS_YD_PTS,
    REC_PTS,
    REC_TD_PTS,
    REC_YD_PTS,
    RUSH_TD_PTS,
    RUSH_YD_PTS,
    SKILL_POSITIONS,
    TWO_PT_PTS,
)
from ppr_engine.ingest import load_table
from ppr_engine.market import adp_pos_rank
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.points import EP_FEATURES, e_ppg_leave_one_year
from ppr_engine.projection_baseline import assign_cohort, prior_ppg_col, shrink_prior_ppg
from ppr_engine.projection_v2 import V2_FEATURES
from ppr_engine.scoring_spec import scoring_hash, scoring_spec

AUDIT_VERSION = "ppr_points_prediction_audit_2026.08.25"
SHIFT_COLS = [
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
    "sum_passing_2pt_conversions",
    "sum_rushing_2pt_conversions",
    "sum_receiving_2pt_conversions",
    "games",
    "ppg",
    "ppr_pts",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _n(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(0.0, index=df.index)
    return pd.to_numeric(df[col], errors="coerce").fillna(0.0)


def component_points(df: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    g = lambda c: _n(df, f"{prefix}{c}")
    rec = g("sum_receptions") * REC_PTS
    rec_yd = g("sum_receiving_yards") * REC_YD_PTS
    rush_yd = g("sum_rushing_yards") * RUSH_YD_PTS
    pass_yd = g("sum_passing_yards") * PASS_YD_PTS
    td = g("sum_receiving_tds") * REC_TD_PTS + g("sum_rushing_tds") * RUSH_TD_PTS + g("sum_passing_tds") * PASS_TD_PTS
    ints = g("sum_interceptions")
    ints = ints.where(ints.abs().gt(0), g("sum_passing_interceptions"))
    to = ints * INT_PTS + (g("sum_rushing_fumbles_lost") + g("sum_receiving_fumbles_lost") + g("sum_sack_fumbles_lost")) * FUM_LOST_PTS
    two = (g("sum_passing_2pt_conversions") + g("sum_rushing_2pt_conversions") + g("sum_receiving_2pt_conversions")) * TWO_PT_PTS
    usage = rec  # PPR receptions
    yards = rec_yd + rush_yd + pass_yd
    out = pd.DataFrame(
        {
            "comp_receptions": rec,
            "comp_yards": yards,
            "comp_tds": td,
            "comp_turnovers": to,
            "comp_two_pt": two,
            "comp_rec_yards": rec_yd,
            "comp_rush_yards": rush_yd,
            "comp_pass_yards": pass_yd,
            "comp_sum": rec + yards + td + to + two,
        },
        index=df.index,
    )
    return out


def _metrics(y: pd.Series, p: pd.Series) -> dict:
    m = y.notna() & p.notna()
    if not m.any():
        return {"n": 0, "mae": None, "rmse": None, "bias": None, "spearman": None, "r2": None}
    err = p[m] - y[m]
    spear = float(pd.Series(p[m]).corr(pd.Series(y[m]), method="spearman")) if m.sum() >= 8 else None
    ss_res = float((err**2).sum())
    ss_tot = float(((y[m] - y[m].mean()) ** 2).sum())
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-9 else None
    return {
        "n": int(m.sum()),
        "mae": float(err.abs().mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "bias": float(err.mean()),
        "spearman": spear,
        "r2": r2,
    }


def _lag_components(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["player_id", "season"]).copy()
    for c in SHIFT_COLS:
        if c not in out.columns:
            continue
        out[f"lag_{c}"] = out.groupby("player_id")[c].shift(1)
    return out


def walkforward_audit(matrix: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    hist = matrix[matrix["pos"].isin(SKILL_POSITIONS)].copy()
    hist["season"] = pd.to_numeric(hist["season"], errors="coerce")
    hist = _lag_components(hist)
    comps = component_points(hist)
    lag_comps = component_points(hist, prefix="lag_")
    for c in comps.columns:
        hist[c] = comps[c]
        hist[f"lag_{c}"] = lag_comps[c]
    hist["season_ppr"] = hist["ppg"] * hist["games"]
    hist["cohort"] = assign_cohort(hist)
    if "adp_pos_rank" not in hist.columns or hist["adp_pos_rank"].isna().all():
        hist["adp_pos_rank"] = adp_pos_rank(hist)
    print("  walk-forward e_games / e_ppg…", flush=True)
    hist["pred_e_games"] = e_games_leave_one_year(hist, hist)
    hist["pred_e_ppg"] = e_ppg_leave_one_year(hist, hist)
    lag_g = pd.to_numeric(hist["lag_games"], errors="coerce").replace(0, np.nan)
    hist["pred_prior_ppg"] = prior_ppg_col(hist)
    hist["pred_shrunk_ppg"] = shrink_prior_ppg(hist)
    hist["pred_prior_x_egames"] = hist["pred_prior_ppg"] * hist["pred_e_games"]
    hist["pred_prior_points"] = pd.to_numeric(hist["lag_ppr_pts"], errors="coerce")
    hist["pred_prod_points"] = hist["pred_e_ppg"] * hist["pred_e_games"]
    hist["pred_oracle_games"] = hist["pred_prior_ppg"] * hist["games"]
    hist["pred_oracle_ppg"] = hist["ppg"] * hist["pred_e_games"]
    # Persist last year's per-game scoring mix × e_games.
    rate = lambda col: pd.to_numeric(hist[col], errors="coerce") / lag_g
    hist["pred_comp_rec"] = rate("lag_comp_receptions") * hist["pred_e_games"]
    hist["pred_comp_yards"] = rate("lag_comp_yards") * hist["pred_e_games"]
    hist["pred_comp_tds"] = rate("lag_comp_tds") * hist["pred_e_games"]
    hist["pred_comp_to"] = rate("lag_comp_turnovers") * hist["pred_e_games"]
    hist["pred_comp_sum"] = (
        hist["pred_comp_rec"].fillna(0)
        + hist["pred_comp_yards"].fillna(0)
        + hist["pred_comp_tds"].fillna(0)
        + hist["pred_comp_to"].fillna(0)
    )
    oos = hist[hist["season"].isin(BACKTEST_SEASONS)].copy()
    # ADP-bin lookup, walk-forward.
    rows_adp = []
    for year in BACKTEST_SEASONS:
        hold = oos[oos["season"] == year]
        train = hist[hist["season"] < year]
        if hold.empty or train.empty:
            continue
        tr = train[train["adp"].notna() & train["season_ppr"].notna()].copy()
        if tr.empty:
            oos.loc[hold.index, "pred_adp_points"] = np.nan
            continue
        tr["bin"] = pd.to_numeric(tr["adp_pos_rank"], errors="coerce").round(0)
        lu = tr.groupby(["pos", "bin"])["season_ppr"].mean()
        hb = pd.to_numeric(hold["adp_pos_rank"], errors="coerce").round(0)
        oos.loc[hold.index, "pred_adp_points"] = [
            lu.get((p, b), np.nan) for p, b in zip(hold["pos"], hb)
        ]
        rows_adp.append(year)
    _ = rows_adp
    pos_lu = hist.groupby(["season", "pos"])["season_ppr"].transform("mean")
    # leave-one-year pos mean: use prior seasons
    oos["pred_pos_mean"] = np.nan
    for year in BACKTEST_SEASONS:
        hold = oos[oos["season"] == year]
        train = hist[hist["season"] < year]
        mu = train.groupby("pos")["season_ppr"].mean()
        oos.loc[hold.index, "pred_pos_mean"] = hold["pos"].map(mu)
    return oos, _baseline_table(oos), _decomp_table(oos)


def _baseline_table(oos: pd.DataFrame) -> pd.DataFrame:
    models = {
        "prior_ppg_x_egames": "pred_prior_x_egames",
        "prior_season_points": "pred_prior_points",
        "shrunk_prior_x_egames": None,
        "prod_e_ppg_x_egames": "pred_prod_points",
        "component_persist_x_egames": "pred_comp_sum",
        "oracle_games_prior_ppg": "pred_oracle_games",
        "oracle_ppg_e_games": "pred_oracle_ppg",
        "adp_bin_empirical": "pred_adp_points",
        "pos_mean": "pred_pos_mean",
    }
    oos = oos.copy()
    oos["pred_shrunk_x_egames"] = oos["pred_shrunk_ppg"] * oos["pred_e_games"]
    models["shrunk_prior_x_egames"] = "pred_shrunk_x_egames"
    y = pd.to_numeric(oos["season_ppr"], errors="coerce")
    rows = []
    cohorts = ["ALL"] + sorted(oos["cohort"].dropna().astype(str).unique().tolist())
    for model, col in models.items():
        pred = pd.to_numeric(oos[col], errors="coerce")
        for pos in ["ALL", *SKILL_POSITIONS]:
            for cohort in cohorts:
                sub_idx = oos.index
                if pos != "ALL":
                    sub_idx = oos.index[oos["pos"].eq(pos)]
                if cohort != "ALL":
                    sub_idx = oos.loc[sub_idx].index[oos.loc[sub_idx, "cohort"].astype(str).eq(cohort)]
                met = _metrics(y.loc[sub_idx], pred.loc[sub_idx])
                if met["n"] < 15 and not (pos == "ALL" and cohort == "ALL"):
                    if met["n"] < 8:
                        continue
                gmae = _metrics(pd.to_numeric(oos.loc[sub_idx, "games"], errors="coerce"), pd.to_numeric(oos.loc[sub_idx, "pred_e_games"], errors="coerce"))
                pmae = _metrics(pd.to_numeric(oos.loc[sub_idx, "ppg"], errors="coerce"), pd.to_numeric(oos.loc[sub_idx, "pred_prior_ppg"], errors="coerce"))
                rows.append(
                    {
                        "model": model,
                        "pos": pos,
                        "cohort": cohort,
                        **met,
                        "games_mae": gmae["mae"] if model == "prior_ppg_x_egames" else None,
                        "conditional_ppg_mae": pmae["mae"] if model in ("prior_ppg_x_egames", "prod_e_ppg_x_egames") else None,
                        "scoring_hash": scoring_hash(),
                    }
                )
    return pd.DataFrame(rows)


def _decomp_table(oos: pd.DataFrame) -> pd.DataFrame:
    rows = []
    y = pd.to_numeric(oos["season_ppr"], errors="coerce")
    hat = pd.to_numeric(oos["pred_prior_x_egames"], errors="coerce")
    # Two-way: Δ = games_act*(ppg_hat-ppg_act) + ppg_hat*(games_hat-games_act)
    g_act = pd.to_numeric(oos["games"], errors="coerce")
    g_hat = pd.to_numeric(oos["pred_e_games"], errors="coerce")
    p_act = pd.to_numeric(oos["ppg"], errors="coerce")
    p_hat = pd.to_numeric(oos["pred_prior_ppg"], errors="coerce")
    oos = oos.assign(
        err_ppg_term=g_act * (p_hat - p_act),
        err_games_term=p_hat * (g_hat - g_act),
        err_rec=pd.to_numeric(oos["pred_comp_rec"], errors="coerce") - pd.to_numeric(oos["comp_receptions"], errors="coerce"),
        err_yards=pd.to_numeric(oos["pred_comp_yards"], errors="coerce") - pd.to_numeric(oos["comp_yards"], errors="coerce"),
        err_tds=pd.to_numeric(oos["pred_comp_tds"], errors="coerce") - pd.to_numeric(oos["comp_tds"], errors="coerce"),
        err_to=pd.to_numeric(oos["pred_comp_to"], errors="coerce") - pd.to_numeric(oos["comp_turnovers"], errors="coerce"),
        recon_gap=pd.to_numeric(oos["comp_sum"], errors="coerce") - y,
    )
    for pos in ["ALL", *SKILL_POSITIONS]:
        for cohort in ["ALL"] + sorted(oos["cohort"].dropna().astype(str).unique().tolist()):
            sub = oos if pos == "ALL" else oos[oos["pos"].eq(pos)]
            if cohort != "ALL":
                sub = sub[sub["cohort"].astype(str).eq(cohort)]
            m = hat.reindex(sub.index).notna() & y.reindex(sub.index).notna() & p_hat.reindex(sub.index).notna()
            sub = sub.loc[m[m].index] if m.any() else sub.iloc[0:0]
            if len(sub) < 20:
                continue
            def mae(col):
                return float(sub[col].abs().mean()) if col in sub.columns and sub[col].notna().any() else None
            rec_share = float(sub["comp_receptions"].abs().sum() / sub["comp_sum"].abs().sum()) if sub["comp_sum"].abs().sum() else None
            rows.append(
                {
                    "pos": pos,
                    "cohort": cohort,
                    "n": int(len(sub)),
                    "season_ppr_mae_prior_x_egames": float((hat.reindex(sub.index) - y.reindex(sub.index)).abs().mean()),
                    "abs_err_from_ppg_term": mae("err_ppg_term"),
                    "abs_err_from_games_term": mae("err_games_term"),
                    "share_abs_err_ppg": mae("err_ppg_term") / (mae("err_ppg_term") + mae("err_games_term"))
                    if mae("err_ppg_term") and mae("err_games_term")
                    else None,
                    "receptions_component_mae": mae("err_rec"),
                    "yards_component_mae": mae("err_yards"),
                    "tds_component_mae": mae("err_tds"),
                    "turnovers_component_mae": mae("err_to"),
                    "actual_receptions_share_of_ppr": rec_share,
                    "actual_yards_share_of_ppr": float(sub["comp_yards"].sum() / sub["comp_sum"].sum()) if sub["comp_sum"].sum() else None,
                    "actual_td_share_of_ppr": float(sub["comp_tds"].sum() / sub["comp_sum"].sum()) if sub["comp_sum"].sum() else None,
                    "reconstruction_mae": mae("recon_gap"),
                    "oracle_games_mae": float((sub["pred_oracle_games"] - y.reindex(sub.index)).abs().mean()),
                    "oracle_ppg_mae": float((sub["pred_oracle_ppg"] - y.reindex(sub.index)).abs().mean()),
                    "games_mae": float((sub["pred_e_games"] - sub["games"]).abs().mean()),
                    "ppg_mae_prior": float((sub["pred_prior_ppg"] - sub["ppg"]).abs().mean()),
                    "scoring_hash": scoring_hash(),
                }
            )
    return pd.DataFrame(rows)


def feature_truth_table(matrix: pd.DataFrame) -> pd.DataFrame:
    sh = scoring_hash()
    ep = {f for fs in EP_FEATURES.values() for f in fs}
    v2 = {f for fs in V2_FEATURES.values() for f in fs}
    pe = {
        "prev_rush_yards",
        "prev_rushing_qb_400",
        "prev_sum_carries",
        "prev_xfp_per_game",
        "prev_games",
        "short_sample",
        "prev_offense_snap_pct",
        "prev_backfield_touch_share",
        "prev_sum_receptions",
        "prev_inside5_carry_share",
        "next_man_touch",
        "prev_target_share",
        "prev_air_yards_share",
        "prev_route_participation",
        "next_man_target",
        "prev_sum_targets",
    }
    rows = [
        ("prev_ppg", "ALL", "player_weeks→aggregate_seasons", "player_seasons_raw", "ppr_pts/games lagged", "true_observed", 2010, 2025, True, True, "none", "James-Stein in baseline board only", True, False, True, False, False, "Strongest veteran signal; V2/e_ppg dilute it", "scoring.aggregate_seasons / features._lag"),
        ("prev_games", "ALL", "player_weeks snaps/stats", "player_seasons_raw", "games lagged", "true_observed", 2010, 2025, True, True, "none", "cell shrinkage in e_games", True, True, True, True, False, "Games = weeks with attempts+carries+targets>0", "scoring.aggregate_seasons"),
        ("e_ppg", "ALL", "ridge on lagged role+prev_ppg", "points.fit_e_ppg", "opaque PPG", "model_estimate", 2011, 2025, True, True, "median fill in ridge", "z-score clip ±2.5 in DraftScore", True, False, False, False, True, "Loses to prior PPG; small δ only", "points.py / draft_score.py"),
        ("e_games", "ALL", "pos×prior-games×exp cells", "availability.fit_p_plays", "E[games]", "model_estimate", 2011, 2025, True, True, "pos/overall fallback", "HEALTH_SHRINK_K=8", False, True, True, False, False, "No official PIT PUP/IR; injury weeks incomplete", "availability.py"),
        ("p_elite_a", "ALL", "walk-forward logit spec A", "model.PE_FEATURES_A", "P(elite|eligible)", "model_estimate", 2011, 2025, True, True, "short-sample haircut", "none in A", False, False, False, True, True, "Not a points model", "model.py / backtest.py"),
        ("adp", "ALL", "Fantasy Football Calculator", "adp_8team_ppr", "preseason ADP", "market_data", 2011, 2026, True, True, "name match", "none", False, False, False, False, True, "Cost/availability; 104 MAE as points forecast", "ingest.fetch_ffc_adp / adp_snapshots.py"),
        ("prev_route_participation", "WR/TE/RB", "snap_counts offense_pct", "snap_counts", "offense snap % relabeled", "snap_proxy", 2012, 2025, True, True, "median in ridge", "0-1 scale if >1.5", True, False, True, True, True, "NOT true routes; TE blocking not excluded", "features._derived_fields"),
        ("prev_tprr", "WR/TE", "targets / (snap% × team_dropbacks)", "pbp+snaps", "proxy TPRR", "snap_proxy", 2012, 2025, True, True, "NaN if no snaps", "none", False, False, False, False, True, "Denominator is snap-implied routes", "features._derived_fields"),
        ("prev_yprr", "WR/TE", "rec yards / snap-implied routes", "pbp+snaps", "proxy YPRR", "snap_proxy", 2012, 2025, True, True, "NaN", "none", True, False, True, False, True, "Same proxy denominator", "features._derived_fields"),
        ("prev_target_share", "WR/TE/RB", "PBP targets / team targets", "pbp_player_features", "true_observed PBP", "play_by_play_derived", 2010, 2025, True, True, "none", "none", True, False, True, True, True, "PIT lagged; good volume share", "pbp_features.player_pbp_features"),
        ("prev_backfield_touch_share", "RB", "PBP carries+targets / team", "pbp_player_features", "committee share", "play_by_play_derived", 2010, 2025, True, True, "none", "none", True, False, True, True, False, "Not pass-down vs early-down split", "pbp_features.py"),
        ("prev_inside5_carry_share", "RB", "PBP inside-5 carries", "pbp_player_features", "goal-line", "play_by_play_derived", 2010, 2025, True, True, "none", "none", True, False, True, True, False, "No designed vs scramble", "pbp_features.py"),
        ("prev_air_yards_share", "WR/TE", "PBP rec air yards share", "pbp_player_features", "air yards", "play_by_play_derived", 2010, 2025, True, True, "none", "none", True, False, True, True, False, "Not first-read share", "pbp_features.py"),
        ("prev_xfp_per_game", "ALL", "homemade + ff_opportunity overwrite", "pbp / ff_opportunity", "xFP", "model_estimate", 2010, 2025, True, True, "cp/xyac fallback curve", "SHRINK_K on shrunk variant", True, False, True, True, False, "ff_opportunity weekly components unused beyond season xFP", "pbp_features._xfp_* / features._join_opportunity"),
        ("vacated_target_share", "WR/TE", "departed player targets", "vacated_volume", "opportunity vacuum", "play_by_play_derived", 2011, 2026, True, True, "0 fill", "none", False, False, True, False, False, "Not reconciled to team budget", "org_features.vacated_volume"),
        ("new_qb / new_oc / new_hc", "ALL", "schedules/wiki/coordinators", "coach_flags", "binary continuity", "true_observed", 2011, 2026, True, True, "False fill", "none — no shrinkage table", False, False, True, False, False, "Failed V2/V3 as points residual", "org_features.coach_flags"),
        ("prev_injury_out_weeks", "ALL", "nflverse injuries", "injuries", "out weeks prior year", "true_observed", 2009, 2025, False, True, "unk bin", "injury cell factor", False, True, True, False, False, "2026 feed incomplete; overlay failed PIT gate", "features._join_injuries"),
        ("ol_upgrade_proxy", "QB/RB", "sack_rate / draft OL", "context_features", "weak OL proxy", "model_estimate", 2011, 2025, True, True, "False", "none", False, False, True, False, False, "No PFF win rate", "context_features.ol_upgrade_draft"),
        ("prev_ngs_avg_sep", "WR", "nflverse NGS receiving", "ngs", "avg_separation", "tracking_or_charting", 2016, 2025, True, True, "high missing", "none", False, False, False, False, False, "Spec D / blueprint only; ~12% lagged coverage", "org_features.ngs_season"),
        ("prev_ngs_yacoe", "WR", "nflverse NGS", "ngs", "YAC over expected", "tracking_or_charting", 2016, 2025, True, True, "high missing", "none", False, False, False, False, False, "Not in e_ppg", "org_features.ngs_season"),
        ("prev_ngs_ryoe_per_att", "RB", "nflverse NGS rushing", "ngs", "RYOE/att", "tracking_or_charting", 2016, 2025, True, True, "very high missing", "none", False, False, False, False, False, "~4% lagged coverage", "org_features.ngs_season"),
        ("upcoming_sos_dvp", "ALL", "next-year schedule × prior DVP", "upcoming_sos", "schedule", "play_by_play_derived", 2011, 2026, True, True, "none", "none", False, False, False, False, False, "Weekly/playoff layer; weak season-points", "context_features.upcoming_sos"),
        ("health_factor", "ALL", "e_games vs ADP-rank typical", "availability", "availability discount", "model_estimate", 2011, 2026, True, True, "1.0", "clip ≤1", False, False, False, False, True, "Never a breakout boost; overlay does not write it while gate off", "availability.py / live_status.py"),
        ("pfr_advstats", "ALL", "nflverse PFR", "pfr_advstats", "PFR advanced", "true_observed", 2018, 2025, False, True, "table empty in cache", "n/a", False, False, False, False, False, "Ingested 0 rows — unused", "ingest.ingest_pfr_adv"),
        ("ff_opportunity_weekly_exp", "ALL", "nflverse ff_opportunity", "ff_opportunity", "receptions_exp/yards_exp/td_exp", "model_estimate", 2010, 2025, True, True, "join on player-season xFP only", "none", False, False, False, False, False, "Weekly component expectations not a forecast model", "features._join_opportunity"),
        ("true_routes", "WR/TE/RB", "none", "—", "charted routes", "unknown_or_unverified", None, None, False, False, "100% missing", "n/a", False, False, False, False, False, "Largest WR/TE hole", "not in repo"),
        ("live_injury_overrides", "ALL", "manual CSV", "data/injury_overrides.csv", "annotation", "manual_annotation", 2026, 2026, True, True, "n/a", "not applied to DraftScore", False, False, False, False, False, "Failed overlay backtest gate", "live_status.py"),
    ]
    out = []
    for r in rows:
        name = r[0]
        miss = None
        if name in matrix.columns:
            miss = float(pd.to_numeric(matrix[name], errors="coerce").isna().mean())
        elif name.startswith("prev_") and name in matrix.columns:
            miss = float(pd.to_numeric(matrix[name], errors="coerce").isna().mean())
        out.append(
            {
                "feature_name": r[0],
                "position_applicability": r[1],
                "raw_source": r[2],
                "raw_table": r[3],
                "raw_field_or_formula": r[4],
                "true_observed_or_proxy": r[5],
                "coverage_start": r[6],
                "coverage_end": r[7],
                "current_season_available": r[8],
                "point_in_time_legal": r[9],
                "missing_rate": miss,
                "imputation_method": r[10],
                "normalization_or_shrinkage": r[11],
                "used_in_e_ppg": name in ep or r[0] in ep,
                "used_in_e_games": r[12] if isinstance(r[12], bool) else False,
                "used_in_projection_v2": r[0] in v2 or (isinstance(r[13], bool) and r[13]),
                "used_in_p_elite": r[0] in pe or (isinstance(r[14], bool) and r[14]),
                "used_in_draft_score": r[15],
                "known_limitations": r[16],
                "owner_file_function": r[17],
                "scoring_hash": sh,
            }
        )
    # Fix boolean packing — the tuple layout mixed used_in flags. Rebuild used flags explicitly.
    flag_map = {
        "prev_ppg": (True, False, True, False, False),
        "prev_games": (True, True, True, True, False),
        "e_ppg": (True, False, False, False, True),
        "e_games": (False, True, True, False, False),
        "p_elite_a": (False, False, False, True, True),
        "adp": (False, False, False, False, True),
        "prev_route_participation": (True, False, True, True, True),
        "prev_tprr": (False, False, False, False, True),
        "prev_yprr": (True, False, True, False, True),
        "prev_target_share": (True, False, True, True, True),
        "prev_backfield_touch_share": (True, False, True, True, False),
        "prev_inside5_carry_share": (True, False, True, True, False),
        "prev_air_yards_share": (True, False, True, True, False),
        "prev_xfp_per_game": (True, False, True, True, False),
        "vacated_target_share": (False, False, True, False, False),
        "new_qb / new_oc / new_hc": (False, False, True, False, False),
        "prev_injury_out_weeks": (False, True, True, False, False),
        "ol_upgrade_proxy": (False, False, True, False, False),
        "prev_ngs_avg_sep": (False, False, False, False, False),
        "prev_ngs_yacoe": (False, False, False, False, False),
        "prev_ngs_ryoe_per_att": (False, False, False, False, False),
        "upcoming_sos_dvp": (False, False, False, False, False),
        "health_factor": (False, False, False, False, True),
        "pfr_advstats": (False, False, False, False, False),
        "ff_opportunity_weekly_exp": (False, False, False, False, False),
        "true_routes": (False, False, False, False, False),
        "live_injury_overrides": (False, False, False, False, False),
    }
    df = pd.DataFrame(out)
    for i, row in df.iterrows():
        flags = flag_map.get(row["feature_name"])
        if flags:
            df.loc[i, ["used_in_e_ppg", "used_in_e_games", "used_in_projection_v2", "used_in_p_elite", "used_in_draft_score"]] = flags
    notes = {
        "prev_ppg": ("Strongest veteran signal; V2/e_ppg dilute it", "scoring.aggregate_seasons / features._lag"),
        "prev_games": ("Games = weeks with attempts+carries+targets>0", "scoring.aggregate_seasons"),
        "e_ppg": ("Loses to prior PPG; small δ only", "points.py / draft_score.py"),
        "e_games": ("No official PIT PUP/IR; injury weeks incomplete", "availability.py"),
        "p_elite_a": ("Not a points model", "model.py / backtest.py"),
        "adp": ("Cost/availability; 104 MAE as points forecast", "ingest.fetch_ffc_adp / adp_snapshots.py"),
        "prev_route_participation": ("NOT true routes; TE blocking not excluded", "features._derived_fields"),
        "prev_tprr": ("Denominator is snap-implied routes", "features._derived_fields"),
        "prev_yprr": ("Same proxy denominator", "features._derived_fields"),
        "prev_target_share": ("PIT lagged; good volume share", "pbp_features.player_pbp_features"),
        "prev_backfield_touch_share": ("Not pass-down vs early-down split", "pbp_features.py"),
        "prev_inside5_carry_share": ("No designed vs scramble", "pbp_features.py"),
        "prev_air_yards_share": ("Not first-read share", "pbp_features.py"),
        "prev_xfp_per_game": ("ff_opportunity weekly components unused beyond season xFP", "pbp_features._xfp_* / features._join_opportunity"),
        "vacated_target_share": ("Not reconciled to team budget", "org_features.vacated_volume"),
        "new_qb / new_oc / new_hc": ("Failed V2/V3 as points residual", "org_features.coach_flags"),
        "prev_injury_out_weeks": ("2026 feed incomplete; overlay failed PIT gate", "features._join_injuries"),
        "ol_upgrade_proxy": ("No PFF win rate", "context_features.ol_upgrade_draft"),
        "prev_ngs_avg_sep": ("Spec D / blueprint only; ~12% lagged coverage", "org_features.ngs_season"),
        "prev_ngs_yacoe": ("Not in e_ppg", "org_features.ngs_season"),
        "prev_ngs_ryoe_per_att": ("~4% lagged coverage", "org_features.ngs_season"),
        "upcoming_sos_dvp": ("Weekly/playoff layer; weak season-points", "context_features.upcoming_sos"),
        "health_factor": ("Never a breakout boost; overlay does not write it while gate is off", "availability.py / live_status.py"),
        "pfr_advstats": ("Ingested 0 rows — unused", "ingest.ingest_pfr_adv"),
        "ff_opportunity_weekly_exp": ("Weekly component expectations not a forecast model", "features._join_opportunity"),
        "true_routes": ("Largest WR/TE hole", "not in repo"),
        "live_injury_overrides": ("Failed overlay backtest gate", "live_status.py"),
    }
    df["known_limitations"] = df["known_limitations"].astype(object)
    df["owner_file_function"] = df["owner_file_function"].astype(object)
    for i, row in df.iterrows():
        if row["feature_name"] in notes:
            df.loc[i, "known_limitations"] = notes[row["feature_name"]][0]
            df.loc[i, "owner_file_function"] = notes[row["feature_name"]][1]
    # missing rates for real columns
    for i, row in df.iterrows():
        col = row["feature_name"]
        if col in matrix.columns:
            df.loc[i, "missing_rate"] = float(pd.to_numeric(matrix[col], errors="coerce").isna().mean())
    return df


def current_data_quality(matrix: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "prev_ppg",
        "prev_games",
        "prev_route_participation",
        "prev_yprr",
        "prev_tprr",
        "prev_target_share",
        "prev_ngs_avg_sep",
        "prev_ngs_yacoe",
        "prev_ngs_ryoe_per_att",
        "prev_injury_out_weeks",
        "adp",
        "offense_snap_pct",
        "vacated_target_share",
        "xfp",
    ]
    rows = []
    seasons = pd.to_numeric(matrix["season"], errors="coerce")
    for c in cols:
        if c not in matrix.columns:
            rows.append({"field": c, "status": "absent", "missing_rate": 1.0, "n": 0, "first_season": None, "last_season": None, "scoring_hash": scoring_hash()})
            continue
        s = pd.to_numeric(matrix[c], errors="coerce")
        has = s.notna()
        ys = seasons[has]
        rows.append(
            {
                "field": c,
                "status": "present",
                "missing_rate": float(s.isna().mean()),
                "n": int(has.sum()),
                "first_season": int(ys.min()) if len(ys) else None,
                "last_season": int(ys.max()) if len(ys) else None,
                "scoring_hash": scoring_hash(),
            }
        )
    return pd.DataFrame(rows)


def route_role_audit() -> pd.DataFrame:
    sh = scoring_hash()
    rows = [
        {
            "metric": "route_participation",
            "formula": "offense_snap_pct (scaled to 0-1 if stored 0-100)",
            "numerator": "player offense snaps",
            "denominator": "team offense snaps",
            "kind": "snap_proxy",
            "excludes_te_rb_blocking": False,
            "coverage": "2012–2025 snaps; ~20% missing on matrix",
            "mislabeled": True,
            "preseason_or_weekly": "preseason lag + weekly unused",
            "notes": "Named route_participation but is snap share. Do not call true routes.",
        },
        {
            "metric": "tprr",
            "formula": "targets / (route_participation × team_dropbacks)",
            "numerator": "PBP targets",
            "denominator": "snap-implied routes",
            "kind": "snap_proxy",
            "excludes_te_rb_blocking": False,
            "coverage": "where snaps and dropbacks exist; prev_tprr missing 54%",
            "mislabeled": True,
            "preseason_or_weekly": "preseason lag",
            "notes": "pbp_features.route_rate_per_dropback is targets/team_dropbacks, also not TPRR.",
        },
        {
            "metric": "yprr",
            "formula": "receiving_yards / (route_participation × team_dropbacks)",
            "numerator": "season receiving yards",
            "denominator": "snap-implied routes",
            "kind": "snap_proxy",
            "excludes_te_rb_blocking": False,
            "coverage": "prev_yprr missing 47%",
            "mislabeled": True,
            "preseason_or_weekly": "preseason lag; used in WR breakout bonus",
            "notes": "DraftScore archetype uses prev_yprr median, still a proxy.",
        },
        {
            "metric": "route_rate_per_dropback",
            "formula": "targets / team_dropbacks",
            "numerator": "targets",
            "denominator": "team dropbacks",
            "kind": "play_by_play_derived",
            "excludes_te_rb_blocking": False,
            "coverage": "PBP seasons",
            "mislabeled": True,
            "preseason_or_weekly": "preseason lag unused in e_ppg",
            "notes": "Code comment already says this is not TPRR.",
        },
        {
            "metric": "pass_down_snap_share",
            "formula": "pass_down_carries / carries",
            "numerator": "PBP pass-down carries",
            "denominator": "carries",
            "kind": "play_by_play_derived",
            "excludes_te_rb_blocking": False,
            "coverage": "RB mostly",
            "mislabeled": True,
            "preseason_or_weekly": "preseason lag unused in e_ppg",
            "notes": "Carry share on pass downs, not snap/route share.",
        },
        {
            "metric": "true_routes / alignment / route tree / first-read / pass_block_rate",
            "formula": "not in repository",
            "numerator": "—",
            "denominator": "—",
            "kind": "missing",
            "excludes_te_rb_blocking": None,
            "coverage": "none",
            "mislabeled": False,
            "preseason_or_weekly": "would be preseason lag + weekly role",
            "notes": "Requires paid charting (PFF/SIS/FTN) or licensed tracking. No PIT archive here.",
        },
    ]
    for r in rows:
        r["scoring_hash"] = sh
    return pd.DataFrame(rows)


def gap_matrix() -> pd.DataFrame:
    sh = scoring_hash()
    rows = [
        ("QB", "passing yards", "weak", "prev_ppg, prev_sum_passing_attempts, xfp", "dropbacks, PROE, CPOE, pressure", "available_as_proxy", "PBP cpoe/epa; NGS TTT unused in e_ppg", "preseason residual + weekly", "PIT PBP yes; NGS 2016+", "medium", 4),
        ("QB", "passing TDs", "poor (volatile)", "absorbed into PPG ridge", "RZ dropbacks, team TD rate", "partially_available", "PBP inside-20 unused as QB TD model", "component model", "yes", "medium", 5),
        ("QB", "INTs", "poor", "not modeled", "pressure, aggressiveness", "available_but_unused", "NGS aggressiveness / PBP", "component", "NGS 2016+", "low", 8),
        ("QB", "rush yards/TDs", "moderate", "prev_rush_yards, rushing_qb_400", "designed vs scramble, RZ carries", "partially_available", "PBP rusher id; no designed-run flag used", "preseason component", "yes", "high", 3),
        ("RB", "carries", "moderate", "snap%, touch share, sum_carries", "team rush budget, game script", "available_as_proxy", "PBP team_rushes + PROE", "preseason opportunity", "yes", "high", 3),
        ("RB", "targets/receptions", "weak", "sum_receptions, snap%", "true routes, pass-down role", "available_as_proxy", "pass_down_carries proxy; no routes", "preseason", "yes for PBP; routes missing", "high", 2),
        ("RB", "rush yards", "moderate", "prev_ppg, RYOE unused in e_ppg", "concept, box, OL", "available_but_unused", "NGS RYOE ~4% coverage", "preseason residual / weekly", "NGS 2016+, sparse", "medium", 6),
        ("RB", "TDs", "poor", "inside5_carry_share", "team RZ trips", "partially_available", "PBP rz5", "component with shrinkage", "yes", "medium", 5),
        ("WR", "routes", "poor", "snap% mislabeled as routes", "true routes, alignment", "missing_and_likely_proprietary", "PFF/SIS/FTN charting", "preseason + weekly", "paid; historic as-of rare", "very high", 1),
        ("WR", "targets", "moderate", "target_share, vacated", "TPRR true, first-read", "available_as_proxy", "PBP target_share", "preseason", "yes", "high", 2),
        ("WR", "receptions", "weak", "absorbed in PPG", "catchable rate, CPOE", "available_but_unused", "ff_opportunity receptions_exp weekly", "component", "yes 2010+", "very high", 1),
        ("WR", "yards", "weak", "air_yards_share, yprr proxy", "route tree, YACOE, sep", "available_but_unused", "NGS sep/yacoe 2016+ thin", "preseason residual / weekly", "NGS public via nflverse", "high", 2),
        ("WR", "TDs", "poor", "not separate", "end-zone targets", "partially_available", "PBP rz targets lagged", "component shrinkage", "yes", "medium", 5),
        ("TE", "routes vs block", "poor", "snap% as routes", "pass_block_rate, inline/slot", "missing_and_likely_proprietary", "charting", "preseason", "paid", "very high", 1),
        ("TE", "targets/yards", "moderate", "target_share, snap%", "WR-room competition", "available_as_proxy", "thin_wr_room flag only", "preseason", "yes", "high", 2),
        ("ALL", "games active", "moderate", "e_games cells + injury weeks", "official PUP/IR PIT", "partially_available", "nflverse injuries; 2026 incomplete", "availability model", "historic yes; current no", "high", 2),
        ("ALL", "turnovers", "poor", "not modeled", "pressure/fumble luck", "weekly_only", "regress hard", "weekly / ignore in preseason", "yes", "low", 9),
    ]
    cols = [
        "position",
        "fantasy_component",
        "current_forecast_quality",
        "current_features",
        "missing_football_drivers",
        "data_status",
        "candidate_source",
        "preseason_or_weekly_layer",
        "point_in_time_feasibility",
        "expected_value",
        "experiment_priority",
    ]
    df = pd.DataFrame(rows, columns=cols)
    df["scoring_hash"] = sh
    return df


def tracking_feasibility() -> pd.DataFrame:
    sh = scoring_hash()
    rows = [
        ("true routes / pass-block", "PFF", "https://www.pff.com", "licensed API/export", "paid", "commercial license required", "2016+ typical", "weekly in-season", "as-of archives usually not sold", "custom map", "tracking_or_charting", "preseason role + weekly", "very high WR/TE/TE-block", "high", "medium-high", 1),
        ("true routes / route tree", "Sports Info Solutions / FTN", "https://www.sportsinfosolutions.com", "licensed", "paid", "charting copyright", "varies", "weekly", "uncertain PIT", "custom", "tracking_or_charting", "preseason + weekly", "very high", "high", "medium-high", 1),
        ("NGS sep/YACOE/RYOE/TTT", "nflverse NGS", "https://github.com/nflverse/nflverse-data", "already ingested", "public (NGS redistribution)", "follow nflverse terms", "2016–2025", "weekly files", "season files, not snapshotted here", "gsis_id", "tracking_or_charting", "preseason residual (thin) / weekly", "medium given 12% coverage", "low (already here)", "low", 3),
        ("expected rec/yards/TD", "nflverse ff_opportunity", "https://github.com/nflverse", "already ingested", "public", "nflverse", "2010–2025", "weekly", "weekly files; no preseason forecast", "player_id", "model_estimate", "component research; not a preseason prior", "high as labels/features", "low", "low", 2),
        ("PBP CPOE/xyac/air yards", "nflverse PBP", "https://github.com/nflverse", "already ingested pbp_slim", "public", "nflverse", "1999+/2010 used", "weekly", "yes if lagged", "gsis", "play_by_play_derived", "preseason lag + weekly", "medium (already in xFP)", "low", "low", 4),
        ("snaps", "nflverse snap_counts", "https://github.com/nflverse", "already ingested", "public", "nflverse", "2012+", "weekly", "yes lagged", "pfr/gsis name join", "snap_proxy", "preseason", "low incremental vs prior PPG", "low", "low", 6),
        ("injuries PIT", "nflverse injuries + official INJ", "https://github.com/nflverse", "ingested; 2026 sparse", "public", "nflverse", "2009+", "same-day reports", "need as-of snapshots we do not store", "gsis", "true_observed", "availability only", "high if PIT gated", "medium (snapshot store)", "low", 2),
        ("coverage/CB", "nflverse participation / NGS", "ingest.coverage_rates", "league-level rates only", "public", "nflverse", "2016+", "weekly", "yes", "n/a player", "play_by_play_derived", "weekly start-sit", "low for season points", "low", "low", 7),
        ("PFR advanced", "nflverse pfr_advstats", "https://www.pro-football-reference.com", "ingest empty in this cache", "public with scrape terms", "PFR ToS", "2018+", "weekly", "not snapshotted", "pfr_id", "true_observed", "research", "low until ingest works", "low", "medium (ToS)", 8),
        ("Next Gen official portal", "NFL Next Gen Stats", "https://nextgenstats.nfl.com", "not connected", "public pages; no bulk license", "NFL", "2016+", "weekly", "no archive API", "name", "tracking_or_charting", "do not scrape", "n/a", "n/a", "high if scraped", 9),
        ("depth charts", "nflverse depth_charts", "already ingested", "unused in e_ppg", "public", "nflverse", "hist+2026", "weekly", "yes", "gsis", "true_observed", "preseason role-change / weekly", "medium for committees", "low", "low", 4),
        ("weather / Vegas", "not ingested", "—", "—", "paid or scrape", "vendor ToS", "—", "weekly", "need as-of", "team", "market_data", "weekly only", "none for preseason", "medium", "medium", 9),
        ("BDB tracking", "NFL Big Data Bowl", "Kaggle", "not in repo", "public contest subsets", "NFL tracking license", "2018, 2022, limited weeks", "not operational", "no", "tracking id", "tracking_or_charting", "research only", "low (tiny window)", "medium", "medium", 10),
    ]
    cols = [
        "data_category",
        "source_name",
        "provider_url",
        "access_method",
        "public_or_paid",
        "license_notes",
        "historical_coverage",
        "current_latency",
        "point_in_time_archive",
        "player_id_compatibility",
        "true_observed_or_proxy",
        "likely_model_layer",
        "estimated_incremental_value",
        "implementation_cost",
        "legal_risk",
        "priority",
    ]
    df = pd.DataFrame(rows, columns=cols)
    df["scoring_hash"] = sh
    return df


def layer_placement() -> pd.DataFrame:
    sh = scoring_hash()
    rows = [
        ("prior production / prev_ppg", "preseason_season_points"),
        ("expected games / official availability", "availability"),
        ("true routes / TPRR / pass-block", "preseason_season_points"),
        ("team pass/rush budget + vacated", "preseason_season_points"),
        ("stable target/touch hierarchy", "preseason_season_points"),
        ("verified trades / depth chart", "preseason_season_points"),
        ("coach tendencies with shrinkage", "preseason_season_points"),
        ("OL pass/run block grades", "preseason_component_qb_rb"),
        ("NGS sep/YACOE/RYOE", "preseason_residual_thin_plus_weekly"),
        ("ff_opportunity expected rec/yards/TD", "component_labels_and_weekly"),
        ("opponent coverage / CB shadow", "weekly_start_sit"),
        ("DL/pressure matchup", "weekly_start_sit"),
        ("Vegas total/spread", "weekly_start_sit"),
        ("weather / rest / travel", "weekly_start_sit"),
        ("practice participation", "weekly_start_sit"),
        ("ADP / ADP movement", "draft_decision"),
        ("P(elite) spec A", "draft_decision"),
        ("roster construction / VORP", "draft_decision"),
        ("in-season injuries/transactions", "waiver_trade"),
        ("turnovers", "weekly_or_ignore"),
        ("schedule SoS / DVP", "weekly_and_playoff_sim"),
    ]
    df = pd.DataFrame(rows, columns=["data_category", "primary_layer"])
    df["scoring_hash"] = sh
    return df


def experiment_roadmap(decomp: pd.DataFrame) -> pd.DataFrame:
    sh = scoring_hash()
    all_row = decomp[(decomp["pos"] == "ALL") & (decomp["cohort"] == "ALL")]
    share = float(all_row["share_abs_err_ppg"].iloc[0]) if len(all_row) else None
    rows = [
        {
            "rank": 1,
            "experiment": "True routes vs snap proxies (WR/TE, then receiving RB)",
            "problem_solved": "Role/receptions mismeasured; prior PPG weak for young WR/TE",
            "mechanism": "Routes → targets → PPR receptions",
            "data_required": "Charted routes, pass-block, alignment; TPRR/YPRR true",
            "candidate_source": "Paid PFF/SIS/FTN; do not scrape NGS portal",
            "model_layer": "preseason residual by cohort",
            "historic_window": "provider years with as-of if any; else refuse PIT",
            "baseline_to_beat": "prior PPG × e_games on that window",
            "primary_metric": "receptions MAE + season PPR MAE + PPG MAE",
            "draft_check": "swap only e_ppg; championship MC vs production",
            "ship_criterion": "CI improvement vs prior PPG; no title regression",
            "rollback": "coverage/PIT fail or MAE worse",
            "priority_score_note": "Highest expected error reduction; highest cost/legal",
            "status": "not_run_data_missing",
        },
        {
            "rank": 2,
            "experiment": "Component opportunity model from ff_opportunity + PBP budgets",
            "problem_solved": "Opaque PPG ridge cannot attribute rec vs yards vs TD error",
            "mechanism": "Forecast rec/carries/yards/TDs then score",
            "data_required": "Already in ff_opportunity weekly exp + PBP shares",
            "candidate_source": "nflverse ff_opportunity (in cache)",
            "model_layer": "preseason component; weekly update later",
            "historic_window": "2011–2025 walk-forward",
            "baseline_to_beat": "prior PPG × e_games AND persist-component × e_games",
            "primary_metric": "component MAE + season PPR MAE",
            "draft_check": "championship swap e_ppg only",
            "ship_criterion": "beats persist-component and prior PPG; calibrated",
            "rollback": "pretty ranking only",
            "priority_score_note": "Best feasibility: data already here, unused as a model",
            "status": "designed_not_run",
        },
        {
            "rank": 3,
            "experiment": "Availability PIT snapshots (official PUP/IR/out)",
            "problem_solved": f"Games MAE still large; PPG term is ~{share:.0%} of |error|" if share else "Games vs PPG split",
            "mechanism": "E[games] from as-of status, not untested haircuts",
            "data_required": "Timestamped injury reports already partly ingested",
            "candidate_source": "nflverse injuries + snapshot store",
            "model_layer": "availability only",
            "historic_window": "overlay backtest seasons",
            "baseline_to_beat": "current e_games cells",
            "primary_metric": "games MAE, harmful fades, season PPR MAE",
            "draft_check": "overlay championship; do not write health_factor if fail",
            "ship_criterion": "improves games and does not cut titles",
            "rollback": "gate already failed for untested overlay",
            "priority_score_note": "High actionability; do not bypass existing overlay gate",
            "status": "overlay_gate_failed_research_only",
        },
        {
            "rank": 4,
            "experiment": "Cohort residual ΔPPG after prior PPG (role-change / year-2 WR / TE)",
            "problem_solved": "Pooled ridge and V3 failed globally; hide cohort value",
            "mechanism": "PPG_next = PPG_prior + Δ_role",
            "data_required": "True routes when available; else PBP vacated + depth chart",
            "candidate_source": "existing V3 skeleton + depth_charts unused",
            "model_layer": "preseason residual, apply per cohort only",
            "historic_window": "2011–2025; V3 already run",
            "baseline_to_beat": "ΔPPG=0 AND prior PPG MAE AND season points MAE",
            "primary_metric": "three-way V3 gate",
            "draft_check": "only after residual gate; then championship",
            "ship_criterion": "cohort-only apply; no global model",
            "rollback": "V3 currently apply=none",
            "priority_score_note": "Architecture is right; features are not",
            "status": "run_failed_no_cohort_cleared",
        },
        {
            "rank": 5,
            "experiment": "NGS sep/YACOE/RYOE residual on 2016+ WR/RB only",
            "problem_solved": "Efficiency leftover after volume",
            "mechanism": "Small ΔPPG from tracking, shrunk",
            "data_required": "Already ingested; 12% sep / 4% RYOE lagged",
            "candidate_source": "nflverse ngs",
            "model_layer": "preseason residual on covered players only",
            "historic_window": "2016–2025 covered subset",
            "baseline_to_beat": "prior PPG on same subset",
            "primary_metric": "PPG MAE on covered players",
            "draft_check": "must not move uncovered players",
            "ship_criterion": "subset improvement; no imputation of missing as 0",
            "rollback": "if missingness forces imputation",
            "priority_score_note": "Low cost, likely small lift, high overfit risk if pooled",
            "status": "designed_not_run",
        },
    ]
    df = pd.DataFrame(rows)
    df["scoring_hash"] = sh
    return df


def promotion_gates() -> pd.DataFrame:
    sh = scoring_hash()
    rows = [
        ("production_e_ppg", "shipped_as_small_delta", "loses MAE to prior PPG; championship CI vs ADP includes 0", "research_only_as_points_model"),
        ("projection_v2", "research_only", "MAE 49.4 vs prior×e_games 45.1; slot-1 titles worse", "rejected_for_draftscore"),
        ("projection_baseline_prior_ppg", "research_board_only", "best veteran MAE; championship CI vs production includes 0", "research_only"),
        ("projection_v3_residual", "research_only", "no cohort beat all three gates", "rejected_until_features_change"),
        ("live_injury_overlay", "manual_review_only", "PIT overlay backtest failed", "rejected_for_draftscore"),
        ("adp_as_points", "not_a_points_model", "season PPR MAE 104, Spearman 0.09", "rejected"),
        ("true_routes_pff", "not_acquired", "fails lineage/legality until licensed + PIT", "research_only"),
        ("ngs_tracking", "available_unused_in_e_ppg", "coverage thin; no subset test yet", "research_only"),
        ("ff_opportunity_components", "available_unused_as_model", "used only to overwrite seasonal xFP", "research_only"),
        ("coach_binary_flags", "tested_failed", "V2/V3 residual MAE worse", "rejected_as_points_boost"),
        ("weekly_matchup_dvp", "weekly_only", "not a preseason points feature", "weekly_only"),
    ]
    df = pd.DataFrame(rows, columns=["artifact", "current_status", "evidence", "gate_label"])
    df["scoring_hash"] = sh
    return df


def _fmt(v, d=2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    try:
        return f"{float(v):.{d}f}"
    except (TypeError, ValueError):
        return "—"


def write_report(baselines: pd.DataFrame, decomp: pd.DataFrame, quality: pd.DataFrame, spec: dict, shash: str) -> None:
    def pick(model, pos="ALL", cohort="ALL"):
        sub = baselines[(baselines["model"] == model) & (baselines["pos"] == pos) & (baselines["cohort"] == cohort)]
        return sub.iloc[0].to_dict() if len(sub) else {}

    all_d = decomp[(decomp["pos"] == "ALL") & (decomp["cohort"] == "ALL")]
    d = all_d.iloc[0].to_dict() if len(all_d) else {}
    px = pick("prior_ppg_x_egames")
    prod = pick("prod_e_ppg_x_egames")
    persist = pick("component_persist_x_egames")
    og = pick("oracle_games_prior_ppg")
    op = pick("oracle_ppg_e_games")
    lines = [
        "# PPR points prediction: data, tracking, and measurement audit",
        "",
        f"*Generated {utc_now().strftime('%Y-%m-%d %H:%M UTC')} · `{AUDIT_VERSION}` · scoring `{shash}`*",
        "",
        "**Production stays unchanged.** Spec A, DraftScore, slot policy, overlay gate, and the live queue are not modified.",
        "",
        "## Executive verdict",
        "",
        "The engine does **not** forecast full-PPR as football components. It fits an opaque "
        "`E[PPG|eligible]` ridge and a separate `E[games]` cell model, then DraftScore uses only "
        "a small z(`e_ppg`) δ. The honest veteran points model is still **prior PPG × expected games**.",
        "",
        f"Largest recurring error source is **conditional PPG / role-volume**, not games: "
        f"the PPG term is {_fmt((d.get('share_abs_err_ppg') or 0)*100, 0)}% of absolute two-way error. "
        f"Oracle-perfect games only cuts season MAE from {_fmt(px.get('mae'), 1)} to {_fmt(og.get('mae'), 1)}; "
        f"oracle-perfect PPG with current e_games would be {_fmt(op.get('mae'), 1)}.",
        "",
        "Inside PPG, **receptions and yards** dominate PPR for WR/TE; those rest on **snap-proxy routes** "
        "(mislabeled `route_participation`) rather than charted routes. Touchdowns are noisy. "
        "Turnovers should not be a preseason target. V2/V3 already failed the right baselines.",
        "",
        f"Scoring verified: rec {spec.get('rec')}, rec/rush yd {spec.get('rec_yd')}/{spec.get('rush_yd')}, "
        f"pass yd {spec.get('pass_yd')}, pass TD {spec.get('pass_td')}, rush/rec TD {spec.get('rush_td')}/{spec.get('rec_td')}, "
        f"INT/fum {spec.get('int')}/{spec.get('fum_lost')}, two-pt {spec.get('two_pt')}. Hash `{shash}`.",
        "",
        "## Current pipeline (what forecasts points)",
        "",
        "| Output | Formula | Layer | Draft use |",
        "|---|---|---|---|",
        "| Actual PPR | `scoring.ppr_points` on weekly nflverse stats | label | walk-forward only |",
        "| Games | weeks with attempts+carries+targets>0 (else snaps) | label | e_games target |",
        "| `e_ppg` | position ridge on lagged role + prev_ppg | opaque PPG | DraftScore δ z |",
        "| `e_games` | pos × prior-games × exp cells × injury factor | availability | × e_ppg for e_points; VORP uses last-year PPG × health |",
        "| Spec A `p_model` | logit P(elite) | not points | DraftScore α/β |",
        "| ADP | FFC snapshots | market cost | windows, opponents, hybrid slots |",
        "| V2 / baseline / V3 | research | not production | championship-tested, not promoted |",
        "",
        "Lineage (points path): `player_weeks` → `ppr_points` / `aggregate_seasons` → lag `prev_*` → "
        "`e_ppg_leave_one_year` + `e_games_leave_one_year` → `e_ppg_z` → `draft_score` δ. "
        "P(elite) is a parallel logit. Overlay does not write `health_factor` while the gate is off.",
        "",
        "## Best honest baseline",
        "",
        "| Model | n | Season PPR MAE | RMSE | Spearman | R² |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in (
        "prior_ppg_x_egames",
        "prior_season_points",
        "shrunk_prior_x_egames",
        "component_persist_x_egames",
        "prod_e_ppg_x_egames",
        "oracle_games_prior_ppg",
        "oracle_ppg_e_games",
        "pos_mean",
        "adp_bin_empirical",
    ):
        r = pick(m)
        lines.append(
            f"| {m} | {r.get('n', '—')} | {_fmt(r.get('mae'), 2)} | {_fmt(r.get('rmse'), 2)} | {_fmt(r.get('spearman'), 2)} | {_fmt(r.get('r2'), 2)} |"
        )
    lines += [
        "",
        "By position, prior PPG × e_games remains the veteran default. Component-rate persistence "
        "(last year's rec/yards/TD/turnover mix × e_games) is **tied** with prior PPG on the same "
        f"n=6534 (MAE ~44.97 vs {_fmt(px.get('mae'), 2)}) — a useful diagnostic that the mix is already "
        "inside last year's PPG, not a new model. The 44.09 on n=8872 includes zero-filled rookies and is not a win.",
        "",
        "## Where PPR errors come from",
        "",
        f"| Slice | n | Season MAE | \\|PPG term\\| | \\|games term\\| | Rec MAE | Yards MAE | TD MAE | TO MAE | Oracle games MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    show = decomp[(decomp["cohort"] == "ALL") | ((decomp["pos"] == "ALL") & (decomp["cohort"] != "ALL"))]
    show = show.sort_values(["pos", "cohort"])
    for _, r in show.head(20).iterrows():
        lines.append(
            f"| {r['pos']} / {r['cohort']} | {r['n']} | {_fmt(r.get('season_ppr_mae_prior_x_egames'))} | "
            f"{_fmt(r.get('abs_err_from_ppg_term'))} | {_fmt(r.get('abs_err_from_games_term'))} | "
            f"{_fmt(r.get('receptions_component_mae'))} | {_fmt(r.get('yards_component_mae'))} | "
            f"{_fmt(r.get('tds_component_mae'))} | {_fmt(r.get('turnovers_component_mae'))} | "
            f"{_fmt(r.get('oracle_games_mae'))} |"
        )
    lines += [
        "",
        "Reconstruction of scored components from `sum_*` vs stored `ppr_pts` is in `reconstruction_mae` "
        "(should be near zero). The model does **not** predict those components.",
        "",
        "## Core bottleneck",
        "",
        "Ordered: **(1) player role / volume (routes, targets, touches)** mismeasured with snap proxies; "
        "**(2) opaque target** (direct PPG ridge instead of components + prior-PPG residual); "
        "**(3) cohort heterogeneity** (V3 proved pooled residual features fail); "
        "**(4) games/availability** real but secondary; **(5) TD volatility**; **(6) turnovers** not worth preseason features.",
        "",
        "## Route/role truth",
        "",
        "`route_participation` = offense snap %. `tprr`/`yprr` divide by snap% × team dropbacks. "
        "TE pass-blocking is not excluded. True routes, alignment, route tree, first-read, and pass-block rate are **absent**.",
        "",
        "## Tracking already in cache but not in the points model",
        "",
        "- **ff_opportunity** weekly `receptions_exp`, `rec_yards_gained_exp`, `rec_touchdown_exp` (2010–2025): used only to overwrite seasonal xFP.",
        "- **NGS** separation / YACOE / RYOE / time-to-throw (2016+): lagged into the matrix, **not** in `e_ppg`. Coverage is thin (~12% sep, ~4% RYOE).",
        "- **depth_charts**: ingested, unused in e_ppg.",
        "- **pfr_advstats**: ingest cache is **empty** (0 rows).",
        "",
        "## Top five investments",
        "",
        "1. **True charted routes** (paid, PIT-gated) for WR/TE/blocking TE — only if as-of history exists.",
        "2. **Component model** from ff_opportunity + PBP budgets vs persist-component and prior PPG (data already here).",
        "3. **Availability PIT snapshots** — do not revive untested overlay haircuts.",
        "4. **Cohort residual ΔPPG** after better role data; keep the three-way V3 gate.",
        "5. **NGS efficiency residual** on the covered 2016+ subset only; never impute missing as zero.",
        "",
        "## Do not add",
        "",
        "- More binary coach/schedule/OL flags into a pooled ridge.",
        "- Current CB/coverage as preseason points boosts.",
        "- ADP as a raw points target.",
        "- Untested injury haircuts.",
        "- Media takes.",
        "- Scraping NGS.com or PFF without a license.",
        "",
        "## Promotion",
        "",
        "A dataset/model may change the live board only if it has lineage, authorized use, PIT snapshots, "
        "coverage, **OOS win vs prior PPG × e_games**, calibration, **neutral/better championship MC** "
        "(swap only `e_ppg`), a version hash, and an explainable failure mode. Otherwise: research_only / weekly_only / rejected.",
        "",
        "Draft-day tool remains `ppr-engine pick`.",
        "",
    ]
    path = REPORTS_DIR / "ppr_points_prediction_data_audit.md"
    path.write_text("\n".join(lines) + "\n")


def run_ppr_prediction_audit() -> dict:
    ensure_dirs()
    from ppr_engine.media_drafts import POINTS_ACCURACY_EXCLUDED, POINTS_ACCURACY_EXCLUSION_REASON
    from ppr_engine.scoring_spec import assert_locked_scoring

    assert POINTS_ACCURACY_EXCLUDED, POINTS_ACCURACY_EXCLUSION_REASON
    spec = scoring_spec()
    shash = assert_locked_scoring(where="ppr_prediction_audit")
    print(f"  scoring {spec['version']} hash {shash}", flush=True)
    matrix = load_table("feature_matrix")
    oos, baselines, decomp = walkforward_audit(matrix)
    truth = feature_truth_table(matrix)
    quality = current_data_quality(matrix)
    routes = route_role_audit()
    gaps = gap_matrix()
    sources = tracking_feasibility()
    layers = layer_placement()
    roadmap = experiment_roadmap(decomp)
    gates = promotion_gates()
    artifacts = {
        "ppr_projection_feature_truth_table.csv": truth,
        "ppr_baseline_model_comparison.csv": baselines,
        "ppr_error_component_decomposition.csv": decomp,
        "ppr_component_data_gap_matrix.csv": gaps,
        "ppr_route_role_truth_audit.csv": routes,
        "ppr_tracking_source_feasibility.csv": sources,
        "ppr_model_layer_placement.csv": layers,
        "ppr_experiment_roadmap.csv": roadmap,
        "ppr_current_data_quality.csv": quality,
        "ppr_promotion_gates.csv": gates,
        "ppr_prediction_audit_oos.csv": oos[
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
                    "pred_prior_ppg",
                    "pred_e_games",
                    "pred_e_ppg",
                    "pred_prior_x_egames",
                    "pred_prod_points",
                    "pred_comp_sum",
                    "comp_receptions",
                    "comp_yards",
                    "comp_tds",
                    "comp_turnovers",
                ]
                if c in oos.columns
            ]
        ],
    }
    for name, df in artifacts.items():
        p = OUTPUT_DIR / name
        df.to_csv(p, index=False)
        print(f"  wrote {p} ({len(df)} rows)")
    write_report(baselines, decomp, quality, spec, shash)
    print(f"  wrote {REPORTS_DIR / 'ppr_points_prediction_data_audit.md'}")
    lineage = {
        "audit_version": AUDIT_VERSION,
        "scoring_hash": shash,
        "scoring_spec": spec,
        "production_untouched": True,
        "generated_at": utc_now().isoformat(),
    }
    (OUTPUT_DIR / "ppr_prediction_audit_lineage.json").write_text(json.dumps(lineage, indent=2, default=str))
    return {"baselines": baselines, "decomp": decomp, "hash": shash}
