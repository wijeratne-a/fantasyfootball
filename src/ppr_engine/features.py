"""Build the lagged player-season feature matrix used for correlation and 2026 scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ppr_engine.config import (
    APPLY_SEASON,
    RB_CARRY_WOP,
    RB_TARGET_WOP,
    SEASONS,
    SHORT_SAMPLE_GAMES,
    SHRINK_K,
    WOPR_AIR_YARDS_W,
    WOPR_TARGET_W,
)
from ppr_engine.context_features import (
    ol_upgrade_draft,
    qb_identity,
    role_floor_and_interactions,
    trade_flags,
    upcoming_sos,
)
from ppr_engine.ingest import ingest_coordinators, ingest_injuries, load_table, save_table
from ppr_engine.names import attach_adp, norm_name
from ppr_engine.org_features import (
    coach_flags,
    draft_capital,
    ngs_season,
    qb_environment,
    roster_primary,
    snap_features,
    vacated_volume,
)
from ppr_engine.pbp_features import attach_rb_volume_shares, player_pbp_features, team_environment
from ppr_engine.sample import tag_samples
from ppr_engine.scheme_era import attach_league_scheme, era_interactions, season_pos_z
from ppr_engine.scoring import aggregate_seasons, canon_pos


LAG_FEATURES = [
    "ppg",
    "games",
    "target_share",
    "air_yards_share",
    "tprr",
    "route_participation",
    "yprr",
    "rz20_targets",
    "rz10_targets",
    "rz5_targets",
    "rz5_carries",
    "inside5_carry_share",
    "two_min_share",
    "backfield_touch_share",
    "rb_carry_share",
    "rb_target_share",
    "rush_share",
    "pass_down_snap_share",
    "route_rate_per_dropback",
    "snap_proxy_route_participation",
    "snap_proxy_routes",
    "snap_proxy_tprr",
    "snap_proxy_yprr",
    "snap_proxy_route_rate_per_dropback",
    "fpoe",
    "xfp",
    "xfp_per_game",
    "fp_per_dropback",
    "dropbacks",
    "wopr",
    "weighted_opp",
    "weighted_opp_per_game",
    "rush_yards_per_game",
    "pass_attempts_per_game",
    "wopr_shrunk",
    "xfp_per_game_shrunk",
    "weighted_opp_per_game_shrunk",
    "rush_yards_per_game_shrunk",
    "pass_attempts_per_game_shrunk",
    "target_share_shrunk",
    "yac_per_rec",
    "explosive_play_rate",
    "ngs_ryoe_per_att",
    "ngs_yacoe",
    "ngs_avg_sep",
    "rush_yards",
    "sum_rushing_yards",
    "sum_passing_yards",
    "sum_targets",
    "sum_receptions",
    "sum_carries",
    "sum_passing_attempts",
    "offense_snap_pct",
    "proe_pp",
    "pace_plays_per_game",
    "sack_rate",
    "hit_rate",
    "rush_epa",
    "pass_epa",
    "implied_total_mean",
    "sos_dvp_ppg",
    "playoff_dvp_ppg",
    "vacated_target_share",
    "vacated_touch_share",
    "draft_round",
    "draft_overall",
    "career_year",
    "years_exp",
    "league_single_high_rate",
    "league_two_high_rate",
    "league_pass_rate",
    "league_air_yards_per_att",
    "rush_yards_z",
    "sum_carries_z",
    "sum_receptions_z",
    "sum_targets_z",
    "xfp_per_game_z",
    "injury_out_weeks",
    "injury_any_weeks",
]

LAG_BOOLS = [
    "new_hc",
    "new_oc",
    "new_dc",
    "new_qb",
    "qb_upgrade_proxy",
    "ol_upgrade_proxy",
    "thin_wr_room",
    "year_2_or_3",
    "rushing_qb_400",
]


def build_feature_matrix() -> pd.DataFrame:
    weeks = load_table("player_weeks")
    seasons = aggregate_seasons(weeks)
    save_table("player_seasons_raw", seasons)

    try:
        adp = load_table("adp_8team_ppr")
    except FileNotFoundError:
        adp = pd.DataFrame()
    try:
        players = load_table("players")
    except FileNotFoundError:
        players = pd.DataFrame()
    seasons = attach_adp(seasons, adp, players)
    seasons = tag_samples(seasons)

    pbp = load_table("pbp_slim")
    pbp_feats = player_pbp_features(pbp)
    team_env = team_environment(pbp)
    save_table("pbp_player_features", pbp_feats)
    save_table("team_environment", team_env)

    seasons = seasons.merge(
        pbp_feats.drop(columns=["team", "pbp_name"], errors="ignore"),
        on=["season", "player_id"],
        how="left",
        suffixes=("", "_pbp"),
    )
    seasons = seasons.merge(team_env, on=["season", "team"], how="left", suffixes=("", "_team"))

    # Snaps → route participation proxy: offense snap % on a pass-heavy team ≈ opportunity.
    try:
        snaps = load_table("snap_counts")
        snap_f = snap_features(snaps)
        # Snap tables are often PFR-id keyed. Join by name+season+pos when gsis missing.
        seasons = _join_snaps(seasons, snap_f)
    except FileNotFoundError:
        snap_f = pd.DataFrame()

    try:
        ngs = load_table("ngs")
        ngs_f = ngs_season(ngs)
        if not ngs_f.empty:
            seasons = seasons.merge(ngs_f, on=["season", "player_id"], how="left")
    except FileNotFoundError:
        pass

    try:
        rosters = load_table("rosters")
        rp = roster_primary(rosters)
        save_table("rosters_primary", rp)
        seasons = seasons.merge(
            rp[["player_id", "season", "years_exp", "entry_year", "roster_name"]],
            on=["player_id", "season"],
            how="left",
        )
        vac = vacated_volume(seasons, rp)
        save_table("vacated_volume", vac)
        seasons = seasons.merge(vac, on=["season", "team", "pos"], how="left")
    except FileNotFoundError:
        rp = pd.DataFrame()

    try:
        coaches = load_table("coaches")
        cf = coach_flags(coaches)
        save_table("coach_flags", cf)
        seasons = seasons.merge(cf, on=["season", "team"], how="left")
    except FileNotFoundError:
        cf = pd.DataFrame()

    qb_env = qb_environment(seasons)
    save_table("qb_environment", qb_env)
    seasons = seasons.merge(
        qb_env[["season", "team", "starter_qb_id", "starter_qb_name", "new_qb"]],
        on=["season", "team"],
        how="left",
        suffixes=("", "_qbenv"),
    )

    try:
        draft = load_table("draft_picks")
        dc = draft_capital(draft)
        save_table("draft_capital", dc)
        seasons = seasons.merge(dc, on="player_id", how="left")
    except FileNotFoundError:
        dc = pd.DataFrame()

    seasons = _derived_fields(seasons)
    seasons = _join_injuries(seasons)
    seasons = _schedule_dvp(seasons, weeks)
    seasons = _join_opportunity(seasons)
    seasons = _add_opportunity_levels(seasons)
    try:
        coverage = load_table("coverage_rates")
    except FileNotFoundError:
        coverage = pd.DataFrame()
    seasons = attach_league_scheme(seasons, pbp, coverage)
    seasons = season_pos_z(seasons)
    seasons = _attach_context_tables(seasons)
    seasons = _lag(seasons)
    seasons = _next_man_and_sample(seasons)
    seasons = _opportunity_deltas(seasons)
    seasons = era_interactions(seasons)
    seasons = ol_upgrade_draft(seasons)
    seasons = role_floor_and_interactions(seasons)
    save_table("feature_matrix", seasons)
    return seasons


def _attach_context_tables(seasons: pd.DataFrame) -> pd.DataFrame:
    """Upcoming SoS, trades, coordinators, and starter-QB prior quality."""
    out = seasons
    try:
        dvp = load_table("dvp_by_defense")
        sched = load_table("schedules")
        sos = upcoming_sos(sched, dvp)
        save_table("upcoming_sos", sos)
        out = out.merge(sos, on=["season", "team", "pos"], how="left")
    except FileNotFoundError:
        out["upcoming_sos_dvp"] = np.nan

    try:
        trades = load_table("trades")
        players = load_table("players")
        player_tr, team_tr = trade_flags(trades, players, out)
        save_table("trade_flags", player_tr)
        out = out.merge(player_tr, on=["season", "player_id"], how="left")
        out["acquired_via_trade"] = out.get("acquired_via_trade", False)
        if isinstance(out["acquired_via_trade"], pd.Series):
            out["acquired_via_trade"] = out["acquired_via_trade"].fillna(False).astype(bool)
        out = out.merge(team_tr, on=["season", "team", "pos"], how="left")
        # silent-fill-ok: team-pos grain; no trade-acquired volume row means 0 share
        _trade = pd.to_numeric(out.get("trade_acquired_share"), errors="coerce")
        _source_row_found = _trade.notna()
        out["trade_acquired_share"] = _trade.where(_source_row_found, 0.0)
        if "trade_acquired_share_incomplete" in out.columns:
            out["trade_acquired_share_incomplete"] = (
                out["trade_acquired_share_incomplete"].fillna(False).astype(bool)
            )
        else:
            out["trade_acquired_share_incomplete"] = False
    except FileNotFoundError:
        out["acquired_via_trade"] = False
        out["trade_acquired_share"] = 0.0

    try:
        coords = load_table("coordinators")
    except FileNotFoundError:
        coords = ingest_coordinators(refresh=False)
    if coords is not None and not coords.empty:
        c = coords.copy()
        c["season"] = pd.to_numeric(c["season"], errors="coerce")
        c["team"] = c["team"].astype(str).str.upper()
        c = c.sort_values(["team", "season"])
        c["prev_oc"] = c.groupby("team")["oc"].shift(1)
        c["prev_dc"] = c.groupby("team")["dc"].shift(1)
        c["new_oc"] = c["oc"].notna() & c["prev_oc"].notna() & (c["oc"] != c["prev_oc"])
        c["new_dc"] = c["dc"].notna() & c["prev_dc"].notna() & (c["dc"] != c["prev_dc"])
        keep = [x for x in ["season", "team", "oc", "dc", "new_oc", "new_dc"] if x in c.columns]
        out = out.merge(c[keep], on=["season", "team"], how="left", suffixes=("", "_coord"))
        for col in ("oc", "dc", "new_oc", "new_dc"):
            alt = f"{col}_coord"
            if alt in out.columns:
                out[col] = out[alt].where(out[alt].notna(), out.get(col))
        out["new_oc"] = out.get("new_oc", False)
        out["new_dc"] = out.get("new_dc", False)
        if isinstance(out["new_oc"], pd.Series):
            out["new_oc"] = out["new_oc"].fillna(False).astype(bool)
            out["new_dc"] = out["new_dc"].fillna(False).astype(bool)
    else:
        out["new_dc"] = False

    try:
        qb_env = load_table("qb_environment")
        out = qb_identity(out, qb_env)
    except FileNotFoundError:
        out["qb_prior_pass_epa"] = np.nan
    return out


def _join_snaps(seasons: pd.DataFrame, snap_f: pd.DataFrame) -> pd.DataFrame:
    if snap_f.empty:
        return seasons
    # Direct id join first.
    out = seasons.merge(
        snap_f[["season", "player_id", "offense_snap_pct"]].rename(
            columns={"player_id": "snap_join_id", "offense_snap_pct": "offense_snap_pct_id"}
        ),
        left_on=["season", "player_id"],
        right_on=["season", "snap_join_id"],
        how="left",
    )
    out = out.drop(columns=["snap_join_id"], errors="ignore")
    # Name join fallback.
    if "snap_name" in snap_f.columns:
        sf = snap_f.copy()
        sf["name_norm"] = sf["snap_name"].map(norm_name)
        sf["pos_n"] = sf.get("snap_pos", pd.Series(index=sf.index)).map(
            lambda p: canon_pos(p) or (str(p).upper() if pd.notna(p) else None)
        )
        sf = sf.dropna(subset=["name_norm"])
        sf = sf.sort_values("offense_snap_pct", ascending=False).drop_duplicates(
            ["season", "name_norm", "pos_n"], keep="first"
        )
        out["name_norm"] = out["player_name"].map(norm_name)
        out = out.merge(
            sf[["season", "name_norm", "pos_n", "offense_snap_pct"]].rename(
                columns={"pos_n": "pos", "offense_snap_pct": "offense_snap_pct_name"}
            ),
            on=["season", "name_norm", "pos"],
            how="left",
        )
    out["offense_snap_pct"] = out.get("offense_snap_pct_id")
    if "offense_snap_pct_name" in out.columns:
        out["offense_snap_pct"] = out["offense_snap_pct"].fillna(out["offense_snap_pct_name"])
    return out


def _derived_fields(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["rush_yards"] = pd.to_numeric(out.get("sum_rushing_yards"), errors="coerce")
    if "rush_yards" in out.columns:
        out["rushing_qb_400"] = (out["pos"] == "QB") & (out["rush_yards"].fillna(0) >= 400)
    else:
        out["rushing_qb_400"] = False

    # Route participation proxy: offense snap % (0-1). If stored as 0-100, scale.
    osp = pd.to_numeric(out.get("offense_snap_pct"), errors="coerce")
    out["route_participation"] = np.where(osp > 1.5, osp / 100.0, osp)

    # TPRR: targets per route. Routes ≈ offense snaps on dropbacks ≈ route_participation * team_dropbacks.
    routes = out["route_participation"] * pd.to_numeric(out.get("team_dropbacks"), errors="coerce")
    out["tprr"] = pd.to_numeric(out.get("targets"), errors="coerce") / routes.replace(0, np.nan)
    rec_yards = pd.to_numeric(out.get("sum_receiving_yards"), errors="coerce")
    if rec_yards.isna().all():
        rec_yards = pd.to_numeric(out.get("rec_yards"), errors="coerce")
    out["yprr"] = rec_yards / routes.replace(0, np.nan)
    from ppr_engine.route_labels import attach_snap_proxy_aliases

    out = attach_snap_proxy_aliases(out)

    gp = pd.to_numeric(out.get("games"), errors="coerce").replace(0, np.nan)
    out["xfp_per_game"] = pd.to_numeric(out.get("xfp"), errors="coerce") / gp
    drops = pd.to_numeric(out.get("dropbacks"), errors="coerce").replace(0, np.nan)
    out["fp_per_dropback"] = pd.to_numeric(out.get("ppr_pts"), errors="coerce") / drops
    out["fpoe"] = pd.to_numeric(out.get("ppr_pts"), errors="coerce") - pd.to_numeric(
        out.get("xfp"), errors="coerce"
    )
    two_min = pd.to_numeric(out.get("two_min_targets"), errors="coerce").fillna(0) + pd.to_numeric(
        out.get("two_min_carries"), errors="coerce"
    ).fillna(0)
    vol = pd.to_numeric(out.get("targets"), errors="coerce").fillna(0) + pd.to_numeric(
        out.get("carries"), errors="coerce"
    ).fillna(0)
    out["two_min_share"] = two_min / vol.replace(0, np.nan)

    # Pass-down snap share proxy: pass_down carries / carries for RBs; else NaN.
    out["pass_down_snap_share"] = pd.to_numeric(out.get("pass_down_carries"), errors="coerce") / pd.to_numeric(
        out.get("carries"), errors="coerce"
    ).replace(0, np.nan)

    out["career_year"] = pd.to_numeric(out.get("season"), errors="coerce") - pd.to_numeric(
        out.get("entry_year"), errors="coerce"
    ) + 1
    out["year_2_or_3"] = out["career_year"].isin([2, 3])

    # OL upgrade proxy: sack_rate improved vs prior team-season (filled after lag).
    out["sack_rate"] = pd.to_numeric(out.get("sack_rate"), errors="coerce")
    out["proe_pp"] = pd.to_numeric(out.get("proe_pp", out.get("pass_oe_mean")), errors="coerce")

    # Thin WR room: team had < 2 WRs with target_share >= 15% (computed below).
    wr = out[out["pos"] == "WR"].copy()
    wr["ts"] = pd.to_numeric(wr.get("target_share"), errors="coerce")
    wr_counts = (
        wr[wr["ts"] >= 0.15].groupby(["season", "team"]).size().rename("wr_with_15pct").reset_index()
    )
    out = out.merge(wr_counts, on=["season", "team"], how="left")
    # silent-fill-ok: groupby only emits teams with a 15% WR; NaN means 0 such WRs
    _wr15 = pd.to_numeric(out["wr_with_15pct"], errors="coerce")
    _source_row_found = _wr15.notna()
    out["thin_wr_room"] = _wr15.where(_source_row_found, 0) <= 1
    out = attach_rb_volume_shares(out)

    out["new_hc"] = out.get("new_hc", False)
    out["new_oc"] = out.get("new_oc", False)
    out["new_dc"] = out.get("new_dc", False)
    out["new_qb"] = out.get("new_qb", False)
    if isinstance(out["new_hc"], pd.Series):
        out["new_hc"] = out["new_hc"].fillna(False).astype(bool)
        out["new_oc"] = out["new_oc"].fillna(False).astype(bool)
        out["new_dc"] = out.get("new_dc", pd.Series(False, index=out.index))
        if isinstance(out["new_dc"], pd.Series):
            out["new_dc"] = out["new_dc"].fillna(False).astype(bool)
        out["new_qb"] = out["new_qb"].fillna(False).astype(bool)
    return out


def _join_opportunity(seasons: pd.DataFrame) -> pd.DataFrame:
    """ffverse expected-points models — better xFP/FPOE when present (still not PFF)."""
    try:
        opp = load_table("ff_opportunity")
    except FileNotFoundError:
        return seasons
    if opp.empty or "player_id" not in opp.columns:
        return seasons
    seasons = seasons.copy()
    seasons["season"] = pd.to_numeric(seasons["season"], errors="coerce")
    seasons["player_id"] = seasons["player_id"].astype(str)
    opp = opp.copy()
    opp["season"] = pd.to_numeric(opp["season"], errors="coerce")
    opp["player_id"] = opp["player_id"].astype(str)
    g = opp.groupby(["season", "player_id"], dropna=False)
    agg = g.agg(
        rec_attempt_ff=("rec_attempt", "sum") if "rec_attempt" in opp.columns else ("player_id", "size"),
        rec_attempt_team_ff=("rec_attempt_team", "sum") if "rec_attempt_team" in opp.columns else ("player_id", "size"),
        xfp_ff=("total_fantasy_points_exp", "sum") if "total_fantasy_points_exp" in opp.columns else ("player_id", "size"),
        fpoe_ff=("total_fantasy_points_diff", "sum") if "total_fantasy_points_diff" in opp.columns else ("player_id", "size"),
    ).reset_index()
    out = seasons.merge(agg, on=["season", "player_id"], how="left")
    if "xfp_ff" in out.columns:
        out["xfp"] = pd.to_numeric(out["xfp_ff"], errors="coerce").fillna(out.get("xfp"))
        gp = pd.to_numeric(out.get("games"), errors="coerce").replace(0, float("nan"))
        out["xfp_per_game"] = out["xfp"] / gp
    if "fpoe_ff" in out.columns:
        out["fpoe"] = pd.to_numeric(out["fpoe_ff"], errors="coerce").fillna(out.get("fpoe"))
    return out


def _schedule_dvp(seasons: pd.DataFrame, weeks: pd.DataFrame) -> pd.DataFrame:
    """In-season DVP (PPG allowed to the position) and weeks 15-17 subset."""
    out = seasons.copy()
    from ppr_engine.scoring import score_weeks

    w = score_weeks(weeks)
    if "opponent_team" not in w.columns:
        out["sos_dvp_ppg"] = np.nan
        out["playoff_dvp_ppg"] = np.nan
        return out
    w = w.rename(columns={"opponent_team": "opp"})
    dvp = (
        w.dropna(subset=["opp", "pos"])
        .groupby(["season", "opp", "pos"], dropna=False)["ppr_pts"]
        .mean()
        .rename("dvp_ppg")
        .reset_index()
        .rename(columns={"opp": "defteam"})
    )
    save_table("dvp_by_defense", dvp)
    realized = (
        w.dropna(subset=["player_id", "opp", "pos"])
        .merge(dvp, left_on=["season", "opp", "pos"], right_on=["season", "defteam", "pos"], how="left")
        .groupby(["season", "player_id"], dropna=False)["dvp_ppg"]
        .mean()
        .rename("sos_dvp_ppg_realized")
        .reset_index()
    )
    playoff_w = w[pd.to_numeric(w["week"], errors="coerce").between(15, 17)]
    playoff = (
        playoff_w.dropna(subset=["player_id", "opp", "pos"])
        .merge(dvp, left_on=["season", "opp", "pos"], right_on=["season", "defteam", "pos"], how="left")
        .groupby(["season", "player_id"], dropna=False)["dvp_ppg"]
        .mean()
        .rename("playoff_dvp_ppg")
        .reset_index()
    )
    out = out.merge(realized, on=["season", "player_id"], how="left")
    out = out.merge(playoff, on=["season", "player_id"], how="left")
    out["sos_dvp_ppg"] = out["sos_dvp_ppg_realized"]
    return out


def _join_injuries(seasons: pd.DataFrame) -> pd.DataFrame:
    """Season-level IR/Out weeks. Missing cache is fetched once; failure is non-fatal."""
    try:
        inj = load_table("injuries")
    except FileNotFoundError:
        try:
            from ppr_engine.ingest import _load_nfl

            inj = ingest_injuries(_load_nfl(), list(SEASONS), refresh=False)
        except Exception as exc:
            print(f"  injuries unavailable ({exc})")
            inj = pd.DataFrame()
    agg = _injury_season(inj)
    if agg.empty:
        out = seasons.copy()
        out["injury_out_weeks"] = np.nan
        out["injury_any_weeks"] = np.nan
        return out
    merged = seasons.merge(agg, on=["season", "player_id"], how="left")
    return _fillna_injury_weeks_covered_seasons(merged, agg)


def _fillna_injury_weeks_covered_seasons(seasons: pd.DataFrame, agg: pd.DataFrame) -> pd.DataFrame:
    """0 Out/IR weeks, not unknown, when that season has an injury feed.

    `_injury_season` only emits players who appeared with a game-status
    designation (Out / IR / Q / D). A left join therefore leaves NaN for
    healthy players who were never listed, including practice-only rows with
    a null `report_status`. Availability `_bin_injury(NaN)` maps that to
    `unk` and applies a haircut, while an explicit 0 (listed Questionable,
    never Out) gets the healthy-bin boost. Never-listed is at least as
    healthy as listed-but-never-Out; missing on a covered season is 0.
    Seasons with no injury rows stay NaN so the `unk` bin remains for a
    missing feed, not for healthy players.
    """
    out = seasons.copy()
    if agg is None or agg.empty or "season" not in agg.columns:
        return out
    covered = pd.to_numeric(agg["season"], errors="coerce").dropna().astype(int).unique()
    season_i = pd.to_numeric(out["season"], errors="coerce")
    mask = season_i.isin(covered)
    for col in ("injury_out_weeks", "injury_any_weeks"):
        if col not in out.columns:
            out[col] = np.nan
        vals = pd.to_numeric(out[col], errors="coerce")
        # silent-fill-ok: covered-season listing is 0; uncovered seasons stay NaN
        _season_covered = mask
        _source_row_found = vals.notna()
        out[col] = vals.where(~_season_covered, vals.fillna(0.0))
        _ = _source_row_found  # matched-null and never-matched are both 0 when covered
    return out


def _injury_season(injuries: pd.DataFrame) -> pd.DataFrame:
    """Count distinct weeks with Out/IR vs any injury designation."""
    if injuries is None or injuries.empty:
        return pd.DataFrame(columns=["season", "player_id", "injury_out_weeks", "injury_any_weeks"])
    df = injuries.copy()
    id_col = "gsis_id" if "gsis_id" in df.columns else ("player_id" if "player_id" in df.columns else None)
    if id_col is None or "season" not in df.columns:
        return pd.DataFrame(columns=["season", "player_id", "injury_out_weeks", "injury_any_weeks"])
    if "game_type" in df.columns:
        gt = df["game_type"].astype(str).str.upper()
        df = df[gt.isin(["REG", "REGULAR", "NAN", ""]) | gt.isna()]
    status = df["report_status"].astype(str).str.lower() if "report_status" in df.columns else pd.Series("", index=df.index)
    out_mask = status.str.contains(
        r"\bout\b|injured reserve|injured-reserve|\bir\b|physically unable|\bpup\b",
        regex=True,
        na=False,
    )
    any_mask = status.notna() & ~status.isin(["", "nan", "none", "healthy"])
    df = df.assign(player_id=df[id_col], _out=out_mask, _any=any_mask)
    week_col = "week" if "week" in df.columns else None
    if week_col:
        out_w = (
            df.loc[df["_out"], ["season", "player_id", week_col]]
            .drop_duplicates()
            .groupby(["season", "player_id"], dropna=False)
            .size()
            .rename("injury_out_weeks")
            .reset_index()
        )
        any_w = (
            df.loc[df["_any"], ["season", "player_id", week_col]]
            .drop_duplicates()
            .groupby(["season", "player_id"], dropna=False)
            .size()
            .rename("injury_any_weeks")
            .reset_index()
        )
    else:
        out_w = (
            df.loc[df["_out"]]
            .groupby(["season", "player_id"], dropna=False)
            .size()
            .rename("injury_out_weeks")
            .reset_index()
        )
        any_w = (
            df.loc[df["_any"]]
            .groupby(["season", "player_id"], dropna=False)
            .size()
            .rename("injury_any_weeks")
            .reset_index()
        )
    merged = out_w.merge(any_w, on=["season", "player_id"], how="outer")
    # silent-fill-ok: only players already in a designation agg; missing Out vs any is 0
    _out_w = pd.to_numeric(merged["injury_out_weeks"], errors="coerce")
    _any_w = pd.to_numeric(merged["injury_any_weeks"], errors="coerce")
    _source_row_found = _out_w.notna() | _any_w.notna()
    merged["injury_out_weeks"] = _out_w.fillna(0)
    merged["injury_any_weeks"] = _any_w.fillna(0)
    _ = _source_row_found
    return merged


def _lag(df: pd.DataFrame) -> pd.DataFrame:
    """Attach year t-1 features as prev_* and offseason t flags as contemporaneous."""
    out = df.sort_values(["player_id", "season"]).copy()
    # Team-level OL upgrade: sack_rate_t < sack_rate_{t-1} for that team.
    team_ol = (
        out.drop_duplicates(["season", "team"])[["season", "team", "sack_rate", "proe_pp", "pass_epa"]]
        .sort_values(["team", "season"])
    )
    team_ol["prev_sack_rate"] = team_ol.groupby("team")["sack_rate"].shift(1)
    team_ol["ol_upgrade_proxy"] = team_ol["sack_rate"] < team_ol["prev_sack_rate"]
    team_ol["qb_epa"] = team_ol["pass_epa"]
    team_ol["prev_pass_epa"] = team_ol.groupby("team")["pass_epa"].shift(1)
    team_ol["qb_upgrade_proxy"] = team_ol["pass_epa"] > team_ol["prev_pass_epa"]
    out = out.merge(
        team_ol[["season", "team", "ol_upgrade_proxy", "qb_upgrade_proxy"]],
        on=["season", "team"],
        how="left",
        suffixes=("", "_teamflag"),
    )

    prev = out.copy()
    prev["season"] = prev["season"] + 1
    keep = ["player_id", "season"] + [c for c in LAG_FEATURES + LAG_BOOLS if c in prev.columns]
    keep = list(dict.fromkeys(keep))
    prev = prev[keep].rename(columns={c: f"prev_{c}" for c in keep if c not in {"player_id", "season"}})
    out = out.merge(prev, on=["player_id", "season"], how="left")
    # Rookie / first observed season: no prev row.
    out["has_prev"] = out["prev_ppg"].notna() if "prev_ppg" in out.columns else False
    return out


def _add_opportunity_levels(df: pd.DataFrame) -> pd.DataFrame:
    """WOPR, RB weighted opportunity, per-game rates, and games-based shrinkage."""
    out = df.copy()
    ts = pd.to_numeric(out.get("target_share"), errors="coerce")
    ays = pd.to_numeric(out.get("air_yards_share"), errors="coerce")
    out["wopr"] = WOPR_TARGET_W * ts + WOPR_AIR_YARDS_W * ays
    tgt = pd.to_numeric(out.get("sum_targets", out.get("targets")), errors="coerce")
    car = pd.to_numeric(out.get("sum_carries"), errors="coerce")
    out["weighted_opp"] = RB_TARGET_WOP * tgt + RB_CARRY_WOP * car
    gp = pd.to_numeric(out.get("games"), errors="coerce").replace(0, np.nan)
    rush = pd.to_numeric(out.get("rush_yards"), errors="coerce")
    att = pd.to_numeric(out.get("sum_passing_attempts"), errors="coerce")
    xfp = pd.to_numeric(out.get("xfp_per_game"), errors="coerce")
    if xfp.isna().all():
        xfp = pd.to_numeric(out.get("xfp"), errors="coerce") / gp
        out["xfp_per_game"] = xfp
    out["rush_yards_per_game"] = rush / gp
    out["pass_attempts_per_game"] = att / gp
    out["weighted_opp_per_game"] = out["weighted_opp"] / gp
    n = gp.fillna(0)
    k = float(SHRINK_K)
    for col in (
        "wopr",
        "xfp_per_game",
        "weighted_opp_per_game",
        "rush_yards_per_game",
        "pass_attempts_per_game",
        "target_share",
    ):
        x = pd.to_numeric(out.get(col), errors="coerce")
        mu = x.groupby([out["season"], out["pos"]]).transform("mean")
        out[f"{col}_shrunk"] = (n * x + k * mu) / (n + k)
    return out


def _opportunity_deltas(df: pd.DataFrame) -> pd.DataFrame:
    """t−1 minus t−2 on lagged opportunity (knowable on draft weekend of t)."""
    out = df.sort_values(["player_id", "season"]).copy()
    pairs = [
        ("prev_wopr_shrunk", "delta_wopr"),
        ("prev_backfield_touch_share", "delta_backfield_touch_share"),
        ("prev_xfp_per_game_shrunk", "delta_xfp_per_game"),
        ("prev_weighted_opp_per_game_shrunk", "delta_weighted_opp_per_game"),
        ("prev_target_share_shrunk", "delta_target_share"),
    ]
    for src, dest in pairs:
        if src in out.columns:
            out[dest] = out.groupby("player_id")[src].diff()
    return out


def attach_prev_opportunity(df: pd.DataFrame) -> pd.DataFrame:
    """Build prev_ WOPR / weighted opp / shrinkage / deltas on a 2026 board.

    Expects N-1 usage already copied onto prev_* and optional prev2_* (N-2).
    """
    out = df.copy()
    ts = pd.to_numeric(out.get("prev_target_share"), errors="coerce")
    ays = pd.to_numeric(out.get("prev_air_yards_share"), errors="coerce")
    out["prev_wopr"] = WOPR_TARGET_W * ts + WOPR_AIR_YARDS_W * ays
    tgt = pd.to_numeric(out.get("prev_sum_targets"), errors="coerce")
    car = pd.to_numeric(out.get("prev_sum_carries"), errors="coerce")
    out["prev_weighted_opp"] = RB_TARGET_WOP * tgt + RB_CARRY_WOP * car
    gp = pd.to_numeric(out.get("prev_games"), errors="coerce").replace(0, np.nan)
    out["prev_rush_yards_per_game"] = pd.to_numeric(out.get("prev_rush_yards"), errors="coerce") / gp
    out["prev_pass_attempts_per_game"] = pd.to_numeric(out.get("prev_sum_passing_attempts"), errors="coerce") / gp
    if "prev_fp_per_dropback" not in out.columns or out["prev_fp_per_dropback"].isna().all():
        drops = pd.to_numeric(out.get("prev_dropbacks"), errors="coerce").replace(0, np.nan)
        pts = pd.to_numeric(out.get("prev_ppg"), errors="coerce") * gp
        out["prev_fp_per_dropback"] = pts / drops
    out["prev_weighted_opp_per_game"] = out["prev_weighted_opp"] / gp
    if "prev_xfp_per_game" not in out.columns or out["prev_xfp_per_game"].isna().all():
        out["prev_xfp_per_game"] = pd.to_numeric(out.get("prev_xfp"), errors="coerce") / gp
    n = gp.fillna(0)
    k = float(SHRINK_K)
    pos = out.get("pos")
    for col in (
        "prev_wopr",
        "prev_xfp_per_game",
        "prev_weighted_opp_per_game",
        "prev_rush_yards_per_game",
        "prev_pass_attempts_per_game",
        "prev_target_share",
    ):
        x = pd.to_numeric(out.get(col), errors="coerce")
        mu = x.groupby(pos).transform("mean") if pos is not None else x.mean()
        out[f"{col}_shrunk"] = (n * x + k * mu) / (n + k)
    # Deltas vs N-2 if the caller stashed prev2_* (prefer shrunk, same as the matrix).
    def _delta(cur: str, prev2: str) -> pd.Series:
        return pd.to_numeric(out.get(cur), errors="coerce") - pd.to_numeric(out.get(prev2), errors="coerce")

    if "prev2_wopr_shrunk" in out.columns or "prev2_wopr" in out.columns:
        left = "prev_wopr_shrunk" if "prev2_wopr_shrunk" in out.columns else "prev_wopr"
        right = "prev2_wopr_shrunk" if "prev2_wopr_shrunk" in out.columns else "prev2_wopr"
        out["delta_wopr"] = _delta(left, right)
    if "prev2_backfield_touch_share" in out.columns:
        out["delta_backfield_touch_share"] = _delta("prev_backfield_touch_share", "prev2_backfield_touch_share")
    if "prev2_xfp_per_game_shrunk" in out.columns or "prev2_xfp_per_game" in out.columns:
        left = "prev_xfp_per_game_shrunk" if "prev2_xfp_per_game_shrunk" in out.columns else "prev_xfp_per_game"
        right = "prev2_xfp_per_game_shrunk" if "prev2_xfp_per_game_shrunk" in out.columns else "prev2_xfp_per_game"
        out["delta_xfp_per_game"] = _delta(left, right)
    if "prev2_weighted_opp_per_game_shrunk" in out.columns or "prev2_weighted_opp_per_game" in out.columns:
        left = (
            "prev_weighted_opp_per_game_shrunk"
            if "prev2_weighted_opp_per_game_shrunk" in out.columns
            else "prev_weighted_opp_per_game"
        )
        right = (
            "prev2_weighted_opp_per_game_shrunk"
            if "prev2_weighted_opp_per_game_shrunk" in out.columns
            else "prev2_weighted_opp_per_game"
        )
        out["delta_weighted_opp_per_game"] = _delta(left, right)
    return out


def _next_man_and_sample(df: pd.DataFrame) -> pd.DataFrame:
    """Vacated volume only counts if the player already had a role last year.

    Also flag prior-year samples shorter than SHORT_SAMPLE_GAMES (injury / fluke).
    Both are knowable on draft weekend for season t.
    """
    out = df.copy()
    # silent-fill-ok: vacated/prev shares are team-pos or lagged; no row means 0 role to multiply
    _vac_t = pd.to_numeric(out.get("vacated_target_share"), errors="coerce")
    _vac_u = pd.to_numeric(out.get("vacated_touch_share"), errors="coerce")
    _prev_ts = pd.to_numeric(out.get("prev_target_share"), errors="coerce")
    _source_row_found = _vac_t.notna() | _vac_u.notna() | _prev_ts.notna()
    vac_t = _vac_t.fillna(0)
    vac_u = _vac_u.fillna(0)
    prev_ts = _prev_ts.fillna(0)
    _ = _source_row_found
    prev_bf = pd.to_numeric(out.get("prev_backfield_touch_share"), errors="coerce")
    prev_bf = prev_bf.fillna(prev_ts)
    out["next_man_target"] = vac_t * prev_ts
    out["next_man_touch"] = vac_u * prev_bf
    prev_g = pd.to_numeric(out.get("prev_games"), errors="coerce")
    out["short_sample"] = prev_g.isna() | (prev_g < SHORT_SAMPLE_GAMES)
    return out


def attach_next_man(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute next-man / short-sample / opportunity on a scored board (2026 apply)."""
    return attach_prev_opportunity(_next_man_and_sample(df))
