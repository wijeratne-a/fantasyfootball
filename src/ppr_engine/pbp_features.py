"""Play-by-play derived opportunity, HVO, efficiency, and team-environment features."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _flag(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    s = df[col]
    if s.dtype == bool:
        return s.fillna(False)
    return _num(s).fillna(0).ne(0)


def slim_regular(pbp: pd.DataFrame) -> pd.DataFrame:
    df = pbp.copy()
    if "season_type" in df.columns:
        df = df[df["season_type"].astype(str).str.upper().isin(["REG", "REGULAR"])]
    if "week" in df.columns:
        df = df[_num(df["week"]).between(1, 18)]
    return df


def team_environment(pbp: pd.DataFrame) -> pd.DataFrame:
    """Team-season pass rate, PROE, pace, implied totals, OL proxies, red-zone trips."""
    df = slim_regular(pbp)
    is_pass = _flag(df, "pass") | (df.get("play_type", pd.Series(index=df.index)).astype(str) == "pass")
    is_rush = _flag(df, "rush") | (df.get("play_type", pd.Series(index=df.index)).astype(str) == "run")
    is_drop = _flag(df, "qb_dropback") | is_pass
    is_play = is_pass | is_rush
    df = df.copy()
    df["_pass"] = is_pass
    df["_rush"] = is_rush
    df["_drop"] = is_drop
    df["_play"] = is_play
    df["_sack"] = _flag(df, "sack")
    df["_hit"] = _flag(df, "qb_hit")
    df["_rz"] = _num(df["yardline_100"]) <= 20 if "yardline_100" in df.columns else False
    df["_inside5"] = _num(df["yardline_100"]) <= 5 if "yardline_100" in df.columns else False
    df["_pass_oe"] = _num(df["pass_oe"]) if "pass_oe" in df.columns else np.nan
    df["_xpass"] = _num(df["xpass"]) if "xpass" in df.columns else np.nan
    df["_epa"] = _num(df["epa"]) if "epa" in df.columns else np.nan
    df["_total_line"] = _num(df["total_line"]) if "total_line" in df.columns else np.nan
    df["_spread"] = _num(df["spread_line"]) if "spread_line" in df.columns else np.nan

    g = df[df["_play"]].groupby(["season", "posteam"], dropna=False)
    out = g.agg(
        plays=("_play", "sum"),
        dropbacks=("_drop", "sum"),
        pass_plays=("_pass", "sum"),
        rush_plays=("_rush", "sum"),
        sacks=("_sack", "sum"),
        qb_hits=("_hit", "sum"),
        rz_plays=("_rz", "sum"),
        inside5_plays=("_inside5", "sum"),
        pass_oe_mean=("_pass_oe", "mean"),
        xpass_mean=("_xpass", "mean"),
        epa_mean=("_epa", "mean"),
        implied_total_mean=("_total_line", "mean"),
        spread_mean=("_spread", "mean"),
        games=("game_id", "nunique") if "game_id" in df.columns else ("_play", "size"),
    ).reset_index()
    out["pass_rate"] = out["pass_plays"] / out["plays"].replace(0, np.nan)
    out["proe"] = out["pass_oe_mean"] / 100.0
    # nflfastR pass_oe is already in percentage points on some dumps; keep raw mean too.
    out["proe_pp"] = out["pass_oe_mean"]
    out["pace_plays_per_game"] = out["plays"] / out["games"].replace(0, np.nan)
    out["sack_rate"] = out["sacks"] / out["dropbacks"].replace(0, np.nan)
    out["hit_rate"] = out["qb_hits"] / out["dropbacks"].replace(0, np.nan)
    rush = df[df["_rush"]].groupby(["season", "posteam"], dropna=False)["_epa"].mean()
    pas = df[df["_pass"]].groupby(["season", "posteam"], dropna=False)["_epa"].mean()
    out = out.merge(rush.rename("rush_epa"), on=["season", "posteam"], how="left")
    out = out.merge(pas.rename("pass_epa"), on=["season", "posteam"], how="left")
    out = out.rename(columns={"posteam": "team"})
    return out


def player_pbp_features(pbp: pd.DataFrame) -> pd.DataFrame:
    """Receiving / rushing / passing usage and HVO from PBP, one row per player-season."""
    df = slim_regular(pbp)
    df = df.copy()
    df["_pass"] = _flag(df, "pass")
    df["_rush"] = _flag(df, "rush")
    df["_drop"] = _flag(df, "qb_dropback") | df["_pass"]
    df["_complete"] = _flag(df, "complete_pass")
    df["_air"] = _num(df["air_yards"]) if "air_yards" in df.columns else np.nan
    df["_yac"] = _num(df["yards_after_catch"]) if "yards_after_catch" in df.columns else np.nan
    df["_gain"] = _num(df["yards_gained"]) if "yards_gained" in df.columns else np.nan
    df["_cp"] = _num(df["cp"]) if "cp" in df.columns else np.nan
    df["_xyac"] = _num(df["xyac_mean_yardage"]) if "xyac_mean_yardage" in df.columns else np.nan
    df["_yl"] = _num(df["yardline_100"]) if "yardline_100" in df.columns else np.nan
    df["_half"] = _num(df["half_seconds_remaining"]) if "half_seconds_remaining" in df.columns else np.nan
    df["_down"] = _num(df["down"]) if "down" in df.columns else np.nan
    df["_rz20"] = df["_yl"] <= 20
    df["_rz10"] = df["_yl"] <= 10
    df["_rz5"] = df["_yl"] <= 5
    df["_two_min"] = df["_half"] <= 120
    df["_pass_down"] = df["_down"].isin([2.0, 3.0, 4.0]) & (
        (_num(df["ydstogo"]) >= 7) if "ydstogo" in df.columns else True
    )

    team_targets = (
        df[df["receiver_player_id"].notna() & df["_pass"]]
        .groupby(["season", "posteam"], dropna=False)
        .size()
        .rename("team_targets")
        .reset_index()
    )
    team_air = (
        df[df["receiver_player_id"].notna() & df["_pass"]]
        .groupby(["season", "posteam"], dropna=False)["_air"]
        .sum()
        .rename("team_air_yards")
        .reset_index()
    )
    team_drops = (
        df[df["_drop"]]
        .groupby(["season", "posteam"], dropna=False)
        .size()
        .rename("team_dropbacks")
        .reset_index()
    )
    team_rushes = (
        df[df["rusher_player_id"].notna() & df["_rush"]]
        .groupby(["season", "posteam"], dropna=False)
        .size()
        .rename("team_rushes")
        .reset_index()
    )
    team_i5 = (
        df[df["rusher_player_id"].notna() & df["_rush"] & df["_rz5"]]
        .groupby(["season", "posteam"], dropna=False)
        .size()
        .rename("team_inside5_carries")
        .reset_index()
    )

    rec = df[df["receiver_player_id"].notna() & df["_pass"]].copy()
    rec["_xfp_tgt"] = _xfp_target(rec)

    rec_g = rec.groupby(["season", "receiver_player_id"], dropna=False)
    rec_out = rec_g.agg(
        targets=("receiver_player_id", "size"),
        rec_air_yards=("_air", "sum"),
        rec_yac=("_yac", "sum"),
        rec_yards=("_gain", "sum"),
        receptions=("_complete", "sum"),
        rz20_targets=("_rz20", "sum"),
        rz10_targets=("_rz10", "sum"),
        rz5_targets=("_rz5", "sum"),
        two_min_targets=("_two_min", "sum"),
        explosive_rec=("_gain", lambda s: int((_num(s) >= 15).sum())),
        xfp_targets=("_xfp_tgt", "sum"),
        posteam=("posteam", _mode),
        rec_name=("receiver_player_name", _mode),
    ).reset_index()
    rec_out = rec_out.rename(columns={"receiver_player_id": "player_id"})

    rush = df[df["rusher_player_id"].notna() & df["_rush"]].copy()
    rush["_xfp_carry"] = _xfp_carry(rush)
    rush_g = rush.groupby(["season", "rusher_player_id"], dropna=False)
    rush_out = rush_g.agg(
        carries=("rusher_player_id", "size"),
        rush_yards=("_gain", "sum"),
        rz20_carries=("_rz20", "sum"),
        rz10_carries=("_rz10", "sum"),
        rz5_carries=("_rz5", "sum"),
        two_min_carries=("_two_min", "sum"),
        pass_down_carries=("_pass_down", "sum"),
        explosive_rush=("_gain", lambda s: int((_num(s) >= 15).sum())),
        xfp_carries=("_xfp_carry", "sum"),
        rush_posteam=("posteam", _mode),
        rush_name=("rusher_player_name", _mode),
    ).reset_index()
    rush_out = rush_out.rename(columns={"rusher_player_id": "player_id"})

    qb = df[df["passer_player_id"].notna() & df["_drop"]].copy()
    qb_g = qb.groupby(["season", "passer_player_id"], dropna=False)
    qb_out = qb_g.agg(
        dropbacks=("passer_player_id", "size"),
        pass_attempts=("_pass", "sum"),
        sacks_taken=("sack", "sum") if "sack" in qb.columns else ("passer_player_id", "size"),
        qb_hits_taken=("qb_hit", "sum") if "qb_hit" in qb.columns else ("passer_player_id", "size"),
        qb_posteam=("posteam", _mode),
        qb_name=("passer_player_name", _mode),
        pass_epa=("epa", "mean") if "epa" in qb.columns else ("passer_player_id", "size"),
        cpoe=("cpoe", "mean") if "cpoe" in qb.columns else ("passer_player_id", "size"),
        play_action_rate=("shotgun", "mean") if "shotgun" in qb.columns else ("passer_player_id", "size"),
    ).reset_index()
    qb_out = qb_out.rename(columns={"passer_player_id": "player_id"})

    # QB rushing (designed + scrambles already in rush_out via rusher id).
    ids = pd.concat(
        [rec_out[["season", "player_id"]], rush_out[["season", "player_id"]], qb_out[["season", "player_id"]]]
    ).drop_duplicates()
    out = ids.merge(rec_out, on=["season", "player_id"], how="left")
    out = out.merge(rush_out, on=["season", "player_id"], how="left")
    out = out.merge(qb_out, on=["season", "player_id"], how="left")
    out["team"] = out["posteam"].fillna(out["rush_posteam"]).fillna(out["qb_posteam"])
    out["pbp_name"] = out["rec_name"].fillna(out["rush_name"]).fillna(out["qb_name"])

    out = out.merge(team_targets, left_on=["season", "team"], right_on=["season", "posteam"], how="left")
    out = out.drop(columns=["posteam"], errors="ignore")
    out = out.merge(team_air, left_on=["season", "team"], right_on=["season", "posteam"], how="left")
    out = out.drop(columns=["posteam"], errors="ignore")
    out = out.merge(team_drops, left_on=["season", "team"], right_on=["season", "posteam"], how="left")
    out = out.drop(columns=["posteam"], errors="ignore")
    out = out.merge(team_rushes, left_on=["season", "team"], right_on=["season", "posteam"], how="left")
    out = out.drop(columns=["posteam"], errors="ignore")
    out = out.merge(team_i5, left_on=["season", "team"], right_on=["season", "posteam"], how="left")
    out = out.drop(columns=["posteam"], errors="ignore")

    out["target_share"] = out["targets"] / out["team_targets"].replace(0, np.nan)
    out["air_yards_share"] = out["rec_air_yards"] / out["team_air_yards"].replace(0, np.nan)
    out["rush_share"] = out["carries"] / out["team_rushes"].replace(0, np.nan)
    # (carries+targets) / (team rushes+targets). Not RB carry share of RB carries.
    # Summing this over RBs only is ~0.50, not 1.0. Use attach_rb_volume_shares for that.
    out["backfield_touch_share"] = (out["carries"].fillna(0) + out["targets"].fillna(0)) / (
        out["team_rushes"].fillna(0) + out["team_targets"].fillna(0)
    ).replace(0, np.nan)
    out["inside5_carry_share"] = out["rz5_carries"] / out["team_inside5_carries"].replace(0, np.nan)
    out["route_rate_per_dropback"] = out["targets"] / out["team_dropbacks"].replace(0, np.nan)
    out["snap_proxy_route_rate_per_dropback"] = out["route_rate_per_dropback"]
    out["route_rate_per_dropback_is_true_route"] = False
    out["snap_proxy_route_rate_per_dropback_is_true_route"] = False
    # TPRR proxy without routes: targets / team dropbacks is not TPRR; route_participation uses snaps later.
    out["yac_per_rec"] = out["rec_yac"] / out["receptions"].replace(0, np.nan)
    out["explosive_play_rate"] = (out["explosive_rec"].fillna(0) + out["explosive_rush"].fillna(0)) / (
        out["targets"].fillna(0) + out["carries"].fillna(0)
    ).replace(0, np.nan)
    out["xfp"] = out["xfp_targets"].fillna(0) + out["xfp_carries"].fillna(0)
    return out


def attach_rb_volume_shares(df: pd.DataFrame) -> pd.DataFrame:
    """RB carries / team RB carries and RB targets / team RB targets.

    Requires ``pos``. Distinct from ``backfield_touch_share``, which mixes
    carries+targets over all team rushes+targets and cannot sum to 1 among RBs.
    Non-RBs are left as NaN so a later fillna(0) cannot look like a measured 0.
    """
    out = df.copy()
    out["rb_carry_share"] = np.nan
    out["rb_target_share"] = np.nan
    if "pos" not in out.columns:
        return out
    car_col = "sum_carries" if "sum_carries" in out.columns else ("carries" if "carries" in out.columns else None)
    tgt_col = "sum_targets" if "sum_targets" in out.columns else ("targets" if "targets" in out.columns else None)
    keys = [c for c in ("season", "team") if c in out.columns]
    if not keys or car_col is None:
        return out
    rb = out["pos"].astype(str).eq("RB")
    if not rb.any():
        return out
    work = out.loc[rb, keys].copy()
    work["_car"] = _num(out.loc[rb, car_col]).to_numpy()
    work["_team_car"] = work.groupby(keys, dropna=False)["_car"].transform("sum")
    out.loc[rb, "rb_carry_share"] = (work["_car"] / work["_team_car"].replace(0, np.nan)).to_numpy()
    if tgt_col is not None:
        work["_tgt"] = _num(out.loc[rb, tgt_col]).to_numpy()
        work["_team_tgt"] = work.groupby(keys, dropna=False)["_tgt"].transform("sum")
        out.loc[rb, "rb_target_share"] = (work["_tgt"] / work["_team_tgt"].replace(0, np.nan)).to_numpy()
    return out


def _xfp_target(rec: pd.DataFrame) -> pd.Series:
    """Homemade expected PPR from a target: catch prob + yards + TD."""
    cp = rec["_cp"]
    if cp.isna().all():
        # Fallback: league-average catch rate ~ 0.65, decaying with air yards.
        air = rec["_air"].fillna(8)
        cp = (0.75 - 0.012 * air).clip(0.20, 0.95)
    else:
        cp = cp.fillna(0.65)
    xyac = rec["_xyac"].fillna(4.0)
    air = rec["_air"].fillna(8.0)
    x_yards = cp * (air.clip(lower=0) + xyac)
    # TD probability by field position (empirical-ish curve).
    yl = rec["_yl"].fillna(50)
    x_td = np.where(yl <= 5, 0.28, np.where(yl <= 10, 0.16, np.where(yl <= 20, 0.08, 0.02)))
    return cp * 1.0 + x_yards * 0.1 + x_td * 6.0


def _xfp_carry(rush: pd.DataFrame) -> pd.Series:
    yl = rush["_yl"].fillna(50)
    gain = rush["_gain"].fillna(4.0)
    x_td = np.where(yl <= 5, 0.45, np.where(yl <= 10, 0.18, np.where(yl <= 20, 0.06, 0.01)))
    return gain * 0.1 + x_td * 6.0


def _mode(s: pd.Series):
    s = s.dropna()
    if s.empty:
        return None
    return s.mode().iloc[0] if len(s.mode()) else s.iloc[0]


def defensive_ppg_allowed(seasons: pd.DataFrame, schedules: pd.DataFrame) -> pd.DataFrame:
    """Actual season-long DVP: fantasy PPG scored against each defense, by position."""
    if seasons.empty or schedules.empty:
        return pd.DataFrame()
    sch = schedules.copy()
    if "game_type" in sch.columns:
        sch = sch[sch["game_type"].astype(str).str.upper().isin(["REG", "REGULAR", "R"])]
    elif "season_type" in sch.columns:
        sch = sch[sch["season_type"].astype(str).str.upper().isin(["REG", "REGULAR"])]
    # Build team-week opponent map from home/away.
    rows = []
    for _, r in sch.iterrows():
        season, week = r.get("season"), r.get("week")
        home, away = r.get("home_team"), r.get("away_team")
        if pd.isna(season) or pd.isna(week) or pd.isna(home) or pd.isna(away):
            continue
        rows.append({"season": int(season), "week": int(week), "team": home, "opp": away})
        rows.append({"season": int(season), "week": int(week), "team": away, "opp": home})
    opp = pd.DataFrame(rows)
    return opp
