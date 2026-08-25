"""Organizational / scheme / personnel flags: coaches, vacated volume, QB change, OL proxy, draft capital."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _mode(s: pd.Series):
    s = s.dropna().astype(str)
    if s.empty:
        return None
    m = s.mode()
    return m.iloc[0] if len(m) else s.iloc[0]


def roster_primary(rosters: pd.DataFrame) -> pd.DataFrame:
    """One row per player-season: team, position, years_exp, draft round if present."""
    if rosters is None or rosters.empty:
        return pd.DataFrame(columns=["player_id", "season", "team", "pos", "years_exp"])
    df = rosters.copy()
    id_col = "gsis_id" if "gsis_id" in df.columns else "player_id"
    df["player_id"] = df[id_col]
    if "full_name" in df.columns:
        df["roster_name"] = df["full_name"]
    elif "player_name" in df.columns:
        df["roster_name"] = df["player_name"]
    else:
        df["roster_name"] = None
    pos_col = "position" if "position" in df.columns else "pos"
    team_col = "team" if "team" in df.columns else "recent_team"
    rows = []
    for (pid, season), g in df.groupby(["player_id", "season"], dropna=False):
        rows.append(
            {
                "player_id": pid,
                "season": int(season) if pd.notna(season) else None,
                "team": _mode(g[team_col]) if team_col in g.columns else None,
                "pos": _mode(g[pos_col]) if pos_col in g.columns else None,
                "roster_name": _mode(g["roster_name"]),
                "years_exp": pd.to_numeric(g.get("years_exp", pd.Series(dtype=float)), errors="coerce").max(),
                "entry_year": pd.to_numeric(g.get("entry_year", pd.Series(dtype=float)), errors="coerce").min(),
            }
        )
    return pd.DataFrame(rows)


def vacated_volume(seasons: pd.DataFrame, rosters_primary: pd.DataFrame) -> pd.DataFrame:
    """Team-position volume that left between t-1 and t; attach to remaining players."""
    if seasons.empty:
        return pd.DataFrame()
    s = seasons.copy()
    s["targets"] = s.get("sum_targets", s.get("targets", 0))
    if "targets" not in s.columns:
        s["targets"] = 0
    s["targets"] = pd.to_numeric(s["targets"], errors="coerce").fillna(0)
    s["touches"] = pd.to_numeric(s.get("sum_carries", s.get("carries", 0)), errors="coerce").fillna(0) + s[
        "targets"
    ]

    # Who was on the roster in t vs t-1.
    rp = rosters_primary.copy()
    rp["season"] = pd.to_numeric(rp["season"], errors="coerce")
    keys = rp[["player_id", "season", "team", "pos"]].dropna(subset=["player_id", "season", "team"])
    keys["season"] = keys["season"].astype(int)

    team_pos_prev = s.merge(
        keys.rename(columns={"team": "roster_team", "pos": "roster_pos"}),
        on=["player_id", "season"],
        how="left",
    )
    team_pos_prev["team"] = team_pos_prev["roster_team"].fillna(team_pos_prev["team"])
    team_pos_prev["pos"] = team_pos_prev["roster_pos"].fillna(team_pos_prev["pos"])

    vacated_rows = []
    for season in sorted(keys["season"].dropna().unique()):
        season = int(season)
        prev = keys[keys["season"] == season - 1]
        cur = keys[keys["season"] == season]
        if prev.empty or cur.empty:
            continue
        prev_ids = set(zip(prev["player_id"], prev["team"]))
        cur_ids = set(zip(cur["player_id"], cur["team"]))
        left = prev_ids - cur_ids
        if not left:
            continue
        prev_stats = team_pos_prev[team_pos_prev["season"] == season - 1]
        for pid, team in left:
            st = prev_stats[(prev_stats["player_id"] == pid) & (prev_stats["team"] == team)]
            if st.empty:
                continue
            r = st.iloc[0]
            vacated_rows.append(
                {
                    "season": season,
                    "team": team,
                    "pos": r.get("pos"),
                    "vacated_targets": float(r.get("targets") or 0),
                    "vacated_touches": float(r.get("touches") or 0),
                    "vacated_ppr": float(r.get("ppr_pts") or 0),
                }
            )
    vac = pd.DataFrame(vacated_rows)
    if vac.empty:
        return pd.DataFrame(columns=["season", "team", "pos", "vacated_target_share", "vacated_touch_share"])
    team_tot = (
        team_pos_prev.groupby(["season", "team"], dropna=False)
        .agg(team_targets=("targets", "sum"), team_touches=("touches", "sum"))
        .reset_index()
    )
    vac_sum = vac.groupby(["season", "team", "pos"], dropna=False).agg(
        vacated_targets=("vacated_targets", "sum"),
        vacated_touches=("vacated_touches", "sum"),
        vacated_ppr=("vacated_ppr", "sum"),
    ).reset_index()
    # Align vacated season's volume to previous-season team totals (season-1).
    vac_sum["tot_season"] = vac_sum["season"] - 1
    vac_sum = vac_sum.merge(
        team_tot.rename(columns={"season": "tot_season"}),
        on=["tot_season", "team"],
        how="left",
    )
    vac_sum["vacated_target_share"] = vac_sum["vacated_targets"] / vac_sum["team_targets"].replace(0, np.nan)
    vac_sum["vacated_touch_share"] = vac_sum["vacated_touches"] / vac_sum["team_touches"].replace(0, np.nan)
    return vac_sum[
        ["season", "team", "pos", "vacated_targets", "vacated_touches", "vacated_target_share", "vacated_touch_share"]
    ]


def qb_environment(seasons: pd.DataFrame) -> pd.DataFrame:
    """Primary passer (most pass attempts) per team-season and YoY change flags."""
    q = seasons[seasons["pos"] == "QB"].copy()
    att_col = "sum_passing_attempts" if "sum_passing_attempts" in q.columns else None
    if att_col is None:
        q["att"] = q["ppr_pts"]
    else:
        q["att"] = pd.to_numeric(q[att_col], errors="coerce").fillna(0)
    q = q.sort_values(["season", "team", "att"], ascending=[True, True, False])
    prim = q.drop_duplicates(["season", "team"], keep="first")[
        ["season", "team", "player_id", "player_name", "att", "games"]
    ].rename(
        columns={
            "player_id": "starter_qb_id",
            "player_name": "starter_qb_name",
            "att": "starter_qb_att",
            "games": "starter_qb_games",
        }
    )
    prim = prim.sort_values(["team", "season"])
    prim["prev_qb_id"] = prim.groupby("team")["starter_qb_id"].shift(1)
    prim["new_qb"] = (prim["starter_qb_id"] != prim["prev_qb_id"]) & prim["prev_qb_id"].notna()
    prim["new_qb"] = prim["new_qb"].fillna(False)
    return prim


def coach_flags(coaches: pd.DataFrame) -> pd.DataFrame:
    """New HC flag from Lee Sharpe coaches.csv. OC is not in that file — labeled missing."""
    if coaches is None or coaches.empty:
        return pd.DataFrame(columns=["season", "team", "hc", "new_hc", "oc", "new_oc"])
    df = coaches.copy()
    # Expected columns vary: coach, team, year / season, off_coord maybe.
    colmap = {c.lower(): c for c in df.columns}
    season_col = colmap.get("season") or colmap.get("year")
    team_col = colmap.get("team") or colmap.get("club")
    hc_col = colmap.get("coach") or colmap.get("head_coach") or colmap.get("hc")
    oc_col = colmap.get("off_coord") or colmap.get("oc") or colmap.get("offensive_coordinator")
    if not season_col or not team_col or not hc_col:
        return pd.DataFrame(columns=["season", "team", "hc", "new_hc", "oc", "new_oc"])
    out = pd.DataFrame(
        {
            "season": pd.to_numeric(df[season_col], errors="coerce"),
            "team": df[team_col].astype(str).str.upper(),
            "hc": df[hc_col].astype(str),
        }
    )
    if oc_col:
        out["oc"] = df[oc_col].astype(str)
    else:
        out["oc"] = pd.NA
    out = out.dropna(subset=["season", "team"])
    out["season"] = out["season"].astype(int)
    out = out.sort_values(["team", "season"]).drop_duplicates(["season", "team"], keep="last")
    out["prev_hc"] = out.groupby("team")["hc"].shift(1)
    out["new_hc"] = (out["hc"] != out["prev_hc"]) & out["prev_hc"].notna()
    out["prev_oc"] = out.groupby("team")["oc"].shift(1)
    out["new_oc"] = out["oc"].notna() & (out["oc"] != out["prev_oc"]) & out["prev_oc"].notna()
    return out[["season", "team", "hc", "new_hc", "oc", "new_oc"]]


def draft_capital(draft: pd.DataFrame) -> pd.DataFrame:
    if draft is None or draft.empty:
        return pd.DataFrame(columns=["player_id", "draft_year", "draft_round", "draft_overall"])
    df = draft.copy()
    id_col = "gsis_id" if "gsis_id" in df.columns else "pfr_player_id"
    if "gsis_id" not in df.columns and "pfr_id" in df.columns:
        id_col = "pfr_id"
    out = pd.DataFrame(
        {
            "player_id": df[id_col] if id_col in df.columns else df.get("gsis_id"),
            "draft_year": pd.to_numeric(df.get("season", df.get("draft_year")), errors="coerce"),
            "draft_round": pd.to_numeric(df.get("round"), errors="coerce"),
            "draft_overall": pd.to_numeric(df.get("pick") if "pick" in df.columns else df.get("overall"), errors="coerce"),
            "draft_team": df.get("team"),
            "draft_name": df.get("pfr_player_name", df.get("player_name")),
        }
    )
    out = out.dropna(subset=["player_id"])
    return out.drop_duplicates("player_id", keep="first")


def ngs_season(ngs: pd.DataFrame) -> pd.DataFrame:
    """Collapse NGS receiving/rushing/passing to player-season (avg across weeks)."""
    if ngs is None or ngs.empty:
        return pd.DataFrame()
    df = ngs.copy()
    id_col = "player_gsis_id" if "player_gsis_id" in df.columns else "player_id"
    if id_col not in df.columns:
        return pd.DataFrame()
    df["player_id"] = df[id_col]
    # Prefer season-level rows if week is missing / 0 / 'season'.
    if "week" in df.columns:
        w = pd.to_numeric(df["week"], errors="coerce")
        season_rows = df[w.isna() | (w <= 0) | (w > 18)]
        if season_rows.empty:
            use = df
            agg_how = "mean"
        else:
            use = season_rows
            agg_how = "mean"
    else:
        use = df
        agg_how = "mean"

    rec = use[use.get("ngs_stat_type", pd.Series(index=use.index)) == "receiving"].copy()
    rush = use[use.get("ngs_stat_type", pd.Series(index=use.index)) == "rushing"].copy()
    pas = use[use.get("ngs_stat_type", pd.Series(index=use.index)) == "passing"].copy()

    def _agg(part: pd.DataFrame, cols: dict[str, str]) -> pd.DataFrame:
        if part.empty:
            return pd.DataFrame()
        present = {src: dst for src, dst in cols.items() if src in part.columns}
        if not present:
            return pd.DataFrame()
        g = part.groupby(["season", "player_id"], dropna=False)
        out = g.agg({src: "mean" for src in present}).reset_index()
        out = out.rename(columns=present)
        return out

    rec_out = _agg(
        rec,
        {
            "avg_intended_air_yards": "ngs_avg_air_yards",
            "avg_yac": "ngs_avg_yac",
            "avg_separation": "ngs_avg_sep",
            "avg_cushion": "ngs_avg_cushion",
            "percent_share_of_intended_air_yards": "ngs_air_share",
            "catch_percentage": "ngs_catch_pct",
            "avg_expected_yac": "ngs_xyac",
            "avg_yac_above_expectation": "ngs_yacoe",
        },
    )
    rush_out = _agg(
        rush,
        {
            "efficiency": "ngs_rush_efficiency",
            "percent_attempts_gte_eight_defenders": "ngs_stacked_box_rate",
            "avg_time_to_los": "ngs_time_to_los",
            "rush_yards_over_expected": "ngs_ryoe",
            "rush_yards_over_expected_per_att": "ngs_ryoe_per_att",
            "avg_rush_yards": "ngs_avg_rush_yards",
        },
    )
    pas_out = _agg(
        pas,
        {
            "avg_time_to_throw": "ngs_ttt",
            "avg_completed_air_yards": "ngs_cay",
            "avg_intended_air_yards": "ngs_pass_air",
            "aggressiveness": "ngs_aggressiveness",
            "completion_percentage_above_expectation": "ngs_cpoe",
        },
    )
    out = None
    for part in (rec_out, rush_out, pas_out):
        if part is None or part.empty:
            continue
        out = part if out is None else out.merge(part, on=["season", "player_id"], how="outer")
    return out if out is not None else pd.DataFrame()


def snap_features(snaps: pd.DataFrame) -> pd.DataFrame:
    if snaps is None or snaps.empty:
        return pd.DataFrame()
    df = snaps.copy()
    id_col = "player_id" if "player_id" in df.columns else "pfr_player_id"
    if "gsis_id" in df.columns:
        id_col = "gsis_id"
    df["player_id"] = df[id_col]
    # PFR snap counts often use pfr ids — keep pfr as well for later name join.
    off = pd.to_numeric(df.get("offense_snaps", df.get("offense_pct")), errors="coerce")
    if "offense_pct" in df.columns and (off.isna().all() or "offense_snaps" not in df.columns):
        df["_off_pct"] = pd.to_numeric(df["offense_pct"], errors="coerce")
    else:
        df["_off_snaps"] = pd.to_numeric(df.get("offense_snaps"), errors="coerce")
        team_off = df.groupby(["season", "game_id", "team"], dropna=False)["_off_snaps"].transform("max") if "game_id" in df.columns else np.nan
        df["_off_pct"] = df["_off_snaps"] / team_off.replace(0, np.nan) if isinstance(team_off, pd.Series) else np.nan
        if "offense_pct" in df.columns:
            df["_off_pct"] = df["_off_pct"].fillna(pd.to_numeric(df["offense_pct"], errors="coerce") / 100.0)

    g = df.groupby(["season", "player_id"], dropna=False)
    out = g.agg(
        snap_games=("week", "nunique") if "week" in df.columns else ("player_id", "size"),
        offense_snap_pct=("_off_pct", "mean"),
        pfr_id=("pfr_player_id", _mode) if "pfr_player_id" in df.columns else ("player_id", "size"),
        snap_name=("player", _mode) if "player" in df.columns else ("player_id", "size"),
        snap_team=("team", _mode) if "team" in df.columns else ("player_id", "size"),
        snap_pos=("position", _mode) if "position" in df.columns else ("player_id", "size"),
    ).reset_index()
    return out
