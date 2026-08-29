"""Draft-weekend context: upcoming SoS, trades, QB identity, role-floor interactions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ppr_engine.config import SKILL_POSITIONS


def upcoming_sos(schedules: pd.DataFrame, dvp: pd.DataFrame) -> pd.DataFrame:
    """Mean prior-year DVP of this season's opponents, by team × position.

    Higher = easier (opponents allowed more PPG last year). Knowable once the
    NFL schedule is published — uses season T opponents and season T-1 DVP.
    """
    if schedules is None or schedules.empty or dvp is None or dvp.empty:
        return pd.DataFrame(columns=["season", "team", "pos", "upcoming_sos_dvp"])
    sch = schedules.copy()
    if "game_type" in sch.columns:
        sch = sch[sch["game_type"].astype(str).str.upper().isin(["REG", "REGULAR", "R"])]
    rows = []
    for _, r in sch.iterrows():
        season, home, away = r.get("season"), r.get("home_team"), r.get("away_team")
        if pd.isna(season) or pd.isna(home) or pd.isna(away):
            continue
        season = int(season)
        rows.append({"season": season, "team": str(home), "opp": str(away)})
        rows.append({"season": season, "team": str(away), "opp": str(home)})
    opp = pd.DataFrame(rows)
    if opp.empty:
        return pd.DataFrame(columns=["season", "team", "pos", "upcoming_sos_dvp"])
    d = dvp.copy()
    d["season"] = pd.to_numeric(d["season"], errors="coerce")
    def_col = "defteam" if "defteam" in d.columns else "opp"
    dvp_col = "dvp_ppg" if "dvp_ppg" in d.columns else "sos_dvp_ppg"
    prior = d.rename(columns={def_col: "opp", dvp_col: "dvp_ppg"})
    prior["join_season"] = prior["season"] + 1
    prior = prior[["join_season", "opp", "pos", "dvp_ppg"]]
    merged = opp.merge(prior, left_on=["season", "opp"], right_on=["join_season", "opp"], how="left")
    out = (
        merged.groupby(["season", "team", "pos"], dropna=False)["dvp_ppg"]
        .mean()
        .rename("upcoming_sos_dvp")
        .reset_index()
    )
    return out


def trade_flags(trades: pd.DataFrame, players: pd.DataFrame, seasons: pd.DataFrame) -> pd.DataFrame:
    """Player acquired-via-trade flag + team incoming trade volume at the position."""
    empty_p = pd.DataFrame(columns=["season", "player_id", "acquired_via_trade"])
    empty_t = pd.DataFrame(columns=["season", "team", "pos", "trade_acquired_share"])
    if trades is None or trades.empty or seasons is None or seasons.empty:
        return empty_p, empty_t
    tr = trades.copy()
    tr = tr[tr.get("pfr_id").notna()] if "pfr_id" in tr.columns else tr.iloc[0:0]
    if tr.empty:
        return empty_p, empty_t
    # Player-asset rows (not just picks).
    if "pick_season" in tr.columns:
        tr = tr[tr["pick_season"].isna() | (pd.to_numeric(tr.get("pick_number"), errors="coerce").isna())]
    id_map = players.dropna(subset=["pfr_id", "gsis_id"])[["pfr_id", "gsis_id"]].drop_duplicates("pfr_id")
    tr = tr.merge(id_map, on="pfr_id", how="left")
    tr["player_id"] = tr["gsis_id"]
    tr = tr.dropna(subset=["player_id", "received"])
    tr["season"] = pd.to_numeric(tr["season"], errors="coerce")
    tr["received"] = tr["received"].astype(str).str.upper()
    # A trade in calendar year Y usually lands for season Y (or Y if mid-season).
    # Tag the player on the receiving team in that season and the next (offseason deals).
    rows = []
    for _, r in tr.iterrows():
        for season in (int(r["season"]), int(r["season"]) + 1) if pd.notna(r["season"]) else ():
            rows.append(
                {
                    "season": season,
                    "player_id": r["player_id"],
                    "team": r["received"],
                    "acquired_via_trade": True,
                }
            )
    acq = pd.DataFrame(rows)
    if acq.empty:
        return empty_p, empty_t
    acq = acq.drop_duplicates(["season", "player_id", "team"])
    # Only keep if they actually appear on that team-season.
    appear = seasons[["season", "player_id", "team", "pos"]].copy()
    appear["season"] = pd.to_numeric(appear["season"], errors="coerce")
    appear["team"] = appear["team"].astype(str).str.upper()
    tagged = appear.merge(acq, on=["season", "player_id", "team"], how="left")
    tagged["acquired_via_trade"] = tagged["acquired_via_trade"].fillna(False).astype(bool)
    player_out = tagged[["season", "player_id", "acquired_via_trade"]].drop_duplicates(
        ["season", "player_id"], keep="first"
    )
    # Incoming volume: prior-year target/touch share of traded-in players.
    prev = seasons[["player_id", "season", "target_share", "backfield_touch_share"]].copy()
    prev["season"] = pd.to_numeric(prev["season"], errors="coerce") + 1
    prev = prev.rename(
        columns={"target_share": "prev_ts", "backfield_touch_share": "prev_bf"}
    )
    vol = tagged[tagged["acquired_via_trade"]].merge(prev, on=["player_id", "season"], how="left")
    prev_ts = pd.to_numeric(vol.get("prev_ts"), errors="coerce")
    prev_bf = pd.to_numeric(vol.get("prev_bf"), errors="coerce")
    vol["share"] = prev_ts.where(prev_ts.notna(), prev_bf)
    vol["prior_volume_missing"] = vol["share"].isna()
    # Missing prior share is not a measured 0. Sum skips NaN; incomplete teams are flagged.
    team_out = (
        vol.groupby(["season", "team", "pos"], dropna=False)
        .agg(
            trade_acquired_share=("share", "sum"),
            trade_acquired_n=("share", "size"),
            trade_acquired_n_missing=("prior_volume_missing", "sum"),
        )
        .reset_index()
    )
    team_out["trade_acquired_share_incomplete"] = team_out["trade_acquired_n_missing"].gt(0)
    return player_out, team_out


def qb_identity(seasons: pd.DataFrame, qb_env: pd.DataFrame) -> pd.DataFrame:
    """Attach the projected starter's prior-year pass EPA / rush yards to every teammate."""
    if seasons is None or seasons.empty or qb_env is None or qb_env.empty:
        return seasons
    q = seasons[seasons["pos"] == "QB"][
        [c for c in ["player_id", "season", "pass_epa", "rush_yards", "sum_passing_yards"] if c in seasons.columns]
    ].copy()
    q["season"] = pd.to_numeric(q["season"], errors="coerce") + 1
    q = q.rename(
        columns={
            "player_id": "starter_qb_id",
            "pass_epa": "qb_prior_pass_epa",
            "rush_yards": "qb_prior_rush_yards",
            "sum_passing_yards": "qb_prior_pass_yards",
        }
    )
    env = qb_env[["season", "team", "starter_qb_id", "new_qb"]].copy()
    env["season"] = pd.to_numeric(env["season"], errors="coerce")
    env = env.merge(q, on=["season", "starter_qb_id"], how="left")
    out = seasons.merge(
        env.drop(columns=["new_qb"], errors="ignore"),
        on=["season", "team"],
        how="left",
        suffixes=("", "_qbident"),
    )
    if "starter_qb_id_qbident" in out.columns:
        out["starter_qb_id"] = out["starter_qb_id"].where(
            out["starter_qb_id"].notna(), out["starter_qb_id_qbident"]
        )
    return out


def ol_upgrade_draft(df: pd.DataFrame) -> pd.DataFrame:
    """Sack rate improved from t-2 to t-1 (knowable on draft weekend of t)."""
    out = df.copy()
    team = (
        out.drop_duplicates(["season", "team"])[["season", "team", "sack_rate"]]
        .sort_values(["team", "season"])
    )
    team["sack_t1"] = team.groupby("team")["sack_rate"].shift(1)
    team["sack_t2"] = team.groupby("team")["sack_rate"].shift(2)
    team["ol_upgrade_draft"] = team["sack_t1"] < team["sack_t2"]
    return out.merge(team[["season", "team", "ol_upgrade_draft"]], on=["season", "team"], how="left")


def role_floor_and_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Context only multiplies a player who already had a real role last year."""
    out = df.copy()
    ts = pd.to_numeric(out.get("prev_target_share"), errors="coerce").fillna(0)
    snap = pd.to_numeric(out.get("prev_offense_snap_pct"), errors="coerce")
    snap = np.where(snap > 1.5, snap / 100.0, snap)
    snap = pd.Series(snap, index=out.index).fillna(0)
    bf = pd.to_numeric(out.get("prev_backfield_touch_share"), errors="coerce").fillna(0)
    rush = pd.to_numeric(out.get("prev_rush_yards"), errors="coerce").fillna(0)
    rp = pd.to_numeric(out.get("prev_route_participation"), errors="coerce").fillna(0)
    qb400 = out.get("prev_rushing_qb_400", pd.Series(False, index=out.index))
    qb400 = qb400.fillna(False).astype(bool)
    pos = out["pos"].astype(str)
    floor = pd.Series(False, index=out.index)
    floor = floor | ((pos == "QB") & (qb400 | (rush >= 200)))
    floor = floor | ((pos == "RB") & ((snap >= 0.45) | (bf >= 0.25)))
    floor = floor | ((pos == "WR") & (ts >= 0.12))
    floor = floor | ((pos == "TE") & ((ts >= 0.10) | (rp >= 0.60)))
    out["role_floor"] = floor.astype(float)
    rf = out["role_floor"]
    ctx = {
        "new_oc": out.get("new_oc", False),
        "new_dc": out.get("new_dc", False),
        "new_hc": out.get("new_hc", False),
        "new_qb": out.get("new_qb", False),
        "upcoming_sos_dvp": out.get("upcoming_sos_dvp"),
        "acquired_via_trade": out.get("acquired_via_trade", False),
        "trade_acquired_share": out.get("trade_acquired_share"),
        "qb_prior_pass_epa": out.get("qb_prior_pass_epa"),
        "ol_upgrade_draft": out.get("ol_upgrade_draft", False),
    }
    for name, series in ctx.items():
        if series is None:
            out[f"role_x_{name}"] = 0.0
            continue
        x = pd.to_numeric(series, errors="coerce")
        if x.isna().all() and series.dtype == bool or getattr(series, "dtype", None) == bool:
            x = series.fillna(False).astype(float)
        else:
            x = x.fillna(0.0)
        out[f"role_x_{name}"] = rf * x
    return out


def attach_context(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute role-floor interactions on a 2026 board after prev_* overwrite."""
    return role_floor_and_interactions(df)
