"""Full-PPR scoring and player-season aggregates."""

from __future__ import annotations

import pandas as pd

from ppr_engine.config import (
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
    TWO_PT_PTS,
)


def canon_pos(pos: object) -> str | None:
    if pos is None or (isinstance(pos, float) and pd.isna(pos)):
        return None
    p = str(pos).upper().strip()
    if p in {"HB", "FB", "RB/FB"}:
        return "RB"
    if p in {"QB", "RB", "WR", "TE"}:
        return "QB" if p == "QB" else p
    return None


def ppr_points(row: pd.Series) -> float:
    pass_yd = _n(row, "passing_yards")
    pass_td = _n(row, "passing_tds")
    ints = _n(row, "passing_interceptions") or _n(row, "interceptions")
    rush_yd = _n(row, "rushing_yards")
    rush_td = _n(row, "rushing_tds")
    rec = _n(row, "receptions")
    rec_yd = _n(row, "receiving_yards")
    rec_td = _n(row, "receiving_tds")
    fum = (
        _n(row, "rushing_fumbles_lost")
        + _n(row, "receiving_fumbles_lost")
        + _n(row, "sack_fumbles_lost")
        + _n(row, "fumbles_lost_total")
    )
    two = (
        _n(row, "passing_2pt_conversions")
        + _n(row, "rushing_2pt_conversions")
        + _n(row, "receiving_2pt_conversions")
    )
    return (
        pass_yd * PASS_YD_PTS
        + pass_td * PASS_TD_PTS
        + ints * INT_PTS
        + rush_yd * RUSH_YD_PTS
        + rush_td * RUSH_TD_PTS
        + rec * REC_PTS
        + rec_yd * REC_YD_PTS
        + rec_td * REC_TD_PTS
        + fum * FUM_LOST_PTS
        + two * TWO_PT_PTS
    )


def _n(row: pd.Series, col: str) -> float:
    if col not in row.index:
        return 0.0
    v = row[col]
    if pd.isna(v):
        return 0.0
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def score_weeks(weeks: pd.DataFrame) -> pd.DataFrame:
    df = weeks.copy()
    if "position" in df.columns:
        df["pos"] = df["position"].map(canon_pos)
    elif "player_position" in df.columns:
        df["pos"] = df["player_position"].map(canon_pos)
    else:
        df["pos"] = None
    df = df[df["pos"].isin(["QB", "RB", "WR", "TE"])].copy()
    df["ppr_pts"] = df.apply(ppr_points, axis=1)
    # Prefer nflverse gsis id; fall back to player_id.
    if "player_id" not in df.columns and "gsis_id" in df.columns:
        df["player_id"] = df["gsis_id"]
    return df


def aggregate_seasons(weeks: pd.DataFrame) -> pd.DataFrame:
    """One row per player-season with PPG and volume totals."""
    from ppr_engine.scoring_spec import assert_locked_scoring

    assert_locked_scoring(where="scoring.aggregate_seasons")
    scored = score_weeks(weeks)
    id_col = "player_id"
    name_col = "player_display_name" if "player_display_name" in scored.columns else "player_name"
    team_col = "team" if "team" in scored.columns else "recent_team"

    # Games played: weeks with a snap or any stat > 0.
    snap_col = None
    for c in ("offense_snaps", "snaps", "offensive_snaps"):
        if c in scored.columns:
            snap_col = c
            break

    def _played(g: pd.DataFrame) -> int:
        if snap_col:
            return int((pd.to_numeric(g[snap_col], errors="coerce").fillna(0) > 0).sum())
        return int((g["ppr_pts"].fillna(0) != 0).sum()) or len(g)

    num_cols = [
        c
        for c in scored.columns
        if c
        in {
            "ppr_pts",
            "passing_yards",
            "passing_tds",
            "interceptions",
            "passing_attempts",
            "attempts",
            "completions",
            "passing_interceptions",
            "rushing_yards",
            "rushing_tds",
            "carries",
            "rushing_attempts",
            "receptions",
            "targets",
            "receiving_yards",
            "receiving_tds",
            "receiving_fumbles_lost",
            "rushing_fumbles_lost",
            "sack_fumbles_lost",
            "passing_epa",
            "rushing_epa",
            "receiving_epa",
            "passing_air_yards",
            "receiving_air_yards",
            "receiving_yards_after_catch",
            "rushing_2pt_conversions",
            "receiving_2pt_conversions",
            "passing_2pt_conversions",
            "sacks",
            "sack_yards",
            "passing_first_downs",
            "rushing_first_downs",
            "receiving_first_downs",
        }
        and pd.api.types.is_numeric_dtype(scored[c])
    ]

    rows = []
    group_cols = [id_col, "season", "pos"]
    for keys, g in scored.groupby(group_cols, dropna=False):
        player_id, season, pos = keys
        gp = _played(g)
        if "attempts" in g.columns or "carries" in g.columns or "targets" in g.columns:
            played = (
                pd.to_numeric(g.get("attempts", 0), errors="coerce").fillna(0)
                + pd.to_numeric(g.get("carries", 0), errors="coerce").fillna(0)
                + pd.to_numeric(g.get("targets", 0), errors="coerce").fillna(0)
            )
            gp = int((played > 0).sum()) or gp
        totals = {c: float(pd.to_numeric(g[c], errors="coerce").fillna(0).sum()) for c in num_cols}
        if "sum_passing_attempts" not in {f"sum_{c}" for c in num_cols} and "attempts" in totals:
            totals["passing_attempts"] = totals["attempts"]
        pts = totals.get("ppr_pts", float(g["ppr_pts"].sum()))
        team = None
        if team_col in g.columns:
            vc = g[team_col].dropna().astype(str)
            team = vc.mode().iloc[0] if len(vc) else None
        name = None
        if name_col in g.columns:
            nn = g[name_col].dropna().astype(str)
            name = nn.mode().iloc[0] if len(nn) else None
        rows.append(
            {
                "player_id": player_id,
                "player_name": name,
                "season": int(season) if pd.notna(season) else None,
                "pos": pos,
                "team": team,
                "games": gp,
                "ppr_pts": pts,
                "ppg": pts / gp if gp else 0.0,
                **{f"sum_{c}": v for c, v in totals.items() if c != "ppr_pts"},
            }
        )
    out = pd.DataFrame(rows)
    if "sum_passing_attempts" not in out.columns and "sum_attempts" in out.columns:
        out["sum_passing_attempts"] = out["sum_attempts"]
    if "sum_interceptions" not in out.columns and "sum_passing_interceptions" in out.columns:
        out["sum_interceptions"] = out["sum_passing_interceptions"]
    out["meets_min_games"] = out["games"] >= MIN_GAMES
    return out
