"""Player-season dropback on-field rates from nflverse participation.

This is NOT charted true routes. nflverse `route` is the primary (targeted)
receiver's route type only. There is no per-player pass-block vs route flag.
WR/TE/RB on the field for a dropback is labeled pbp_participation_on_field.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ppr_engine.ingest import _load_nfl, _to_pandas, cached_or_fetch, load_table
from ppr_engine.pbp_features import _flag, slim_regular

SKILL_PLAY_POS = {"WR", "TE", "RB", "FB", "HB"}
PARTICIPATION_START = 2016


def _roster_pos_map(rosters: pd.DataFrame, season: int) -> pd.DataFrame:
    if rosters is None or rosters.empty:
        return pd.DataFrame(columns=["gsis_id", "position"])
    r = rosters[pd.to_numeric(rosters["season"], errors="coerce") == season].copy()
    pid = r["gsis_id"] if "gsis_id" in r.columns else r.get("player_id")
    r = r.assign(gsis_id=pid)
    r["position"] = r["position"].astype(str).str.upper()
    r = r[r["gsis_id"].notna() & r["gsis_id"].astype(str).str.len().ge(8)]
    r["gsis_id"] = r["gsis_id"].astype(str)
    # One position per player-season (mode).
    out = (
        r.groupby("gsis_id")["position"]
        .agg(lambda s: s.mode().iloc[0] if len(s.mode()) else s.iloc[0])
        .reset_index()
    )
    return out


def _explode_offense(part: pd.DataFrame) -> pd.DataFrame:
    p = part.copy()
    gid = "nflverse_game_id" if "nflverse_game_id" in p.columns else "game_id"
    p = p.rename(columns={gid: "game_id"})
    p["play_id"] = pd.to_numeric(p["play_id"], errors="coerce")
    p = p.dropna(subset=["game_id", "play_id"])
    p["play_id"] = p["play_id"].astype(np.int64)
    ids = p["offense_players"].fillna("").astype(str).str.split(";")
    has_pos = "offense_positions" in p.columns
    pos = p["offense_positions"].fillna("").astype(str).str.split(";") if has_pos else None
    pairs = []
    if pos is None:
        for id_list in ids:
            pairs.append([(x.strip(), "") for x in id_list if str(x).strip()])
    else:
        for id_list, pos_list in zip(ids, pos):
            id_list = [x.strip() for x in id_list if str(x).strip()]
            pos_list = [x.strip() for x in pos_list]
            n = min(len(id_list), len(pos_list)) if pos_list else len(id_list)
            if pos_list:
                pairs.append(list(zip(id_list[:n], [x.upper() for x in pos_list[:n]])))
            else:
                pairs.append([(x, "") for x in id_list])
    p = p.drop(columns=["offense_players", "offense_positions"], errors="ignore")
    p["_pairs"] = pairs
    exp = p.explode("_pairs", ignore_index=True)
    exp = exp[exp["_pairs"].notna()]
    exp["player_id"] = exp["_pairs"].map(lambda x: x[0] if isinstance(x, tuple) else None)
    exp["play_pos"] = exp["_pairs"].map(lambda x: x[1] if isinstance(x, tuple) and len(x) > 1 else "")
    exp = exp.drop(columns=["_pairs"])
    exp["player_id"] = exp["player_id"].astype(str).str.strip()
    exp = exp[exp["player_id"].str.len() >= 8]
    return exp


def _pbp_dropbacks(pbp: pd.DataFrame) -> pd.DataFrame:
    df = slim_regular(pbp)
    is_pass = _flag(df, "pass") | (df.get("play_type", pd.Series(index=df.index)).astype(str) == "pass")
    is_drop = _flag(df, "qb_dropback") | is_pass
    out = df.loc[is_drop, ["season", "week", "game_id", "play_id", "posteam"]].copy()
    out["play_id"] = pd.to_numeric(out["play_id"], errors="coerce")
    out = out.dropna(subset=["game_id", "play_id"])
    out["play_id"] = out["play_id"].astype(np.int64)
    out["is_pass_play"] = True
    return out


def aggregate_season(
    part: pd.DataFrame,
    pbp_drops: pd.DataFrame,
    season: int,
    roster_pos: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    diag = {
        "season": season,
        "participation_plays": int(len(part)),
        "participation_cols": ",".join(sorted(part.columns.astype(str))),
        "has_route_col": bool("route" in part.columns),
        "has_was_pressure": bool("was_pressure" in part.columns),
        "has_offense_players": bool("offense_players" in part.columns),
        "has_offense_positions": bool("offense_positions" in part.columns),
        "has_pass_block_col": bool(any("block" in c.lower() and "punt" not in c.lower() for c in part.columns)),
        "route_nonempty_rate": None,
        "dropbacks_in_pbp": int(len(pbp_drops)),
        "dropbacks_matched": 0,
        "skill_on_field_rows": 0,
        "missing_week_rate": None,
        "missing_team_rate": None,
        "te_pass_block_excluded": False,
        "is_true_route_metric": False,
        "route_col_meaning": "primary targeted receiver route type only, not all route-runners",
    }
    if part.empty or pbp_drops.empty or "offense_players" not in part.columns:
        return pd.DataFrame(), diag
    if "route" in part.columns:
        rt = part["route"].astype(str).str.strip()
        diag["route_nonempty_rate"] = float((rt.ne("") & ~rt.isin(["nan", "None", "<NA>"])).mean())
    exp = _explode_offense(part)
    if roster_pos is not None and not roster_pos.empty:
        exp = exp.merge(roster_pos, left_on="player_id", right_on="gsis_id", how="left")
        play = exp["play_pos"].astype(str).str.upper().replace({"": np.nan, "NAN": np.nan})
        exp["play_pos"] = play.where(play.notna() & play.ne("NAN"), exp.get("position"))
    skill = exp["play_pos"].astype(str).str.upper().str.replace(" ", "", regex=False)
    skill = skill.replace({"FB": "RB", "HB": "RB"})
    exp = exp[skill.isin(SKILL_PLAY_POS | {"RB"})]
    exp = exp.copy()
    exp["play_pos"] = skill.reindex(exp.index)
    diag["skill_on_field_rows"] = int(len(exp))
    joined = exp.merge(pbp_drops, on=["game_id", "play_id"], how="inner")
    diag["dropbacks_matched"] = int(joined[["game_id", "play_id"]].drop_duplicates().shape[0]) if not joined.empty else 0
    if "week" in joined.columns and not joined.empty:
        diag["missing_week_rate"] = float(pd.to_numeric(joined["week"], errors="coerce").isna().mean())
    team_col = "posteam" if "posteam" in joined.columns else "possession_team"
    if team_col in joined.columns and not joined.empty:
        diag["missing_team_rate"] = float(joined[team_col].isna().mean())
    if joined.empty:
        return pd.DataFrame(), diag

    team_db = (
        pbp_drops.groupby(["season", "posteam"], dropna=False)
        .size()
        .rename("team_dropbacks_part")
        .reset_index()
        .rename(columns={"posteam": "team"})
    )
    player = (
        joined.groupby(["season", "player_id", "play_pos"], dropna=False)
        .agg(
            dropback_on_field=("play_id", "size"),
            games=("game_id", "nunique"),
            team=(team_col, lambda s: s.mode().iloc[0] if len(s.dropna()) and len(s.mode()) else (s.iloc[0] if len(s) else None)),
        )
        .reset_index()
    )
    player = player.sort_values("dropback_on_field", ascending=False).drop_duplicates(
        ["season", "player_id"], keep="first"
    )
    player = player.merge(team_db, on=["season", "team"], how="left")
    player["pbp_inferred_route_share"] = player["dropback_on_field"] / player["team_dropbacks_part"].replace(
        0, np.nan
    )
    player["is_route_inferred"] = True
    player["is_true_route_metric"] = False
    player["te_pass_block_excluded"] = False
    player["route_measurement_tier"] = "pbp_participation_on_field"
    player["pbp_inferred_route_share_is_true_route"] = False
    return player, diag


def build_participation_dropbacks(nfl: Any, pbp: pd.DataFrame, seasons: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cov = [s for s in seasons if s >= PARTICIPATION_START]
    frames = []
    diags = []
    pbp_drops = _pbp_dropbacks(pbp)
    try:
        rosters = load_table("rosters")
    except FileNotFoundError:
        rosters = pd.DataFrame()
    for season in cov:
        print(f"    participation dropbacks {int(season)} …", flush=True)
        try:
            raw = _to_pandas(nfl.load_participation(int(season)))
        except Exception as exc:  # noqa: BLE001
            print(f"    participation {season} skipped: {exc}")
            diags.append({"season": season, "error": str(exc)})
            continue
        if raw is None or raw.empty:
            diags.append({"season": season, "error": "empty"})
            continue
        season_drops = pbp_drops[pd.to_numeric(pbp_drops["season"], errors="coerce") == int(season)]
        rpos = _roster_pos_map(rosters, int(season))
        player, diag = aggregate_season(raw, season_drops, int(season), rpos)
        diags.append(diag)
        if not player.empty:
            frames.append(player)
        del raw
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return out, pd.DataFrame(diags)


def ingest_participation_dropbacks(refresh: bool = False) -> pd.DataFrame:
    """Cache player-season dropback-on-field rates. Safe no-op if nflverse fails."""

    def _fn():
        nfl = _load_nfl()
        pbp = load_table("pbp_slim")
        seasons = sorted(pd.to_numeric(pbp["season"], errors="coerce").dropna().astype(int).unique())
        players, diag = build_participation_dropbacks(nfl, pbp, list(seasons))
        from ppr_engine.ingest import save_table

        if not diag.empty:
            save_table("participation_dropback_diagnostics", diag)
        return players

    return cached_or_fetch(
        "participation_dropbacks",
        _fn,
        refresh,
    )
