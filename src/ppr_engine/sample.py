"""Elite and league-winner sample construction."""

from __future__ import annotations

import pandas as pd

from ppr_engine.config import ELITE_N, LEAGUE_WINNER_ADP, MIN_GAMES, SKILL_POSITIONS


def tag_samples(seasons: pd.DataFrame) -> pd.DataFrame:
    df = seasons.copy()
    parts = []
    for _season, sg in df.groupby("season"):
        for pos in SKILL_POSITIONS:
            g = sg[sg["pos"] == pos].copy()
            if g.empty:
                continue
            g["pos_rank_ppg"] = pd.NA
            g["pos_rank_total"] = pd.NA
            eligible = g[g["games"] >= MIN_GAMES].copy()
            if not eligible.empty:
                order = eligible.sort_values("ppg", ascending=False)
                rank_map = {pid: i for i, pid in enumerate(order["player_id"].tolist(), start=1)}
                g["pos_rank_ppg"] = g["player_id"].map(rank_map)
            tot = g.sort_values("ppr_pts", ascending=False)
            tot_map = {pid: i for i, pid in enumerate(tot["player_id"].tolist(), start=1)}
            g["pos_rank_total"] = g["player_id"].map(tot_map)
            n = ELITE_N[pos]
            g["elite"] = g["pos_rank_ppg"].le(n) & g["games"].ge(MIN_GAMES)
            parts.append(g)
    out = pd.concat(parts, ignore_index=True) if parts else df
    out["adp"] = pd.to_numeric(out.get("adp"), errors="coerce")
    out["league_winner"] = out["elite"] & (out["adp"].isna() | (out["adp"] > LEAGUE_WINNER_ADP))
    out["undrafted"] = out["adp"].isna()
    return out
