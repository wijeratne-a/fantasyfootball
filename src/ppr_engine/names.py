"""Name / ID matching for ADP boards."""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

_SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b\.?", re.I)
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")


def norm_name(name: object) -> str:
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return ""
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().replace("'", "").replace(".", " ")
    s = _SUFFIX.sub(" ", s)
    s = _NON_ALNUM.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def last_first_token(name: str) -> tuple[str, str]:
    parts = norm_name(name).split()
    if not parts:
        return "", ""
    return parts[-1], parts[0]


def attach_adp(seasons: pd.DataFrame, adp: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Left-join 8-team PPR ADP onto player-seasons by normalized name + position."""
    out = seasons.copy()
    if adp is None or adp.empty:
        out["adp"] = pd.NA
        out["adp_source"] = pd.NA
        return out

    adp_n = adp.copy()
    adp_n["pos"] = adp_n["position"].astype(str).str.upper().str.strip()
    adp_n.loc[adp_n["pos"].isin(["HB", "FB"]), "pos"] = "RB"
    adp_n["name_norm"] = adp_n["name"].map(norm_name)
    adp_n = adp_n.dropna(subset=["season", "adp"])
    adp_n["season"] = adp_n["season"].astype(int)
    # If a name+pos+season duplicates, keep the lowest ADP (most drafted).
    adp_n = adp_n.sort_values("adp").drop_duplicates(["season", "pos", "name_norm"], keep="first")

    out["name_norm"] = out["player_name"].map(norm_name)
    merged = out.merge(
        adp_n[["season", "pos", "name_norm", "adp", "source", "team"]].rename(
            columns={"team": "adp_team", "source": "adp_source"}
        ),
        on=["season", "pos", "name_norm"],
        how="left",
    )

    # Second pass: last-name + first-initial for unmatched.
    miss = merged["adp"].isna()
    if miss.any() and not adp_n.empty:
        adp_n["last"], adp_n["first"] = zip(*adp_n["name"].map(lambda n: last_first_token(n)))
        adp_n["init"] = adp_n["first"].str[:1]
        merged.loc[miss, "last"] = merged.loc[miss, "player_name"].map(lambda n: last_first_token(n)[0])
        merged.loc[miss, "init"] = merged.loc[miss, "player_name"].map(lambda n: last_first_token(n)[1][:1])
        key = ["season", "pos", "last", "init"]
        extra = adp_n.drop_duplicates(key, keep="first")[key + ["adp", "source"]].rename(
            columns={"adp": "adp2", "source": "adp_source2"}
        )
        merged = merged.merge(extra, on=key, how="left")
        fill = merged["adp"].isna() & merged["adp2"].notna()
        merged.loc[fill, "adp"] = merged.loc[fill, "adp2"]
        merged.loc[fill, "adp_source"] = merged.loc[fill, "adp_source2"]
        merged = merged.drop(columns=["adp2", "adp_source2", "last", "init"], errors="ignore")

    return merged
