"""Download and cache nflverse tables plus 8-team ADP and coaching histories."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Callable

import pandas as pd

from ppr_engine.config import (
    ALL_SEASONS,
    APPLY_SEASON,
    FFC_ADP_URL,
    LEAGUE_TEAMS,
    NFLDATA_GAMES_URL,
    SEASONS,
    WIKI_PARSE_API,
)
from ppr_engine.http_cache import fetch_json, fetch_text
from ppr_engine.paths import CACHE_DIR, ensure_dirs


def _to_pandas(df: Any) -> pd.DataFrame:
    if df is None:
        return pd.DataFrame()
    if isinstance(df, pd.DataFrame):
        return df
    if hasattr(df, "to_pandas"):
        return df.to_pandas()
    return pd.DataFrame(df)


def _parquet(name: str):
    return CACHE_DIR / f"{name}.parquet"


def save_table(name: str, df: pd.DataFrame) -> None:
    ensure_dirs()
    path = _parquet(name)
    df.to_parquet(path, index=False)
    print(f"  wrote {path.name} ({len(df):,} rows)")


def load_table(name: str) -> pd.DataFrame:
    path = _parquet(name)
    if not path.exists():
        raise FileNotFoundError(f"Missing cache {path}. Run: uv run ppr-engine ingest")
    return pd.read_parquet(path)


def cached_or_fetch(
    name: str,
    fn: Callable[[], pd.DataFrame],
    refresh: bool,
    required_seasons: list[int] | None = None,
    season_col: str = "season",
) -> pd.DataFrame:
    path = _parquet(name)
    if path.exists() and not refresh:
        df = pd.read_parquet(path)
        if required_seasons and season_col in df.columns and not df.empty:
            have = set(pd.to_numeric(df[season_col], errors="coerce").dropna().astype(int))
            need = set(int(s) for s in required_seasons)
            missing = sorted(need - have)
            if missing:
                print(f"  {name} cache missing seasons {missing[0]}–{missing[-1]} ({len(missing)} yrs); refetching")
            else:
                print(f"  cached {name} ({len(df):,} rows)")
                return df
        else:
            print(f"  cached {name} ({len(df):,} rows)")
            return df
    print(f"  fetching {name} …")
    df = fn()
    if df is None:
        df = pd.DataFrame()
    save_table(name, df)
    return df


def _load_nfl():
    import nflreadpy as nfl

    return nfl


def ingest_player_stats(nfl, seasons: list[int], refresh: bool) -> pd.DataFrame:
    def _fn():
        df = _to_pandas(nfl.load_player_stats(seasons, summary_level="week"))
        if "season_type" in df.columns:
            df = df[df["season_type"].astype(str).str.upper().isin(["REG", "REGULAR"])]
        return df

    return cached_or_fetch("player_weeks", _fn, refresh, required_seasons=seasons)


def ingest_pbp(nfl, seasons: list[int], refresh: bool) -> pd.DataFrame:
    """Keep a slim PBP so 15 seasons stay workable in memory."""
    keep = [
        "season",
        "week",
        "season_type",
        "play_id",
        "game_id",
        "posteam",
        "defteam",
        "down",
        "ydstogo",
        "yardline_100",
        "qtr",
        "game_seconds_remaining",
        "half_seconds_remaining",
        "score_differential",
        "play_type",
        "pass",
        "rush",
        "qb_dropback",
        "qb_scramble",
        "sack",
        "qb_hit",
        "complete_pass",
        "incomplete_pass",
        "interception",
        "touchdown",
        "pass_touchdown",
        "rush_touchdown",
        "two_point_attempt",
        "passer_player_id",
        "passer_player_name",
        "rusher_player_id",
        "rusher_player_name",
        "receiver_player_id",
        "receiver_player_name",
        "fantasy_player_id",
        "air_yards",
        "yards_after_catch",
        "yards_gained",
        "passing_yards",
        "rushing_yards",
        "receiving_yards",
        "epa",
        "xpass",
        "pass_oe",
        "cp",
        "cpoe",
        "xyac_mean_yardage",
        "pass_location",
        "shotgun",
        "no_huddle",
        "spread_line",
        "total_line",
        "posteam_type",
        "fixed_drive",
        "series",
        "success",
        "first_down",
        "out_of_bounds",
        "run_location",
        "run_gap",
        "ngs_air_yards",
        "time_of_day",
        "play_clock",
        "no_score_prob",
    ]

    def _fn():
        frames = []
        for season in seasons:
            raw = _to_pandas(nfl.load_pbp(season))
            if raw.empty:
                continue
            if "season_type" in raw.columns:
                raw = raw[raw["season_type"].astype(str).str.upper().isin(["REG", "REGULAR"])]
            cols = [c for c in keep if c in raw.columns]
            frames.append(raw[cols].copy())
            del raw
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    return cached_or_fetch("pbp_slim", _fn, refresh, required_seasons=seasons)


def ingest_snaps(nfl, seasons: list[int], refresh: bool) -> pd.DataFrame:
    snap_seasons = [s for s in seasons if s >= 2012]
    return cached_or_fetch(
        "snap_counts",
        lambda: _to_pandas(nfl.load_snap_counts(snap_seasons)),
        refresh,
        required_seasons=snap_seasons,
    )


def ingest_ngs(nfl, seasons: list[int], refresh: bool) -> pd.DataFrame:
    ngs_seasons = [s for s in seasons if s >= 2016]

    def _fn():
        frames = []
        for stat_type in ("passing", "receiving", "rushing"):
            try:
                df = _to_pandas(nfl.load_nextgen_stats(ngs_seasons, stat_type=stat_type))
            except Exception as exc:  # noqa: BLE001
                print(f"    NGS {stat_type} skipped: {exc}")
                continue
            if df.empty:
                continue
            df = df.copy()
            df["ngs_stat_type"] = stat_type
            frames.append(df)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    return cached_or_fetch("ngs", _fn, refresh, required_seasons=ngs_seasons)


def ingest_rosters(nfl, seasons: list[int], refresh: bool) -> pd.DataFrame:
    return cached_or_fetch(
        "rosters",
        lambda: _to_pandas(nfl.load_rosters(seasons)),
        refresh,
        required_seasons=seasons,
    )


def ingest_schedules(nfl, seasons: list[int], refresh: bool) -> pd.DataFrame:
    return cached_or_fetch(
        "schedules",
        lambda: _to_pandas(nfl.load_schedules(seasons)),
        refresh,
        required_seasons=seasons,
    )


def ingest_draft(nfl, refresh: bool) -> pd.DataFrame:
    return cached_or_fetch(
        "draft_picks",
        lambda: _to_pandas(nfl.load_draft_picks(True)),
        refresh,
    )


def ingest_depth_charts(nfl, seasons: list[int], refresh: bool) -> pd.DataFrame:
    return cached_or_fetch(
        "depth_charts",
        lambda: _to_pandas(nfl.load_depth_charts(seasons)),
        refresh,
        required_seasons=seasons,
    )


def ingest_opportunity(nfl, seasons: list[int], refresh: bool) -> pd.DataFrame:
    def _fn():
        frames = []
        for season in seasons:
            try:
                df = _to_pandas(nfl.load_ff_opportunity([season], stat_type="weekly"))
            except Exception as exc:  # noqa: BLE001
                print(f"    ffopportunity {season} skipped: {exc}")
                continue
            if df is not None and not df.empty:
                frames.append(df)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    return cached_or_fetch("ff_opportunity", _fn, refresh, required_seasons=seasons)


FTN_CHARTING_START = 2022
FTN_KEEP = [
    "nflverse_game_id",
    "nflverse_play_id",
    "ftn_game_id",
    "ftn_play_id",
    "season",
    "week",
    "is_catchable_ball",
    "is_drop",
    "is_contested_ball",
    "is_throw_away",
    "is_interception_worthy",
    "n_offense_backfield",
    "qb_location",
    "is_screen_pass",
    "is_rpo",
    "is_play_action",
    "is_motion",
]


def ingest_ftn_charting(nfl=None, seasons: list[int] | None = None, refresh: bool = False) -> pd.DataFrame:
    """FTN charting via nflverse (2022+). CC-BY-SA: attribute 'FTN Data via nflverse'."""
    if nfl is None:
        nfl = _load_nfl()
    if seasons is None:
        seasons = [s for s in SEASONS if s >= FTN_CHARTING_START]
    else:
        seasons = [s for s in seasons if s >= FTN_CHARTING_START]

    def _fn():
        frames = []
        for season in seasons:
            try:
                raw = _to_pandas(nfl.load_ftn_charting(season))
            except Exception as exc:  # noqa: BLE001
                print(f"    ftn_charting {season} skipped: {exc}")
                continue
            if raw is None or raw.empty:
                continue
            cols = [c for c in FTN_KEEP if c in raw.columns]
            if "season" not in cols and "season" not in raw.columns:
                raw = raw.copy()
                raw["season"] = season
                cols = [c for c in FTN_KEEP if c in raw.columns]
            frames.append(raw[cols].copy())
            del raw
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    return cached_or_fetch("ftn_charting", _fn, refresh, required_seasons=seasons)


def ingest_players(nfl, refresh: bool) -> pd.DataFrame:
    return cached_or_fetch("players", lambda: _to_pandas(nfl.load_players()), refresh)


def ingest_ff_ids(nfl, refresh: bool) -> pd.DataFrame:
    def _fn():
        try:
            return _to_pandas(nfl.load_ff_playerids())
        except Exception as exc:  # noqa: BLE001
            print(f"    ff_playerids skipped: {exc}")
            return pd.DataFrame()

    return cached_or_fetch("ff_playerids", _fn, refresh)


def ingest_pfr_adv(nfl, seasons: list[int], refresh: bool) -> pd.DataFrame:
    pfr_seasons = [s for s in seasons if s >= 2018]
    def _fn():
        frames = []
        for stat_type in ("pass", "rush", "rec"):
            try:
                df = _to_pandas(
                    nfl.load_pfr_advstats(pfr_seasons, stat_type=stat_type, summary_level="season")
                )
            except Exception as exc:  # noqa: BLE001
                print(f"    PFR {stat_type} skipped: {exc}")
                continue
            if df.empty:
                continue
            df = df.copy()
            df["pfr_stat_type"] = stat_type
            frames.append(df)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    return cached_or_fetch("pfr_advstats", _fn, refresh, required_seasons=pfr_seasons)


def ingest_coverage_rates(nfl, seasons: list[int], refresh: bool) -> pd.DataFrame:
    """NGS participation coverage (2016+). One row per season — not the raw play file."""
    from ppr_engine.scheme_era import coverage_from_participation

    cov_seasons = [s for s in seasons if s >= 2016]

    def _fn():
        rows = []
        for season in cov_seasons:
            try:
                raw = _to_pandas(nfl.load_participation(season))
            except Exception as exc:  # noqa: BLE001
                print(f"    participation {season} skipped: {exc}")
                continue
            if raw.empty:
                continue
            rec = coverage_from_participation(raw, season)
            if rec:
                rows.append(rec)
            del raw
        return pd.DataFrame(rows)

    return cached_or_fetch("coverage_rates", _fn, refresh, required_seasons=cov_seasons)


def ingest_injuries(nfl, seasons: list[int], refresh: bool) -> pd.DataFrame:
    """Weekly injury reports (nflverse, 2009+). Used for E[games], not spec A."""

    def _fn():
        try:
            return _to_pandas(nfl.load_injuries(seasons))
        except Exception as exc:
            print(f"  injuries fetch failed ({exc}); continuing without them")
            return pd.DataFrame()

    return cached_or_fetch("injuries", _fn, refresh, required_seasons=seasons)


def ingest_injuries_current(nfl, refresh: bool) -> pd.DataFrame:
    """Optional apply-season injury file. Empty/failed is non-fatal (nflverse 2025+ often blank)."""

    def _fn():
        try:
            df = _to_pandas(nfl.load_injuries([APPLY_SEASON]))
            if df is None or df.empty:
                print(f"  injuries_{APPLY_SEASON} empty; overlay will use curated rows only")
                return pd.DataFrame()
            return df
        except Exception as exc:
            print(f"  injuries_{APPLY_SEASON} skipped ({exc})")
            return pd.DataFrame()

    return cached_or_fetch("injuries_2026", _fn, refresh)


def ingest_trades(nfl, refresh: bool) -> pd.DataFrame:
    def _fn():
        try:
            return _to_pandas(nfl.load_trades())
        except Exception as exc:  # noqa: BLE001
            print(f"    trades skipped: {exc}")
            return pd.DataFrame()

    return cached_or_fetch("trades", _fn, refresh)


def fetch_ffc_adp(n_teams: int, years: list[int], refresh: bool = False) -> pd.DataFrame:
    """Fantasy Football Calculator PPR ADP for a league size."""
    rows: list[dict] = []
    for year in years:
        url = f"{FFC_ADP_URL}?teams={n_teams}&year={year}"
        try:
            payload, meta = fetch_json(url, refresh=refresh)
        except Exception as exc:  # noqa: BLE001
            print(f"    FFC ADP {n_teams}-team {year} failed: {exc}")
            continue
        players = []
        if isinstance(payload, dict):
            players = payload.get("players") or payload.get("adp") or []
            if not players and "status" in payload:
                players = payload.get("players") or []
        elif isinstance(payload, list):
            players = payload
        for i, p in enumerate(players, start=1):
            if not isinstance(p, dict):
                continue
            rows.append(
                {
                    "season": year,
                    "source": f"ffc_{n_teams}team_ppr",
                    "name": p.get("name") or p.get("player_name"),
                    "position": p.get("position") or p.get("pos"),
                    "team": p.get("team"),
                    "adp": _to_float(p.get("adp") or p.get("overall") or i),
                    "adp_times_drafted": p.get("times_drafted"),
                    "adp_high": p.get("high"),
                    "adp_low": p.get("low"),
                    "adp_stdev": p.get("stdev"),
                    "bye": p.get("bye"),
                    "source_url": url,
                    "fetched_at": meta.get("fetched_at"),
                }
            )
    return pd.DataFrame(rows)


def ingest_adp(refresh: bool) -> pd.DataFrame:
    """8-team PPR ADP from Fantasy Football Calculator (historical + current)."""

    def _fn():
        return fetch_ffc_adp(LEAGUE_TEAMS, list(SEASONS) + [APPLY_SEASON], refresh=refresh)

    return cached_or_fetch("adp_8team_ppr", _fn, refresh, required_seasons=list(SEASONS) + [APPLY_SEASON])


def load_or_fetch_adp(n_teams: int, *, year: int | None = None, refresh: bool = False) -> pd.DataFrame:
    """8-team from ingest cache; 6/10 fetched on demand (apply year) with 8-team scale fallback."""
    year = int(year if year is not None else APPLY_SEASON)
    if n_teams == LEAGUE_TEAMS:
        return load_table("adp_8team_ppr")
    name = f"adp_{n_teams}team_ppr"
    path_ok = True
    try:
        df = load_table(name)
        have = set(pd.to_numeric(df.get("season"), errors="coerce").dropna().astype(int))
        if year in have and not df.empty:
            return df
    except FileNotFoundError:
        path_ok = False
        df = pd.DataFrame()
    fetched = fetch_ffc_adp(n_teams, [year], refresh=refresh)
    if not fetched.empty:
        if path_ok and not df.empty:
            df = pd.concat([df[pd.to_numeric(df["season"], errors="coerce") != year], fetched], ignore_index=True)
        else:
            df = fetched
        save_table(name, df)
        return df
    print(f"  {n_teams}-team ADP missing; scaling 8-team ADP by {n_teams}/8")
    base = load_table("adp_8team_ppr")
    out = base.copy()
    out["adp"] = 1.0 + (pd.to_numeric(out["adp"], errors="coerce") - 1.0) * (n_teams / 8.0)
    out["source"] = f"ffc_8team_scaled_{n_teams}"
    return out


def ingest_coaches(refresh: bool) -> pd.DataFrame:
    """Primary HC per team-season from nflverse schedules (home_coach / away_coach).

    Falls back to nflverse/nfldata games.csv if schedule columns are missing.
    Offensive coordinators are not in this source.
    """

    def from_schedules(sched: pd.DataFrame) -> pd.DataFrame:
        if sched is None or sched.empty:
            return pd.DataFrame()
        rows = []
        for side, team_col, coach_col in (
            ("home", "home_team", "home_coach"),
            ("away", "away_team", "away_coach"),
        ):
            if team_col not in sched.columns or coach_col not in sched.columns:
                continue
            part = sched[["season", team_col, coach_col]].copy()
            part = part.rename(columns={team_col: "team", coach_col: "coach"})
            part["side"] = side
            rows.append(part)
        if not rows:
            return pd.DataFrame()
        long = pd.concat(rows, ignore_index=True).dropna(subset=["team", "coach"])
        # Modal coach per team-season (handles mid-year firings by majority of games).
        out = (
            long.groupby(["season", "team", "coach"], dropna=False)
            .size()
            .reset_index(name="games")
            .sort_values(["season", "team", "games"], ascending=[True, True, False])
            .drop_duplicates(["season", "team"], keep="first")
        )
        out["source_url"] = "nflverse_schedules"
        return out

    def _fn():
        sched_path = CACHE_DIR / "schedules.parquet"
        if sched_path.exists():
            derived = from_schedules(pd.read_parquet(sched_path))
            if not derived.empty:
                return derived
        try:
            text, meta = fetch_text(NFLDATA_GAMES_URL, refresh=refresh)
        except Exception as exc:  # noqa: BLE001
            print(f"    games.csv coaches fallback failed: {exc}")
            return pd.DataFrame()
        from io import StringIO

        games = pd.read_csv(StringIO(text))
        derived = from_schedules(games)
        if not derived.empty:
            derived["source_url"] = NFLDATA_GAMES_URL
            derived["fetched_at"] = meta.get("fetched_at")
        return derived

    return cached_or_fetch("coaches", _fn, refresh, required_seasons=list(SEASONS) + [APPLY_SEASON])


WIKI_TEAM_PAGES = {
    "ARI": "Arizona_Cardinals",
    "ATL": "Atlanta_Falcons",
    "BAL": "Baltimore_Ravens",
    "BUF": "Buffalo_Bills",
    "CAR": "Carolina_Panthers",
    "CHI": "Chicago_Bears",
    "CIN": "Cincinnati_Bengals",
    "CLE": "Cleveland_Browns",
    "DAL": "Dallas_Cowboys",
    "DEN": "Denver_Broncos",
    "DET": "Detroit_Lions",
    "GB": "Green_Bay_Packers",
    "HOU": "Houston_Texans",
    "IND": "Indianapolis_Colts",
    "JAX": "Jacksonville_Jaguars",
    "JAC": "Jacksonville_Jaguars",
    "KC": "Kansas_City_Chiefs",
    "LA": "Los_Angeles_Rams",
    "LAR": "Los_Angeles_Rams",
    "LAC": "Los_Angeles_Chargers",
    "LV": "Las_Vegas_Raiders",
    "MIA": "Miami_Dolphins",
    "MIN": "Minnesota_Vikings",
    "NE": "New_England_Patriots",
    "NO": "New_Orleans_Saints",
    "NYG": "New_York_Giants",
    "NYJ": "New_York_Jets",
    "PHI": "Philadelphia_Eagles",
    "PIT": "Pittsburgh_Steelers",
    "SEA": "Seattle_Seahawks",
    "SF": "San_Francisco_49ers",
    "TB": "Tampa_Bay_Buccaneers",
    "TEN": "Tennessee_Titans",
    "WAS": "Washington_Commanders",
    "WSH": "Washington_Commanders",
}


def _wiki_season_title(season: int, team: str) -> str:
    if team in {"WAS", "WSH"} and season <= 2021:
        return f"{season}_Washington_Football_Team_season"
    slug = WIKI_TEAM_PAGES.get(str(team).upper())
    if not slug:
        return ""
    return f"{season}_{slug}_season"


def _parse_coord_infobox(html: str) -> tuple[str | None, str | None]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    box = soup.select_one("table.infobox")
    if box is None:
        return None, None
    oc = dc = None
    for row in box.select("tr"):
        th = row.find("th")
        td = row.find("td")
        if th is None or td is None:
            continue
        label = th.get_text(" ", strip=True).lower()
        val = td.get_text(" ", strip=True)
        val = val.split("[")[0].split("(")[0].strip()
        if not val:
            continue
        if "offensive coordinator" in label or label in {"off. coordinator", "oc"}:
            oc = val
        elif "defensive coordinator" in label or label in {"def. coordinator", "dc"}:
            dc = val
    return oc, dc


def ingest_coordinators(refresh: bool = False) -> pd.DataFrame:
    """OC/DC by team-season from Wikipedia team-season infoboxes (cached)."""

    def _fn():
        rows = []
        teams = sorted({t for t in WIKI_TEAM_PAGES if t not in {"JAC", "LA", "WSH"}})
        seasons = list(dict.fromkeys(SEASONS + [APPLY_SEASON]))
        for season in seasons:
            for team in teams:
                title = _wiki_season_title(season, team)
                if not title:
                    continue
                url = (
                    f"{WIKI_PARSE_API}?action=parse&page={title}"
                    f"&prop=text&format=json&redirects=1"
                )
                try:
                    payload, meta = fetch_json(url, refresh=refresh, pause_s=1.2, retries=3)
                except Exception as exc:  # noqa: BLE001
                    print(f"    wiki {title} failed: {exc}")
                    continue
                if not isinstance(payload, dict) or "error" in payload:
                    continue
                html = ((payload.get("parse") or {}).get("text") or {}).get("*") or ""
                oc, dc = _parse_coord_infobox(html)
                rows.append(
                    {
                        "season": season,
                        "team": team,
                        "oc": oc,
                        "dc": dc,
                        "source_url": url,
                        "fetched_at": meta.get("fetched_at"),
                    }
                )
        return pd.DataFrame(rows)

    return cached_or_fetch("coordinators", _fn, refresh)


def _to_float(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def write_ingest_manifest(ok: dict[str, int]) -> None:
    ensure_dirs()
    manifest = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "seasons": SEASONS,
        "apply_season": APPLY_SEASON,
        "tables": ok,
    }
    path = CACHE_DIR / "ingest_manifest.json"
    path.write_text(json.dumps(manifest, indent=2))
    print(f"  wrote {path.name}")


def run_ingest(refresh: bool = False) -> dict[str, int]:
    ensure_dirs()
    nfl = _load_nfl()
    hist = SEASONS
    # Rosters/schedules/draft also need the apply year for 2026 offseason flags.
    hist_plus = list(dict.fromkeys(SEASONS + [APPLY_SEASON]))

    tables: dict[str, pd.DataFrame] = {}
    tables["player_weeks"] = ingest_player_stats(nfl, hist, refresh)
    tables["pbp_slim"] = ingest_pbp(nfl, hist, refresh)
    tables["snap_counts"] = ingest_snaps(nfl, hist, refresh)
    tables["ngs"] = ingest_ngs(nfl, hist, refresh)
    tables["rosters"] = ingest_rosters(nfl, hist_plus, refresh)
    tables["schedules"] = ingest_schedules(nfl, hist_plus, refresh)
    tables["draft_picks"] = ingest_draft(nfl, refresh)
    tables["depth_charts"] = ingest_depth_charts(nfl, hist_plus, refresh)
    tables["ff_opportunity"] = ingest_opportunity(nfl, hist, refresh)
    tables["players"] = ingest_players(nfl, refresh)
    tables["ff_playerids"] = ingest_ff_ids(nfl, refresh)
    tables["pfr_advstats"] = ingest_pfr_adv(nfl, hist, refresh)
    tables["coverage_rates"] = ingest_coverage_rates(nfl, hist, refresh)
    try:
        from ppr_engine.participation_routes import ingest_participation_dropbacks

        tables["participation_dropbacks"] = ingest_participation_dropbacks(refresh)
    except Exception as exc:  # noqa: BLE001
        print(f"  participation_dropbacks skipped ({exc})")
    try:
        tables["ftn_charting"] = ingest_ftn_charting(nfl, hist, refresh)
    except Exception as exc:  # noqa: BLE001
        print(f"  ftn_charting skipped ({exc})")
    tables["trades"] = ingest_trades(nfl, refresh)
    tables["injuries"] = ingest_injuries(nfl, hist, refresh)
    tables["injuries_2026"] = ingest_injuries_current(nfl, refresh)
    tables["adp_8team_ppr"] = ingest_adp(refresh)
    try:
        from ppr_engine.adp_snapshots import snapshot_adp

        snapshot_adp(tables["adp_8team_ppr"], n_teams=LEAGUE_TEAMS)
    except Exception as exc:  # noqa: BLE001
        print(f"  adp snapshot skipped ({exc})")
    tables["coaches"] = ingest_coaches(refresh)
    tables["coordinators"] = ingest_coordinators(refresh)

    counts = {k: int(len(v)) for k, v in tables.items()}
    write_ingest_manifest(counts)
    return counts
