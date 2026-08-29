"""Compare pre/post live ingest boards and timestamp every source table.

Reporting only. Does not write Spec A, DraftScore, slot policy, overlay, or pick.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ppr_engine.config import LEAGUE_TEAMS
from ppr_engine.paths import CACHE_DIR, OUTPUT_DIR, ensure_dirs

# 8-team snake: ADP 1–8 round 1, 9–16 round 2, … DRAFT_BANDS r1_3 / r4_6 / r7_plus.
def adp_round(adp) -> int | None:
    try:
        x = float(adp)
    except (TypeError, ValueError):
        return None
    if pd.isna(x) or x <= 0:
        return None
    return int((x - 1) // LEAGUE_TEAMS) + 1


def adp_band(adp) -> str:
    rnd = adp_round(adp)
    if rnd is None:
        return "unknown"
    if rnd <= 3:
        return "r1_3"
    if rnd <= 6:
        return "r4_6"
    return "r7_plus"


def _mtime_iso(path: Path) -> str:
    if not path.exists():
        return ""
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()


def _col_max_iso(df: pd.DataFrame, cols: tuple[str, ...]) -> str:
    for c in cols:
        if c not in df.columns:
            continue
        s = pd.to_datetime(df[c], errors="coerce", utc=True)
        if s.notna().any():
            return str(s.max())
    return ""


def classify_payload(
    name: str,
    df: pd.DataFrame | None,
    *,
    file_missing: bool,
    static: bool = False,
) -> tuple[str, str]:
    """Split fetch mtime (refresh_status) from payload recency (data_current_through).

    refresh_status is about the file on disk. data_current_through is about
    whether the *contents* are current for APPLY_SEASON.
    """
    from ppr_engine.config import APPLY_SEASON

    if static:
        return "static_by_design", "coefficients/constants; not a live feed"
    if file_missing or df is None:
        return "missing", ""
    if name == "injuries_2026":
        if df.empty:
            return "fetched_empty", ""
        return "live", f"rows={len(df)}"
    if name == "depth_charts" and "season" in df.columns:
        mx = pd.to_numeric(df["season"], errors="coerce").max()
        if pd.isna(mx):
            return "stale_payload", ""
        if int(mx) < APPLY_SEASON:
            return "stale_payload", f"max_season={int(mx)}"
        return "live", f"max_season={int(mx)}"
    if name == "injuries" and "date_modified" in df.columns:
        dm = pd.to_datetime(df["date_modified"], errors="coerce", utc=True)
        mx = dm.max()
        through = "" if pd.isna(mx) else str(mx)
        if pd.notna(mx) and getattr(mx, "year", APPLY_SEASON) < APPLY_SEASON:
            return "stale_payload", through
        return "live", through
    if name == "adp_8team_ppr" and "season" in df.columns:
        seas = pd.to_numeric(df["season"], errors="coerce")
        mx = seas.max()
        if pd.notna(mx) and int(mx) >= APPLY_SEASON:
            cur = int(seas.eq(seas.max()).sum())
            return "live", f"max_season={int(mx)}; current_season_rows={cur}"
        return "stale_payload", f"max_season={mx}"
    if name == "coordinators" and "season" in df.columns:
        seas = pd.to_numeric(df["season"], errors="coerce")
        y = df[seas.eq(APPLY_SEASON)]
        miss = 0
        if len(y) and "oc" in y.columns:
            miss = int((y["oc"].isna() | y["oc"].astype(str).isin(["", "None", "nan"])).sum())
        through = f"{APPLY_SEASON} rows={len(y)} missing_oc={miss}"
        if miss or y.empty:
            return "live_incomplete", through
        return "live", through
    if "season" in df.columns:
        mx = pd.to_numeric(df["season"], errors="coerce").max()
        if pd.notna(mx):
            return "live", f"max_season={int(mx)}"
    return "live", ""


def source_freshness() -> pd.DataFrame:
    ensure_dirs()
    manifest = {}
    man_path = CACHE_DIR / "ingest_manifest.json"
    if man_path.exists():
        manifest = json.loads(man_path.read_text())
    fetched_at = str(manifest.get("fetched_at") or "")
    tables = [
        ("player_weeks", "live", "Weekly player stats (nflverse). Historical seasons; not a 2026 in-season feed."),
        ("pbp_slim", "live", "Play-by-play slim used for volume shares. Historical through last completed season."),
        ("snap_counts", "live", "Snap counts. Historical."),
        ("ngs", "live", "Next Gen Stats. Historical."),
        ("rosters", "live", "Rosters including apply-season offseason file."),
        ("schedules", "live", "Schedules including apply-season (bye weeks, coaches)."),
        ("draft_picks", "live", "NFL draft capital. Static after the 2026 draft."),
        ("depth_charts", "live", "nflverse depth charts. Cache max season is 2024 (2025/2026 charts are not in this feed). Unused in e_ppg; role comes from N-1 PBP shares."),
        ("ff_opportunity", "live", "Fantasy opportunity. Historical."),
        ("players", "live", "nflverse players / GSIS ids."),
        ("ff_playerids", "live", "FantasyPros / nflverse id crosswalk."),
        ("pfr_advstats", "live", "PFR advanced stats. Historical."),
        ("coverage_rates", "live", "Join coverage diagnostic table."),
        ("participation_dropbacks", "live", "Participation dropbacks for route context. Historical."),
        ("ftn_charting", "live", "FTN charting if available. Historical."),
        ("trades", "live", "nflverse trades. Lag possible vs news."),
        ("injuries", "live", "Historical weekly injury reports through last completed season."),
        ("injuries_2026", "live", "Apply-season injury file. Often empty in August; overlay remains production=false."),
        ("adp_8team_ppr", "live", "Fantasy Football Calculator 8-team PPR ADP (current + historical years)."),
        ("coaches", "live", "Head coaches from schedules. Mid-offseason HC changes need a completed schedule row."),
        ("coordinators", "live", "Wikipedia OC/DC infoboxes. This refresh hit HTTP 429 on many team-seasons; 2025/2026 OC fields are incomplete. Spec A does not consume OC flags."),
    ]
    rows = []
    for name, status, notes in tables:
        path = CACHE_DIR / f"{name}.parquet"
        ts = _mtime_iso(path)
        n_affected = ""
        extra = notes
        current_through = ""
        if path.exists():
            try:
                df = pd.read_parquet(path)
                payload_status, current_through = classify_payload(name, df, file_missing=False)
                status = payload_status
                col_ts = _col_max_iso(df, ("fetched_at", "last_modified", "update_date", "date", "report_date"))
                if col_ts:
                    extra = f"{notes} Column timestamp max={col_ts}."
                if name == "adp_8team_ppr" and "season" in df.columns:
                    seas = pd.to_numeric(df["season"], errors="coerce")
                    cur = df[seas.eq(seas.max())]
                    extra += f" Current-season rows={len(cur)}; fetched_at max={_col_max_iso(cur, ('fetched_at',))}."
                if name == "injuries_2026":
                    extra += f" rows={len(df)}."
                    if df.empty:
                        extra += " Empty file: 2026 in-season injury reports are not yet a live nflverse feed. Current-season flags on the board come from curated data/injury_overrides.csv and do not write e_games while overlay production=false."
                if name == "injuries" and "date_modified" in df.columns:
                    dm = pd.to_datetime(df["date_modified"], errors="coerce", utc=True)
                    extra += f" date_modified max={dm.max()}."
                if name == "coordinators":
                    seas = pd.to_numeric(df.get("season"), errors="coerce")
                    y = df[seas.eq(2026)] if seas is not None else df.iloc[0:0]
                    miss = int((y["oc"].isna() | y["oc"].astype(str).isin(["", "None", "nan"])).sum()) if len(y) and "oc" in y.columns else 0
                    extra += f" 2026 rows={len(y)} missing_oc={miss}."
                if name == "depth_charts" and "season" in df.columns:
                    extra += f" max_season={pd.to_numeric(df['season'], errors='coerce').max()}."
            except Exception as exc:  # noqa: BLE001
                extra = f"{notes} Read failed: {exc}"
                status = "missing"
        else:
            extra = f"{notes} File missing after ingest."
            status = "missing"
        rows.append(
            {
                "data_source": name,
                "last_refresh_timestamp": ts or fetched_at,
                "refresh_status": status,
                "data_current_through": current_through,
                "players_materially_affected": n_affected,
                "notes": extra,
            }
        )
    rows.append(
        {
            "data_source": "ingest_manifest",
            "last_refresh_timestamp": fetched_at,
            "refresh_status": "live",
            "data_current_through": fetched_at,
            "players_materially_affected": "",
            "notes": f"tables={manifest.get('tables')}",
        }
    )
    rows.append(
        {
            "data_source": "e_ppg_ridge_coefficients",
            "last_refresh_timestamp": fetched_at,
            "refresh_status": "static_by_design",
            "data_current_through": "coefficients/constants; not a live feed",
            "players_materially_affected": "",
            "notes": (
                "apply_2026 refits ridge on historical eligible seasons with the established pooled protocol. "
                "Coefficients are not ad-hoc retrained on 2026 ADP. v6a remains unpromoted."
            ),
        }
    )
    rows.append(
        {
            "data_source": "e_games_injury_bins",
            "last_refresh_timestamp": fetched_at,
            "refresh_status": "static_by_design",
            "data_current_through": "coefficients/constants; not a live feed",
            "players_materially_affected": "",
            "notes": (
                "Bin multipliers and shrinkage constants stay at last-validated values. "
                "Hazard model is not swapped in. Injury *inputs* (Out weeks) are live via the never-listed fill."
            ),
        }
    )
    rows.append(
        {
            "data_source": "spec_a_p_elite",
            "last_refresh_timestamp": fetched_at,
            "refresh_status": "static_by_design",
            "data_current_through": "coefficients/constants; not a live feed",
            "players_materially_affected": "",
            "notes": "PE_FEATURES_A linear logit. Trees lost. Not modified this task.",
        }
    )
    return pd.DataFrame(rows)


def compare_boards(
    before: pd.DataFrame,
    after: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    def key(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["_k"] = out["name"].astype(str).str.lower() + "|" + out["pos"].astype(str)
        return out

    b = key(before)
    a = key(after)
    merged = a.merge(b, on="_k", how="outer", suffixes=("_after", "_before"), indicator=True)
    adp_moves = []
    inj_moves = []
    roster_flags = []
    def _first(*vals):
        for v in vals:
            if v is None:
                continue
            if isinstance(v, float) and pd.isna(v):
                continue
            s = str(v).strip()
            if s.lower() in ("", "nan", "none"):
                continue
            return v
        return None

    for _, r in merged.iterrows():
        name = _first(r.get("name_after"), r.get("name_before"))
        pos = _first(r.get("pos_after"), r.get("pos_before"))
        if r["_merge"] == "left_only":
            roster_flags.append(
                {
                    "player": name,
                    "pos": pos,
                    "change": "added_to_board",
                    "notes": "On refreshed ADP board, not on pre-refresh snapshot.",
                }
            )
            continue
        if r["_merge"] == "right_only":
            roster_flags.append(
                {
                    "player": name,
                    "pos": pos,
                    "change": "dropped_from_board",
                    "notes": "Was on pre-refresh snapshot, missing after refresh.",
                }
            )
            continue
        band_b, band_a = adp_band(r.get("adp_before")), adp_band(r.get("adp_after"))
        rnd_b, rnd_a = adp_round(r.get("adp_before")), adp_round(r.get("adp_after"))
        if band_b != band_a or (rnd_b is not None and rnd_a is not None and rnd_b != rnd_a):
            adp_moves.append(
                {
                    "player": name,
                    "pos": pos,
                    "adp_before": r.get("adp_before"),
                    "adp_after": r.get("adp_after"),
                    "round_before": rnd_b,
                    "round_after": rnd_a,
                    "band_before": band_b,
                    "band_after": band_a,
                    "tier_changed": band_b != band_a,
                }
            )
        inj_b = pd.to_numeric(pd.Series([r.get("prev_injury_out_weeks_before")]), errors="coerce").iloc[0]
        inj_a = pd.to_numeric(pd.Series([r.get("prev_injury_out_weeks_after")]), errors="coerce").iloc[0]
        weeks_changed = (pd.isna(inj_b) != pd.isna(inj_a)) or (
            pd.notna(inj_b) and pd.notna(inj_a) and abs(float(inj_a) - float(inj_b)) > 1e-9
        )
        if weeks_changed:
            inj_moves.append(
                {
                    "player": name,
                    "pos": pos,
                    "prev_injury_out_weeks_before": None if pd.isna(inj_b) else float(inj_b),
                    "prev_injury_out_weeks_after": None if pd.isna(inj_a) else float(inj_a),
                    "was_nan_before": bool(pd.isna(inj_b)),
                    "is_nan_after": bool(pd.isna(inj_a)),
                    "fill_path": "never-listed → 0 if covered season; unmatched stay NaN",
                    "live_status_before": "",
                    "live_status_after": "",
                    "change_kind": "prev_injury_out_weeks",
                }
            )
        team_b, team_a = str(r.get("team_before") or ""), str(r.get("team_after") or "")
        if team_b and team_a and team_b != team_a and team_b.lower() != "nan" and team_a.lower() != "nan":
            roster_flags.append(
                {
                    "player": name,
                    "pos": pos,
                    "change": "team_change",
                    "notes": f"{team_b} → {team_a}",
                }
            )
        live_b = str(_first(r.get("live_status_before")) or "")
        live_a = str(_first(r.get("live_status_after")) or "")
        if live_b != live_a:
            inj_moves.append(
                {
                    "player": name,
                    "pos": pos,
                    "prev_injury_out_weeks_before": None if pd.isna(inj_b) else float(inj_b),
                    "prev_injury_out_weeks_after": None if pd.isna(inj_a) else float(inj_a),
                    "was_nan_before": bool(pd.isna(inj_b)),
                    "is_nan_after": bool(pd.isna(inj_a)),
                    "fill_path": "never-listed → 0 if covered season; unmatched stay NaN",
                    "live_status_before": live_b or "",
                    "live_status_after": live_a or "",
                    "change_kind": "live_status" if (pd.isna(inj_b) == pd.isna(inj_a) and (pd.isna(inj_b) or abs(float(inj_a) - float(inj_b)) < 1e-9)) else "injury_weeks_and_live_status",
                }
            )
    return {
        "adp_tier_moves": pd.DataFrame(adp_moves),
        "injury_listing_changes": pd.DataFrame(inj_moves),
        "roster_depth_flags": pd.DataFrame(roster_flags),
    }


def write_live_data_refresh_report(
    *,
    before_path: Path | None = None,
    after_path: Path | None = None,
    adp_moves: pd.DataFrame | None = None,
    inj_moves: pd.DataFrame | None = None,
    roster_flags: pd.DataFrame | None = None,
) -> pd.DataFrame:
    ensure_dirs()
    freshness = source_freshness()
    before_path = before_path or (OUTPUT_DIR / "board_2026_8_pre_live_refresh.csv")
    after_path = after_path or (OUTPUT_DIR / "board_2026_8.csv")
    if before_path.exists() and after_path.exists() and adp_moves is None:
        diffs = compare_boards(pd.read_csv(before_path), pd.read_csv(after_path))
        adp_moves = diffs["adp_tier_moves"]
        inj_moves = diffs["injury_listing_changes"]
        roster_flags = diffs["roster_depth_flags"]
        adp_moves.to_csv(OUTPUT_DIR / "live_adp_tier_moves.csv", index=False)
        inj_moves.to_csv(OUTPUT_DIR / "live_injury_listing_changes.csv", index=False)
        roster_flags.to_csv(OUTPUT_DIR / "live_roster_depth_flags.csv", index=False)

    def names(df: pd.DataFrame | None, col: str = "player") -> str:
        if df is None or df.empty or col not in df.columns:
            return "none"
        return "; ".join(str(x) for x in df[col].head(25).tolist()) + (
            f" (+{len(df) - 25} more)" if len(df) > 25 else ""
        )

    overlay = freshness.copy()
    # Stamp material-player lists onto the live rows they belong to.
    for i, row in overlay.iterrows():
        src = row["data_source"]
        if src == "adp_8team_ppr":
            overlay.at[i, "players_materially_affected"] = names(adp_moves)
        elif src in ("injuries", "injuries_2026"):
            overlay.at[i, "players_materially_affected"] = names(inj_moves)
        elif src in ("rosters", "depth_charts", "trades"):
            overlay.at[i, "players_materially_affected"] = names(roster_flags)
    overlay.to_csv(OUTPUT_DIR / "live_data_refresh_report.csv", index=False)
    return overlay
