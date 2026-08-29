"""Display-only trust flags. Does not write Spec A, DraftScore, overlay scores, or pick.

P0: stop the board lying about team changes, rookies, overlay vs e_games,
refresh freshness, and ADP-vs-roster conflicts. Does not remap e_ppg.
P3: honest-minimum for team_change is a completeness downgrade + reason, not a
role remap. Interval widening is Part 4's job; this module only flags the slice.
Does not import pick_dispatch.
"""

from __future__ import annotations

import pandas as pd

from ppr_engine.config import APPLY_SEASON
from ppr_engine.paths import OUTPUT_DIR, ensure_dirs

# Collapse nflverse / ADP / PFR abbreviations so LA/LAR and ARI/AZ are not "moves".
TEAM_ALIAS = {
    "LA": "LAR",
    "LAR": "LAR",
    "AZ": "ARI",
    "ARI": "ARI",
    "JAC": "JAX",
    "JAX": "JAX",
    "WSH": "WAS",
    "WAS": "WAS",
    "GBP": "GB",
    "GNB": "GB",
    "KAN": "KC",
    "SFO": "SF",
    "TAM": "TB",
    "NOR": "NO",
    "NWE": "NE",
    "SD": "LAC",
    "OAK": "LV",
}

# P3 candidate 3: display/confidence-layer only. Not a prediction change.
TEAM_CHANGE_DOWNGRADE_REASON = "team change: new-team role unknown, N-1 share used as fallback"
_TIER_DOWN = {"high": "medium", "medium": "low", "low": "low"}


def downgrade_completeness_tier(tier: str) -> str:
    t = str(tier or "").strip().lower()
    return _TIER_DOWN.get(t, "low")


def norm_team(v) -> str:
    s = str(v or "").upper().strip()
    if s in ("", "NAN", "NONE"):
        return ""
    return TEAM_ALIAS.get(s, s)


def _as_bool(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def _pid(s) -> pd.Series:
    out = s.astype(str).str.strip()
    bad = out.isin(["", "nan", "None", "none"]) | s.isna()
    return out.where(~bad, other="")


def n1_team_map(hist: pd.DataFrame | None) -> pd.Series:
    """player_id → N-1 (apply_season-1) team from the feature matrix."""
    if hist is None or hist.empty or "player_id" not in hist.columns:
        return pd.Series(dtype=str)
    h = hist[pd.to_numeric(hist.get("season"), errors="coerce") == (APPLY_SEASON - 1)].copy()
    if h.empty or "team" not in h.columns:
        return pd.Series(dtype=str)
    h["player_id"] = _pid(h["player_id"])
    h = h[h["player_id"].ne("")]
    if h.empty:
        return pd.Series(dtype=str)
    last = h.groupby("player_id", sort=False)["team"].last()
    return last.map(norm_team)


def roster_team_map(rosters: pd.DataFrame | None, *, season: int | None = None) -> pd.Series:
    """player_id → apply-season roster team (latest week, else any row).

    nflverse rosters use ``gsis_id``; accept either that or ``player_id``.
    """
    if rosters is None or rosters.empty:
        return pd.Series(dtype=str)
    year = int(season if season is not None else APPLY_SEASON)
    r = rosters.copy()
    seas = pd.to_numeric(r.get("season"), errors="coerce")
    r = r[seas.eq(year)]
    if r.empty:
        return pd.Series(dtype=str)
    id_col = "player_id" if "player_id" in r.columns else ("gsis_id" if "gsis_id" in r.columns else None)
    if id_col is None:
        return pd.Series(dtype=str)
    r["player_id"] = _pid(r[id_col])
    r = r[r["player_id"].ne("")]
    team_col = "team" if "team" in r.columns else ("recent_team" if "recent_team" in r.columns else None)
    if team_col is None or r.empty:
        return pd.Series(dtype=str)
    if "week" in r.columns:
        r["_w"] = pd.to_numeric(r["week"], errors="coerce").fillna(-1)
        r = r.sort_values("_w")
    last = r.groupby("player_id", sort=False)[team_col].last()
    return last.map(norm_team)


def _override_games_map(overrides: pd.DataFrame | None) -> pd.Series:
    if overrides is None or overrides.empty:
        return pd.Series(dtype=float)
    o = overrides.copy()
    if "player_id" not in o.columns:
        return pd.Series(dtype=float)
    o["player_id"] = _pid(o["player_id"])
    o = o[o["player_id"].ne("")]
    mid = pd.to_numeric(o.get("expected_games_mid"), errors="coerce")
    return pd.Series(mid.values, index=o["player_id"]).groupby(level=0).last()


def attach_trust_flags(
    board: pd.DataFrame,
    *,
    hist: pd.DataFrame | None = None,
    rosters: pd.DataFrame | None = None,
    overrides: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Overwrite display trust columns. Never touches e_ppg / e_games / p_model / DraftScore."""
    out = board.copy()
    n = len(out)
    pid = _pid(out["player_id"]) if "player_id" in out.columns else pd.Series([""] * n, index=out.index)

    n1 = n1_team_map(hist)
    r26 = roster_team_map(rosters)
    out["n1_team"] = pid.map(n1).fillna("").astype(str)
    out["roster26_team"] = pid.map(r26).fillna("").astype(str)
    board_t = out["team"].map(norm_team) if "team" in out.columns else pd.Series([""] * n, index=out.index)
    n1_t = out["n1_team"].map(norm_team)
    r26_t = out["roster26_team"].map(norm_team)
    out["team_change"] = n1_t.ne("") & board_t.ne("") & n1_t.ne(board_t)
    out["adp_vs_roster_conflict"] = board_t.ne("") & r26_t.ne("") & board_t.ne(r26_t)

    matched = _as_bool(out["matched_history"]) if "matched_history" in out.columns else pd.Series(True, index=out.index)
    short = _as_bool(out["short_sample"]) if "short_sample" in out.columns else pd.Series(False, index=out.index)
    years = pd.to_numeric(out.get("years_exp"), errors="coerce") if "years_exp" in out.columns else pd.Series(pd.NA, index=out.index)
    out["limited_history"] = (~matched) | short
    # Rookie = unmatched identity or years_exp 0 / missing-on-unmatched. Short-sample veterans are not rookies.
    is_rookie = (~matched) | years.fillna(99).le(0)
    out["rookie_limited_history"] = out["limited_history"] & is_rookie

    prod = False
    if "live_overlay_production" in out.columns:
        prod = bool(_as_bool(out["live_overlay_production"]).any())
    status = out["live_status"].fillna("").astype(str) if "live_status" in out.columns else pd.Series("", index=out.index)
    labeled = ~status.str.lower().isin(["", "nan", "none"])
    out["overlay_applied_to_e_games"] = bool(prod) & labeled
    og = _override_games_map(overrides)
    out["overlay_stated_e_games"] = pd.to_numeric(pid.map(og), errors="coerce")
    notes = []
    for i in out.index:
        if not bool(labeled.loc[i]):
            notes.append("")
            continue
        stated = out.at[i, "overlay_stated_e_games"]
        eg = pd.to_numeric(pd.Series([out.at[i, "e_games"] if "e_games" in out.columns else pd.NA]), errors="coerce").iloc[0]
        st = status.loc[i]
        if bool(out.at[i, "overlay_applied_to_e_games"]):
            notes.append(f"overlay wrote e_games; label={st}")
        elif pd.notna(stated) and pd.notna(eg):
            notes.append(
                f"label only ({st}); e_games={float(eg):.2f} from injury bins; "
                f"overlay stated {float(stated):.1f}; production=false so bins were not cut"
            )
        else:
            notes.append(f"label only ({st}); e_games from injury bins; overlay production=false")
    out["overlay_e_games_note"] = notes

    # P3 honest-minimum: one-level completeness downgrade, idempotent.
    # Does not touch e_ppg / e_games / e_points / p_model / DraftScore.
    movers = out["team_change"].fillna(False)
    if not pd.api.types.is_bool_dtype(movers):
        movers = _as_bool(movers)
    already = (
        _as_bool(out["team_change_confidence_downgraded"])
        if "team_change_confidence_downgraded" in out.columns
        else pd.Series(False, index=out.index)
    )
    apply = movers & ~already
    out["team_change_role_unknown"] = movers
    out["team_change_downgrade_reason"] = ""
    out.loc[movers, "team_change_downgrade_reason"] = TEAM_CHANGE_DOWNGRADE_REASON
    if "information_confidence" in out.columns and "data_completeness" not in out.columns:
        out["data_completeness"] = out["information_confidence"]
    if "information_confidence" in out.columns:
        base = out["information_confidence"].astype(str)
        out.loc[apply, "information_confidence"] = base.loc[apply].map(downgrade_completeness_tier)
    if "data_completeness" in out.columns:
        base = out["data_completeness"].astype(str)
        out.loc[apply, "data_completeness"] = base.loc[apply].map(downgrade_completeness_tier)
    if "confidence_reasons" in out.columns:
        reasons = out["confidence_reasons"].fillna("").astype(str)
        need = apply & ~reasons.str.contains("team change: new-team role", na=False)
        out.loc[need, "confidence_reasons"] = reasons.loc[need].where(
            reasons.loc[need].eq(""), other=reasons.loc[need] + "; "
        ) + TEAM_CHANGE_DOWNGRADE_REASON
    out["team_change_confidence_downgraded"] = movers | already
    return out


def load_trust_inputs() -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]:
    hist = rosters = overrides = None
    try:
        from ppr_engine.ingest import load_table

        hist = load_table("feature_matrix")
    except (OSError, FileNotFoundError):
        hist = None
    try:
        from ppr_engine.ingest import load_table

        rosters = load_table("rosters")
    except (OSError, FileNotFoundError):
        rosters = None
    try:
        from ppr_engine.live_status import load_overrides

        overrides = load_overrides()
    except (OSError, FileNotFoundError, ImportError):
        overrides = None
    return hist, rosters, overrides


def refresh_trust_surfaces() -> dict[str, int]:
    """Patch existing board CSVs in place. Does not refit ridge / Spec A / DraftScore."""
    ensure_dirs()
    hist, rosters, overrides = load_trust_inputs()
    counts: dict[str, int] = {}
    for name in ("board_2026_8.csv", "board_2026.csv", "board_2026_6.csv", "board_2026_10.csv"):
        path = OUTPUT_DIR / name
        if not path.exists():
            continue
        df = pd.read_csv(path)
        scored = [c for c in ("e_ppg", "e_games", "e_points", "p_model", "draft_score_r1_3") if c in df.columns]
        before = df[scored].copy() if scored else None
        out = attach_trust_flags(df, hist=hist, rosters=rosters, overrides=overrides)
        if before is not None:
            after = out[scored]
            if not before.fillna(0).equals(after.fillna(0)):
                raise RuntimeError(f"trust-flag refresh mutated scores in {name}")
        out.to_csv(path, index=False)
        counts[name] = int(out["team_change"].sum()) if "team_change" in out.columns else 0
    movers = []
    primary = OUTPUT_DIR / "board_2026_8.csv"
    if primary.exists():
        b = pd.read_csv(primary)
        hit = b[_as_bool(b["team_change"]) | _as_bool(b["adp_vs_roster_conflict"])]
        for _, r in hit.iterrows():
            movers.append(
                {
                    "name": r.get("name"),
                    "pos": r.get("pos"),
                    "adp": r.get("adp"),
                    "board_team": r.get("team"),
                    "n1_team": r.get("n1_team"),
                    "roster26_team": r.get("roster26_team"),
                    "team_change": bool(r.get("team_change")),
                    "adp_vs_roster_conflict": bool(r.get("adp_vs_roster_conflict")),
                    "overlay_e_games_note": r.get("overlay_e_games_note") or "",
                }
            )
        pd.DataFrame(movers).to_csv(OUTPUT_DIR / "offseason_team_changes.csv", index=False)
        counts["movers"] = len(movers)
    patch_draft_prep_board()
    return counts


def patch_draft_prep_board() -> None:
    """Copy trust flags onto the existing draft-prep join. Does not rescore."""
    prep_path = OUTPUT_DIR / "draft_prep_board.csv"
    board_path = OUTPUT_DIR / "board_2026_8.csv"
    def_path = OUTPUT_DIR / "definitive_player_board.csv"
    if not prep_path.exists() or not board_path.exists():
        return
    prep = pd.read_csv(prep_path)
    board = pd.read_csv(board_path)
    prep["_k"] = prep["name"].astype(str).str.lower() + "|" + prep["pos"].astype(str)
    board["_k"] = board["name"].astype(str).str.lower() + "|" + board["pos"].astype(str)
    cols = [
        c
        for c in (
            "n1_team",
            "roster26_team",
            "team_change",
            "adp_vs_roster_conflict",
            "limited_history",
            "rookie_limited_history",
            "overlay_applied_to_e_games",
            "overlay_stated_e_games",
            "overlay_e_games_note",
            "team_change_role_unknown",
            "team_change_downgrade_reason",
            "team_change_confidence_downgraded",
        )
        if c in board.columns
    ]
    take = board[["_k"] + cols].drop_duplicates("_k")
    prep = prep.drop(columns=[c for c in cols if c in prep.columns], errors="ignore")
    prep = prep.merge(take, on="_k", how="left")
    if "roster26_team" in prep.columns:
        if "roster26" in prep.columns:
            nonempty = prep["roster26_team"].fillna("").astype(str).str.strip().ne("")
            prep["roster26"] = prep["roster26_team"].where(nonempty, prep["roster26"])
        else:
            prep["roster26"] = prep["roster26_team"]
    if "n1_team" in prep.columns and "n1_team" in prep.columns:
        pass
    if "team_change" in prep.columns:
        prep["chg_n1_board"] = _as_bool(prep["team_change"])
        n1 = prep["n1_team"].map(norm_team) if "n1_team" in prep.columns else pd.Series("", index=prep.index)
        r26_col = "roster26" if "roster26" in prep.columns else "roster26_team"
        r26 = prep[r26_col].map(norm_team) if r26_col in prep.columns else pd.Series("", index=prep.index)
        prep["chg_n1_r26"] = n1.ne("") & r26.ne("") & n1.ne(r26)
    if "adp_vs_roster_conflict" in prep.columns:
        prep["adp_vs_r26"] = _as_bool(prep["adp_vs_roster_conflict"])
    if def_path.exists():
        d = pd.read_csv(def_path)
        d["_k"] = d["player_name"].astype(str).str.lower() + "|" + d["position"].astype(str)
        flag_cols = [
            c
            for c in (
                "data_completeness_flags",
                "overlay_e_games_note",
                "data_completeness_tier",
                "p10_e_points",
                "p50_e_points",
                "p90_e_points",
            )
            if c in d.columns
        ]
        prep = prep.drop(columns=[c for c in flag_cols if c in prep.columns], errors="ignore")
        prep = prep.merge(d[["_k"] + flag_cols].drop_duplicates("_k"), on="_k", how="left")
        if "p10_e_points" in prep.columns and "p90_e_points" in prep.columns:
            prep["width"] = pd.to_numeric(prep["p90_e_points"], errors="coerce") - pd.to_numeric(
                prep["p10_e_points"], errors="coerce"
            )
    if "information_confidence_tier" in prep.columns:
        if "data_completeness_tier" not in prep.columns:
            prep["data_completeness_tier"] = prep["information_confidence_tier"]
        prep = prep.drop(columns=["information_confidence_tier"])
    prep = prep.drop(columns=["_k"], errors="ignore")
    prep.to_csv(prep_path, index=False)
