"""Traveling OC / play-caller tendency profiles. Research only.

Replaces the already-rejected binary new_oc residual with a shrunk, identity-linked
profile that carries across jobs. Does not write org_features.py production usage,
Spec A, DraftScore, overlay, or pick.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ppr_engine.config import BACKTEST_SEASONS, SEASONS, SKILL_POSITIONS
from ppr_engine.ingest import cached_or_fetch, load_table, _load_nfl, _to_pandas
from ppr_engine.paths import CACHE_DIR, OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.points import _fit_ridge, _predict_ridge
from ppr_engine.ppg_v4 import BOOT_SEED, N_BOOT, shrink_series, year_block_delta_ci
from ppr_engine.projection_baseline import COHORTS, assign_cohort, prior_ppg_col, shrink_prior_ppg
from ppr_engine.scoring_spec import assert_locked_scoring, scoring_hash

MODEL_VERSION = "oc_profiles_2026.08.25_research"
NEUTRAL_SCORE_ABS = 8
NEUTRAL_DOWNS = {1, 2}
NEUTRAL_HALF_SECONDS = 120
RECENCY_DECAY = 0.70
SHRINK_K = 8.0
PERSONNEL_START = 2016
OC_FEATURES = [
    "oc_nspr_vs_league",
    "oc_pace_vs_league",
    "oc_11_rate_vs_league",
    "oc_rz_pass_vs_league",
    "oc_gl_run_vs_league",
]
NICK_TO_ABBR = {
    "Cardinals": "ARI",
    "Falcons": "ATL",
    "Ravens": "BAL",
    "Bills": "BUF",
    "Panthers": "CAR",
    "Bears": "CHI",
    "Bengals": "CIN",
    "Browns": "CLE",
    "Cowboys": "DAL",
    "Broncos": "DEN",
    "Lions": "DET",
    "Packers": "GB",
    "Texans": "HOU",
    "Colts": "IND",
    "Jaguars": "JAX",
    "Chiefs": "KC",
    "Rams": "LA",
    "Chargers": "LAC",
    "Raiders": "LV",
    "Dolphins": "MIA",
    "Vikings": "MIN",
    "Patriots": "NE",
    "Saints": "NO",
    "Giants": "NYG",
    "Jets": "NYJ",
    "Eagles": "PHI",
    "Steelers": "PIT",
    "Seahawks": "SEA",
    "49ers": "SF",
    "Buccaneers": "TB",
    "Titans": "TEN",
    "Redskins": "WAS",
    "Washington": "WAS",
    "Commanders": "WAS",
}


def _canon_team(team) -> str:
    t = str(team).strip().upper()
    return {"STL": "LA", "LAR": "LA", "SD": "LAC", "OAK": "LV", "JAC": "JAX", "WSH": "WAS"}.get(t, t)


def _norm_name(s) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    t = str(s).strip()
    t = t.split(",")[0].strip()  # co-OC: keep first listed (season starter)
    t = re.sub(r"\s+", " ", t)
    return t


def data_audit_rows() -> list[dict[str, str]]:
    return [
        {
            "data_need": "coordinator_identity_team_season_with_midseason_changes",
            "currently_cached": "partial",
            "cache_location_if_yes": "data/cache/coordinators.parquet (Wikipedia infobox, 2021–2026, ~55% OC null); data/cache/oc_history_jchernak.parquet (PFR-derived community table, 2006–2021, offense fill 100%)",
            "external_source_if_no": "jchernak96/NFL_Coordinator_Data (PFR scrape, last push 2021); Wikipedia team-season infoboxes; nflverse schedules home_coach/away_coach (HC only)",
            "acquisition_method": "merged jchernak 2006–2021 + wiki OC when present 2022–2026 + HC as labeled playcaller_proxy when OC missing. PFR live scrape returns HTTP 403. Mid-season OC changes are season-modal (one OC per team-season) — week-level play-caller is unavailable.",
            "access_restriction": "none (community/wiki); PFR blocks automated live fetch",
            "proxy_required": "yes",
            "proxy_method_if_yes": "HC identity when titled OC is missing, labeled playcaller_proxy_hc; first-listed name when co-OCs; no silent interpolation of missing years",
        },
        {
            "data_need": "neutral_script_play_filter",
            "currently_cached": "no",
            "cache_location_if_yes": "",
            "external_source_if_no": "derivable from pbp_slim (score_differential, down, half_seconds_remaining)",
            "acquisition_method": "scheme_era.py has league two-high/single-high calendar priors only — not this filter. Built here: |score|≤8, down in {1,2}, half_seconds_remaining>120",
            "access_restriction": "none",
            "proxy_required": "no",
            "proxy_method_if_yes": "",
        },
        {
            "data_need": "personnel_grouping_11_vs_12_13",
            "currently_cached": "no",
            "cache_location_if_yes": "",
            "external_source_if_no": "nflverse load_participation offense_personnel",
            "acquisition_method": "new slim cache participation_personnel (play-level, no explode). Coverage 2016+; 2011–2015 is a real gap and is not interpolated. FTN n_offense_backfield is not 11-personnel.",
            "access_restriction": "none",
            "proxy_required": "yes",
            "proxy_method_if_yes": "pre-2016 personnel rates left NA; shrink fills toward league prior for those years",
        },
        {
            "data_need": "red_zone_goal_line_coordinator_tendency",
            "currently_cached": "no",
            "cache_location_if_yes": "",
            "external_source_if_no": "pbp_slim.yardline_100 (inside-20 / inside-5) on neutral-script plays",
            "acquisition_method": "candidate dimension from player-explainability role_rz_gap (32.6% of workhorse RBs) — profile only, not adopted as a player feature",
            "access_restriction": "none",
            "proxy_required": "no",
            "proxy_method_if_yes": "",
        },
    ]


def parse_personnel(label) -> str | None:
    if label is None or (isinstance(label, float) and np.isnan(label)):
        return None
    s = str(label)
    def n(pos: str) -> int:
        m = re.search(rf"(\d+)\s*{pos}", s, flags=re.I)
        return int(m.group(1)) if m else 0

    rb, te, wr = n("RB"), n("TE"), n("WR")
    if rb == 1 and te == 1 and wr >= 3:
        return "11"
    if rb == 1 and te == 2:
        return "12"
    if rb == 1 and te == 3:
        return "13"
    return None


def ingest_participation_personnel(refresh: bool = False) -> pd.DataFrame:
    def _fn():
        nfl = _load_nfl()
        frames = []
        for season in [y for y in SEASONS if y >= PERSONNEL_START]:
            print(f"    participation personnel {season}", flush=True)
            raw = _to_pandas(nfl.load_participation(int(season)))
            if raw is None or raw.empty:
                continue
            gid = "nflverse_game_id" if "nflverse_game_id" in raw.columns else "game_id"
            keep = [c for c in (gid, "play_id", "offense_personnel") if c in raw.columns]
            part = raw[keep].copy()
            part = part.rename(columns={gid: "game_id"})
            part["season"] = int(season)
            part["play_id"] = pd.to_numeric(part["play_id"], errors="coerce")
            frames.append(part)
            del raw
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    return cached_or_fetch("participation_personnel", _fn, refresh, required_seasons=[y for y in SEASONS if y >= PERSONNEL_START])


def load_jchernak() -> pd.DataFrame:
    path = CACHE_DIR / "oc_history_jchernak.parquet"
    if path.exists():
        df = pd.read_parquet(path)
    else:
        return pd.DataFrame()
    off = df[df["Side_of_Ball"].astype(str).str.strip().eq("Offense")].copy()
    off["nick"] = off["Team"].astype(str).str.strip()
    off["team"] = off["nick"].map(NICK_TO_ABBR).map(_canon_team)
    off["season"] = pd.to_numeric(off["Season"], errors="coerce")
    off["oc"] = off["Coordinator"].map(_norm_name)
    off["source"] = "jchernak_pfr_community"
    return off[["season", "team", "oc", "source"]].dropna(subset=["season", "team", "oc"])


def playcaller_table() -> pd.DataFrame:
    """One play-caller identity per team-season, with source flags."""
    jc = load_jchernak()
    try:
        wiki = load_table("coordinators")
        wiki = wiki.copy()
        wiki["season"] = pd.to_numeric(wiki["season"], errors="coerce")
        wiki["team"] = wiki["team"].map(_canon_team)
        wiki["oc"] = wiki["oc"].map(_norm_name)
        wiki = wiki[wiki["oc"].ne("")]
        wiki["source"] = "wikipedia_infobox"
        wiki = wiki[["season", "team", "oc", "source"]]
    except FileNotFoundError:
        wiki = pd.DataFrame(columns=["season", "team", "oc", "source"])
    hc = load_table("coaches").copy()
    hc["season"] = pd.to_numeric(hc["season"], errors="coerce")
    hc["team"] = hc["team"].map(_canon_team)
    hc["oc"] = hc["coach"].map(_norm_name)
    hc["source"] = "playcaller_proxy_hc"
    hc = hc[["season", "team", "oc", "source"]]
    oc = pd.concat([jc, wiki], ignore_index=True)
    oc = oc[oc["oc"].astype(str).str.len().gt(0)]
    oc = oc.drop_duplicates(["season", "team"], keep="last")
    merged = hc.merge(oc, on=["season", "team"], how="left", suffixes=("_hc", "_oc"))
    titled = merged["oc_oc"].notna() & merged["oc_oc"].astype(str).ne("")
    merged["playcaller"] = np.where(titled, merged["oc_oc"], merged["oc_hc"])
    merged["playcaller_source"] = np.where(titled, merged["source_oc"], "playcaller_proxy_hc")
    out = merged.rename(columns={"oc_oc": "oc_titled"})[
        ["season", "team", "playcaller", "playcaller_source", "oc_titled"]
    ]
    out["playcaller_key"] = out["playcaller"].str.lower()
    return out


def traveling_prior(
    history: pd.DataFrame,
    coordinator_key: str,
    year: int,
    col: str,
    *,
    decay: float = RECENCY_DECAY,
    k: float = SHRINK_K,
    league_mu: float = np.nan,
    n_col: str = "n_plays",
) -> float:
    """Recency-weighted, EB-shrunk prior from this coordinator's earlier seasons (any team)."""
    key = str(coordinator_key).lower()
    hist = history[
        (history["playcaller_key"].astype(str).str.lower() == key)
        & (pd.to_numeric(history["season"], errors="coerce") < year)
        & history[col].notna()
    ].copy()
    mu = float(league_mu) if pd.notna(league_mu) else float(history[col].median()) if history[col].notna().any() else np.nan
    if hist.empty or pd.isna(mu):
        return mu
    age = year - pd.to_numeric(hist["season"], errors="coerce")
    w = (decay ** age).astype(float)
    n = pd.to_numeric(hist.get(n_col), errors="coerce").fillna(1.0) * w
    rate = pd.to_numeric(hist[col], errors="coerce")
    raw = float((n * rate).sum() / n.sum()) if float(n.sum()) > 0 else mu
    n_eff = float(n.sum())
    return float(shrink_series(pd.Series([raw]), pd.Series([n_eff]), pd.Series([mu]), k).iloc[0])


def neutral_script_mask(pbp: pd.DataFrame) -> pd.Series:
    sd = pd.to_numeric(pbp.get("score_differential"), errors="coerce").abs()
    down = pd.to_numeric(pbp.get("down"), errors="coerce")
    half = pd.to_numeric(pbp.get("half_seconds_remaining"), errors="coerce")
    is_pass = pd.to_numeric(pbp.get("pass"), errors="coerce").fillna(0).eq(1)
    is_rush = pd.to_numeric(pbp.get("rush"), errors="coerce").fillna(0).eq(1)
    return sd.le(NEUTRAL_SCORE_ABS) & down.isin(NEUTRAL_DOWNS) & half.gt(NEUTRAL_HALF_SECONDS) & (is_pass | is_rush)


def team_season_tendencies(pbp: pd.DataFrame, personnel: pd.DataFrame | None) -> pd.DataFrame:
    p = pbp.copy()
    p = p[p.get("season_type", "REG").astype(str).str.upper().isin(["REG", "REGULAR"])] if "season_type" in p.columns else p
    p["season"] = pd.to_numeric(p["season"], errors="coerce")
    p = p[neutral_script_mask(p)].copy()
    is_pass = pd.to_numeric(p["pass"], errors="coerce").fillna(0).eq(1)
    p["is_pass"] = is_pass.astype(float)
    p = p.sort_values(["game_id", "play_id"])
    dt = p.groupby("game_id")["game_seconds_remaining"].diff().mul(-1)
    p["seconds"] = dt.where(dt.between(2, 45))
    p["rz"] = pd.to_numeric(p.get("yardline_100"), errors="coerce").le(20)
    p["gl"] = pd.to_numeric(p.get("yardline_100"), errors="coerce").le(5)
    if personnel is not None and not personnel.empty:
        per = personnel.copy()
        per["play_id"] = pd.to_numeric(per["play_id"], errors="coerce")
        p = p.merge(per[["game_id", "play_id", "offense_personnel"]], on=["game_id", "play_id"], how="left")
        p["pers"] = p["offense_personnel"].map(parse_personnel)
        p["is_11"] = p["pers"].eq("11").astype(float)
        p["is_12_13"] = p["pers"].isin(["12", "13"]).astype(float)
        labeled = p["pers"].isin(["11", "12", "13"])
        p.loc[~labeled, ["is_11", "is_12_13"]] = np.nan
    else:
        p["is_11"] = np.nan
        p["is_12_13"] = np.nan
    g = p.groupby(["season", "posteam"], dropna=False)
    out = g.agg(
        n_plays=("is_pass", "size"),
        nspr=("is_pass", "mean"),
        seconds_per_play=("seconds", "mean"),
        n_rz=("rz", "sum"),
        n_gl=("gl", "sum"),
        rate_11=("is_11", "mean"),
        rate_12_13=("is_12_13", "mean"),
    ).reset_index()
    rz = p[p["rz"]].groupby(["season", "posteam"])["is_pass"].mean().rename("rz_pass_rate")
    gl = (
        p[p["gl"]]
        .groupby(["season", "posteam"])["is_pass"]
        .mean()
        .rsub(1.0)
        .rename("gl_run_rate")
    )
    out = out.merge(rz.reset_index(), on=["season", "posteam"], how="left")
    out = out.merge(gl.reset_index(), on=["season", "posteam"], how="left")
    return out.rename(columns={"posteam": "team"})


def attach_traveling_profiles(tend: pd.DataFrame, callers: pd.DataFrame) -> pd.DataFrame:
    hist = tend.merge(callers, on=["season", "team"], how="left")
    hist["playcaller_key"] = hist["playcaller"].map(lambda x: _norm_name(x).lower())
    cols = ["nspr", "seconds_per_play", "rate_11", "rz_pass_rate", "gl_run_rate"]
    rows = []
    for year in sorted(pd.to_numeric(hist["season"], errors="coerce").dropna().unique()):
        year = int(year)
        hold = hist[pd.to_numeric(hist["season"], errors="coerce") == year].copy()
        prior = hist[pd.to_numeric(hist["season"], errors="coerce") < year]
        defaults = {
            "nspr": 0.55,
            "seconds_per_play": 26.0,
            "rate_11": 0.60,
            "rz_pass_rate": 0.55,
            "gl_run_rate": 0.60,
        }
        league = {
            c: float(prior[c].median()) if (not prior.empty and prior[c].notna().any()) else defaults[c]
            for c in cols
        }
        for c in cols:
            vals = []
            for _, r in hold.iterrows():
                key = r.get("playcaller_key") or ""
                if not key:
                    vals.append(league[c])
                else:
                    vals.append(
                        traveling_prior(
                            prior,
                            key,
                            year,
                            c,
                            league_mu=league[c],
                            n_col="n_plays",
                        )
                    )
            hold[f"prior_{c}"] = vals
            hold[f"{c}_vs_league"] = hold[f"prior_{c}"] - league[c]
        rows.append(hold)
    return pd.concat(rows, ignore_index=True) if rows else hist


def walkforward_oc_residual(matrix: pd.DataFrame, profiles: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    hist = matrix[matrix["pos"].isin(SKILL_POSITIONS)].copy()
    hist["team"] = hist["team"].map(_canon_team)
    hist["season"] = pd.to_numeric(hist["season"], errors="coerce")
    hist["ppg"] = pd.to_numeric(hist["ppg"], errors="coerce")
    hist["cohort"] = assign_cohort(hist)
    prof = profiles.rename(
        columns={
            "nspr_vs_league": "oc_nspr_vs_league",
            "seconds_per_play_vs_league": "oc_pace_vs_league",
            "rate_11_vs_league": "oc_11_rate_vs_league",
            "rz_pass_rate_vs_league": "oc_rz_pass_vs_league",
            "gl_run_rate_vs_league": "oc_gl_run_vs_league",
        }
    )
    feat_cols = [c for c in OC_FEATURES if c in prof.columns]
    hist = hist.merge(prof[["season", "team", *feat_cols]], on=["season", "team"], how="left")
    parts = []
    years = [y for y in BACKTEST_SEASONS if y in set(hist["season"].dropna().astype(int))]
    for year in years:
        hold = hist[hist["season"] == year].copy()
        train = hist[hist["season"] < year]
        if hold.empty or train.empty:
            continue
        pos_mean = {
            pos: float(prior_ppg_col(train)[train["pos"].eq(pos)].median())
            for pos in SKILL_POSITIONS
            if train["pos"].eq(pos).any()
        }
        hold["shrunk_prior_ppg"] = shrink_prior_ppg(hold, pos_mean)
        hold["delta_actual"] = hold["ppg"] - prior_ppg_col(hold)
        hold["delta_hat"] = 0.0
        train = train.copy()
        train["delta_actual"] = train["ppg"] - prior_ppg_col(train)
        for cohort in COHORTS:
            tr = train[(train["cohort"] == cohort) & train["delta_actual"].notna()]
            ho = hold[hold["cohort"] == cohort]
            if ho.empty or len(tr) < 80:
                continue
            model = _fit_ridge(tr, feat_cols, ycol="delta_actual")
            hold.loc[ho.index, "delta_hat"] = _predict_ridge(ho, model)
        hold["baseline_ppg"] = hold["shrunk_prior_ppg"]
        hold["with_oc_ppg"] = hold["shrunk_prior_ppg"] + hold["delta_hat"]
        parts.append(hold)
    oos = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    rows = []
    if oos.empty:
        return oos, pd.DataFrame()
    for name, sub in [("ALL", oos)] + [(c, oos[oos["cohort"] == c]) for c in COHORTS]:
        sub = sub[sub["ppg"].notna() & sub["baseline_ppg"].notna() & sub["with_oc_ppg"].notna()]
        if len(sub) < 30:
            continue
        mae_b = float((sub["baseline_ppg"] - sub["ppg"]).abs().mean())
        mae_o = float((sub["with_oc_ppg"] - sub["ppg"]).abs().mean())
        dmean, dlo, dhi = year_block_delta_ci(
            sub, "baseline_ppg", "with_oc_ppg", ycol="ppg", n_boot=N_BOOT, seed=BOOT_SEED
        )
        excl = bool(pd.notna(dlo) and pd.notna(dhi) and ((dhi < 0) or (dlo > 0)))
        rows.append(
            {
                "cohort": name,
                "n": int(len(sub)),
                "baseline_mae": mae_b,
                "with_oc_profile_mae": mae_o,
                "delta": dmean,
                "delta_ci_lower": dlo,
                "delta_ci_upper": dhi,
                "ci_excludes_zero": "yes" if excl else "no",
            }
        )
    return oos, pd.DataFrame(rows)


def run_oc_profiles(n_teams: int = 8) -> pd.DataFrame:
    del n_teams
    assert_locked_scoring(where="oc_profiles")
    ensure_dirs()
    pd.DataFrame(data_audit_rows()).to_csv(OUTPUT_DIR / "oc_profile_data_audit.csv", index=False)
    print("  wrote output/oc_profile_data_audit.csv", flush=True)
    callers = playcaller_table()
    titled = callers["playcaller_source"].ne("playcaller_proxy_hc").mean()
    print(f"  play-callers {len(callers)} team-seasons; titled-OC share {titled:.3f}", flush=True)
    print("  loading pbp + personnel …", flush=True)
    pbp = load_table("pbp_slim")
    try:
        personnel = ingest_participation_personnel(refresh=False)
        pers_seasons = sorted(pd.to_numeric(personnel.get("season"), errors="coerce").dropna().unique()) if not personnel.empty else []
        print(f"  personnel seasons {pers_seasons[:1]}–{pers_seasons[-1:]}; n={len(personnel)}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"  personnel ingest failed ({exc}); 11-rate will be NA", flush=True)
        personnel = pd.DataFrame()
    tend = team_season_tendencies(pbp, personnel if not personnel.empty else None)
    print("  traveling priors …", flush=True)
    profiles = attach_traveling_profiles(tend, callers)
    profiles.to_csv(OUTPUT_DIR / "oc_profiles_team_seasons.csv", index=False)
    callers.to_csv(OUTPUT_DIR / "oc_playcallers.csv", index=False)
    matrix = load_table("feature_matrix")
    print("  residual walk-forward by cohort …", flush=True)
    oos, ev = walkforward_oc_residual(matrix, profiles)
    ev.to_csv(OUTPUT_DIR / "oc_profile_residual_evaluation.csv", index=False)
    if not oos.empty:
        oos[["player_id", "season", "pos", "cohort", "ppg", "baseline_ppg", "with_oc_ppg"]].to_csv(
            OUTPUT_DIR / "oc_profile_residual_oos.csv", index=False
        )
    wins = ev[ev["ci_excludes_zero"].eq("yes") & ev["delta"].lt(0)] if not ev.empty else ev
    lines = [
        "# Traveling OC profiles",
        "",
        f"Generated {datetime.now(timezone.utc).isoformat()} · scoring `{scoring_hash()}` · {MODEL_VERSION}.",
        "",
        f"Play-caller table: {len(callers)} team-seasons. Titled OC (not HC proxy): {titled:.1%}.",
        "Neutral script: |score differential| ≤ 8, 1st/2nd down, >120 seconds left in the half.",
        "Personnel 11 vs 12/13: nflverse participation 2016+; earlier years NA (not interpolated).",
        "RZ/GL dimensions are candidates linked to the explainability `role_rz_gap` finding — not adopted as player features.",
        "Shrinkage: `ppg_v4.shrink_series` pattern (n-weighted toward league μ, k=8) with recency decay 0.70^age.",
        "",
        "This does not change `org_features.py` production usage. Spec A does not consume those binary flags.",
        "",
        ev.to_string(index=False) if not ev.empty else "(no evaluation rows)",
        "",
        "Cohort-specific CI-excluding-zero wins: " + (", ".join(wins["cohort"].astype(str)) if not wins.empty else "none") + ".",
        "Do not generalize a single-cohort win. Promotion still needs full-model year-block CI, championship simulation, disruption, and promotion.evaluate().",
        "",
    ]
    (REPORTS_DIR / "oc_profiles.md").write_text("\n".join(lines))
    print(f"  wrote output/oc_profile_residual_evaluation.csv ({len(ev)} rows)", flush=True)
    return ev
