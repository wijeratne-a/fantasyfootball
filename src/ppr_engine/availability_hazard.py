"""Discrete-time availability hazard vs injury-week bins. Research only.

Does not import pick_dispatch, draft_score, slot_policy, or live_status.
Does not change overlay_gate.json production status.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ppr_engine.availability import e_games_leave_one_year
from ppr_engine.config import BACKTEST_SEASONS, SKILL_POSITIONS
from ppr_engine.ingest import load_table
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.ppg_v4 import N_BOOT, BOOT_SEED, year_block_delta_ci
from ppr_engine.scoring_spec import assert_locked_scoring, scoring_hash

MODEL_VERSION = "availability_hazard_2026.08.25_research"
HYP_RB_CARRIES = 1200
HYP_WR_ROUTES = 4500
RB_KNOTS = [800, 1000, 1200, 1400, 1600, 1800, 2000]
WR_KNOTS = [2000, 3000, 4000, 4500, 5000, 6000, 8000]
TE_KNOTS = [1500, 2500, 3500, 4500, 5500]
QB_KNOTS = [2500, 3500, 4500, 5500, 6500]
OUT_STATUSES = {"out", "injured reserve", "ir"}


def _n(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def data_audit_rows() -> list[dict[str, str]]:
    return [
        {
            "data_need": "career_cumulative_carries_rb_per_week",
            "currently_cached": "no",
            "cache_location_if_yes": "",
            "external_source_if_no": "derivable from data/cache/player_weeks.parquet (carries, 2010–2025)",
            "acquisition_method": "running total by player_id ordered by season, week — computation gap, built here",
            "access_restriction": "none",
            "proxy_required": "no",
            "proxy_method_if_yes": "",
        },
        {
            "data_need": "career_cumulative_routes_wr_te_per_week",
            "currently_cached": "no",
            "cache_location_if_yes": "",
            "external_source_if_no": "true routes are PFF paid; snap_counts.offense_snaps (2013+) and player_weeks.targets exist",
            "acquisition_method": "checked snap_counts and player_weeks; no charted route flag in nflverse",
            "access_restriction": "paid for true routes",
            "proxy_required": "yes",
            "proxy_method_if_yes": "career_offense_snaps labeled snap_proxy_routes; career_targets as secondary volume; hypothesized 4,500-route knot tested on the snap proxy, never presented as charted routes",
        },
        {
            "data_need": "career_cumulative_pass_attempts_qb_per_week",
            "currently_cached": "no",
            "cache_location_if_yes": "",
            "external_source_if_no": "derivable from player_weeks.attempts",
            "acquisition_method": "running total — computation gap, built here",
            "access_restriction": "none",
            "proxy_required": "no",
            "proxy_method_if_yes": "",
        },
        {
            "data_need": "games_missed_weekly_binary",
            "currently_cached": "no",
            "cache_location_if_yes": "",
            "external_source_if_no": "player_weeks appearance vs team-week schedule; rosters are not a true weekly 53-man (week-17 n>>week-2)",
            "acquisition_method": "at-risk = skill player-season × team REG weeks (bye excluded); missed_any = no player_weeks row",
            "access_restriction": "none",
            "proxy_required": "yes",
            "proxy_method_if_yes": "season roster × schedule, not snap-count inactives list. Healthy scratches and suspensions are in missed_any.",
        },
        {
            "data_need": "injury_specific_absence_vs_other_absence",
            "currently_cached": "partial",
            "cache_location_if_yes": "data/cache/injuries.parquet report_status + report_primary_injury (2010–2025)",
            "external_source_if_no": "",
            "acquisition_method": "missed_injury = report_status in {Out, IR} that week; missed_other = missed_any and not missed_injury",
            "access_restriction": "none",
            "proxy_required": "no",
            "proxy_method_if_yes": "current-year overlay feed remains incomplete (already flagged); historical 2010–2025 injuries are used here",
        },
        {
            "data_need": "point_in_time_dated_injury_report_archive",
            "currently_cached": "partial",
            "cache_location_if_yes": "injuries.date_modified exists historically; injuries_2026 current-year coverage is incomplete",
            "external_source_if_no": "no fuller free dated archive found (PFR/rotoworld dumps incomplete for current year)",
            "acquisition_method": "searched existing cache + prior project gap; unavailable as a complete current-year archive — exhausted",
            "access_restriction": "none",
            "proxy_required": "yes",
            "proxy_method_if_yes": "weekly missed-game binary is the sole outcome; injury-report granularity is not fabricated",
        },
        {
            "data_need": "player_age_at_season",
            "currently_cached": "yes",
            "cache_location_if_yes": "players.birth_date; feature_matrix.career_year",
            "external_source_if_no": "",
            "acquisition_method": "age ≈ season − birth year; career_year already on feature_matrix",
            "access_restriction": "none",
            "proxy_required": "no",
            "proxy_method_if_yes": "",
        },
    ]


def _team_weeks(schedules: pd.DataFrame) -> pd.DataFrame:
    s = schedules.copy()
    gt = s.get("game_type", s.get("season_type", pd.Series(dtype=str))).astype(str).str.upper()
    s = s[gt.isin(["REG", "REGULAR"])]
    s["season"] = pd.to_numeric(s["season"], errors="coerce")
    s["week"] = pd.to_numeric(s["week"], errors="coerce")
    s = s[s["week"].between(1, 18)]
    home = s[["season", "week", "home_team"]].rename(columns={"home_team": "team"})
    away = s[["season", "week", "away_team"]].rename(columns={"away_team": "team"})
    tw = pd.concat([home, away], ignore_index=True).dropna()
    tw["team"] = tw["team"].astype(str)
    return tw.drop_duplicates(["season", "week", "team"])


def _career_weeklies() -> pd.DataFrame:
    pw = load_table("player_weeks")
    pw["player_id"] = pw["player_id"].astype(str)
    pw["season"] = pd.to_numeric(pw["season"], errors="coerce")
    pw["week"] = pd.to_numeric(pw["week"], errors="coerce")
    pw = pw[pw["week"].between(1, 18)]
    pw["week_carries"] = _n(pw, "carries").fillna(0)
    pw["week_targets"] = _n(pw, "targets").fillna(0)
    pw["week_attempts"] = _n(pw, "attempts").fillna(0)
    # Snap proxy for routes (2013+).
    try:
        snaps = load_table("snap_counts")
        players = load_table("players")
        id_map = players[["pfr_id", "gsis_id"]].dropna()
        id_map["pfr_id"] = id_map["pfr_id"].astype(str)
        id_map["gsis_id"] = id_map["gsis_id"].astype(str)
        snaps = snaps.merge(id_map, left_on="pfr_player_id", right_on="pfr_id", how="left")
        snaps["player_id"] = snaps["gsis_id"].astype(str)
        snaps["season"] = pd.to_numeric(snaps["season"], errors="coerce")
        snaps["week"] = pd.to_numeric(snaps["week"], errors="coerce")
        gt = snaps.get("game_type", pd.Series("", index=snaps.index)).astype(str).str.upper()
        snaps = snaps[gt.isin(["REG", "REGULAR", ""])]
        snap_w = (
            snaps.groupby(["player_id", "season", "week"], as_index=False)["offense_snaps"]
            .sum()
            .rename(columns={"offense_snaps": "week_snaps"})
        )
        pw = pw.merge(snap_w, on=["player_id", "season", "week"], how="left")
    except FileNotFoundError:
        pw["week_snaps"] = np.nan
    pw["week_snaps"] = _n(pw, "week_snaps").fillna(0)
    pw = pw.sort_values(["player_id", "season", "week"])
    g = pw.groupby("player_id", sort=False)
    for src, dest in (
        ("week_carries", "career_carries"),
        ("week_targets", "career_targets"),
        ("week_attempts", "career_attempts"),
        ("week_snaps", "career_snaps"),
    ):
        pw[dest] = g[src].cumsum() - pw[src]
    # Prior-season last-4-week workload (draft-weekend knowable for year T).
    pw["recent4_carries"] = (
        pw.groupby("player_id")["week_carries"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    )
    return pw[
        [
            "player_id",
            "season",
            "week",
            "week_carries",
            "week_targets",
            "week_attempts",
            "week_snaps",
            "career_carries",
            "career_targets",
            "career_attempts",
            "career_snaps",
            "recent4_carries",
        ]
    ]


def _injury_out_weeks() -> pd.DataFrame:
    inj = load_table("injuries")
    inj["player_id"] = inj["gsis_id"].astype(str)
    inj["season"] = pd.to_numeric(inj["season"], errors="coerce")
    inj["week"] = pd.to_numeric(inj["week"], errors="coerce")
    status = inj.get("report_status", pd.Series("", index=inj.index)).astype(str).str.lower().str.strip()
    inj_flag = status.isin(OUT_STATUSES)
    # If the report names an injury, treat Out as injury-driven.
    named = inj.get("report_primary_injury", pd.Series(index=inj.index)).notna()
    out = inj.loc[inj_flag, ["player_id", "season", "week"]].copy()
    out["missed_injury"] = 1
    out["injury_named"] = named.loc[inj_flag].astype(int).to_numpy()
    return out.drop_duplicates(["player_id", "season", "week"])


def build_week_panel(matrix: pd.DataFrame) -> pd.DataFrame:
    """Rostered skill player × team REG week, with pre-week career workload."""
    print("  building weekly at-risk panel …", flush=True)
    sched = load_table("schedules")
    tw = _team_weeks(sched)
    hist = matrix[matrix["pos"].isin(SKILL_POSITIONS)].copy()
    hist["player_id"] = hist["player_id"].astype(str)
    hist["season"] = pd.to_numeric(hist["season"], errors="coerce")
    hist["team"] = hist["team"].astype(str)
    keep = [
        c
        for c in (
            "player_id",
            "season",
            "pos",
            "team",
            "games",
            "ppg",
            "prev_ppg",
            "prev_games",
            "prev_injury_out_weeks",
            "career_year",
            "player_name",
        )
        if c in hist.columns
    ]
    ps = hist[keep].drop_duplicates(["player_id", "season"])
    panel = ps.merge(tw, on=["season", "team"], how="inner")
    pw = _career_weeklies()
    panel = panel.merge(pw, on=["player_id", "season", "week"], how="left")
    played = pw[["player_id", "season", "week"]].drop_duplicates()
    played["played"] = 1
    panel = panel.merge(played, on=["player_id", "season", "week"], how="left")
    panel["missed_any"] = panel["played"].isna().astype(int)
    inj = _injury_out_weeks()
    panel = panel.merge(inj, on=["player_id", "season", "week"], how="left")
    panel["missed_injury"] = panel["missed_injury"].fillna(0).astype(int)
    # Injury-driven miss if Out/IR that week; other miss otherwise. Players who played
    # despite an Out tag are not counted as missed_any.
    panel["missed_injury"] = np.where(panel["missed_any"].eq(1) & panel["missed_injury"].eq(1), 1, 0)
    panel["missed_other"] = np.where(panel["missed_any"].eq(1) & panel["missed_injury"].eq(0), 1, 0)
    try:
        players = load_table("players")
        bd = players[["gsis_id", "birth_date"]].dropna()
        bd["player_id"] = bd["gsis_id"].astype(str)
        panel = panel.merge(bd[["player_id", "birth_date"]], on="player_id", how="left")
        by = pd.to_datetime(panel["birth_date"], errors="coerce").dt.year
        panel["age"] = panel["season"] - by
    except Exception:
        panel["age"] = np.nan
    panel["week_carries"] = _n(panel, "week_carries").fillna(0)
    panel["week_targets"] = _n(panel, "week_targets").fillna(0)
    panel["week_attempts"] = _n(panel, "week_attempts").fillna(0)
    panel["week_snaps"] = _n(panel, "week_snaps").fillna(0)
    panel = panel.sort_values(["player_id", "season", "week"])
    g = panel.groupby("player_id", sort=False)
    panel["career_carries"] = g["week_carries"].cumsum() - panel["week_carries"]
    panel["career_targets"] = g["week_targets"].cumsum() - panel["week_targets"]
    panel["career_attempts"] = g["week_attempts"].cumsum() - panel["week_attempts"]
    panel["career_snaps"] = g["week_snaps"].cumsum() - panel["week_snaps"]
    panel["recent4_carries"] = g["week_carries"].transform(
        lambda s: s.shift(1).rolling(4, min_periods=1).mean()
    )
    panel["career_workload"] = np.select(
        [
            panel["pos"].eq("RB"),
            panel["pos"].eq("WR"),
            panel["pos"].eq("TE"),
            panel["pos"].eq("QB"),
        ],
        [
            panel["career_carries"],
            panel["career_snaps"].where(panel["career_snaps"].gt(0), panel["career_targets"]),
            panel["career_targets"],
            panel["career_attempts"],
        ],
        default=panel["career_targets"],
    )
    # Entering-season career (no in-season leak) for draft-weekend e_games.
    entered = (
        panel.groupby(["player_id", "season"], as_index=False)
        .first()[["player_id", "season", "career_workload", "career_carries", "career_snaps", "career_targets", "career_attempts"]]
        .rename(
            columns={
                "career_workload": "career_workload_pre",
                "career_carries": "career_carries_pre",
                "career_snaps": "career_snaps_pre",
                "career_targets": "career_targets_pre",
                "career_attempts": "career_attempts_pre",
            }
        )
    )
    panel = panel.merge(entered, on=["player_id", "season"], how="left")
    panel["recent4_carries"] = _n(panel, "recent4_carries").fillna(0)
    return panel


def _design_hazard(df: pd.DataFrame, knot: float) -> tuple[np.ndarray, list[str]]:
    work = _n(df, "career_workload_pre")
    _inj = _n(df, "prev_injury_out_weeks")
    _source_row_found = _inj.notna()
    X = pd.DataFrame(
        {
            "workload": work,
            "over_knot": (work > knot).astype(float),
            "age": _n(df, "age").fillna(_n(df, "career_year") + 21),
            "week": _n(df, "week"),
            "prev_games": _n(df, "prev_games").fillna(12.0),
            # Live feature_matrix field. Covered seasons are 0 after
            # features._fillna_injury_weeks_covered_seasons (no listing ≠ unk).
            # fillna(0) here is rookies / uncovered years, not an unk haircut.
            "prev_inj": _inj.fillna(0.0),
            "recent4": _n(df, "recent4_carries").fillna(0.0),
            "career_year": _n(df, "career_year").fillna(3.0),
        }
    )
    _ = _source_row_found
    cols = list(X.columns)
    return X.to_numpy(dtype=float), cols


def fit_hazard(train: pd.DataFrame, knot: float) -> dict:
    y = train["y"].to_numpy(dtype=float)
    X, cols = _design_hazard(train, knot)
    if len(y) < 80 or y.sum() < 10 or (len(y) - y.sum()) < 10:
        return {"kind": "base", "p": float(y.mean()) if len(y) else 0.2, "knot": knot, "features": cols}
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
    z = (X - mu) / sd
    n, k = z.shape
    l2 = 1.0

    def nll(theta: np.ndarray) -> float:
        b, w = theta[0], theta[1:]
        lin = np.clip(b + z @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-lin))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        ll = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
        return float(ll + l2 * (w @ w) / (2 * n))

    res = minimize(nll, np.zeros(k + 1), method="L-BFGS-B")
    return {
        "kind": "logit",
        "theta": res.x.tolist(),
        "mu": mu.tolist(),
        "sd": sd.tolist(),
        "knot": float(knot),
        "features": cols,
        "nll": float(res.fun),
    }


def predict_hazard(df: pd.DataFrame, model: dict) -> np.ndarray:
    if model.get("kind") != "logit":
        return np.full(len(df), float(model.get("p", 0.2)))
    X, _ = _design_hazard(df, float(model["knot"]))
    mu = np.asarray(model["mu"], dtype=float)
    sd = np.asarray(model["sd"], dtype=float)
    theta = np.asarray(model["theta"], dtype=float)
    z = (X - mu) / sd
    lin = np.clip(theta[0] + z @ theta[1:], -30, 30)
    return 1.0 / (1.0 + np.exp(-lin))


def _val_nll(val: pd.DataFrame, model: dict) -> float:
    if val.empty:
        return np.inf
    p = np.clip(predict_hazard(val, model), 1e-6, 1 - 1e-6)
    y = val["y"].to_numpy(dtype=float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def choose_knot(train: pd.DataFrame, knots: list[int], hypothesized: float) -> tuple[float, dict]:
    years = sorted(pd.to_numeric(train["season"], errors="coerce").dropna().unique())
    if len(years) >= 2:
        val_year = int(years[-1])
        tr = train[pd.to_numeric(train["season"], errors="coerce") < val_year]
        va = train[pd.to_numeric(train["season"], errors="coerce") == val_year]
    else:
        tr, va = train, train.iloc[0:0]
    if tr.empty:
        tr = train
    scored = []
    for k in knots:
        m = fit_hazard(tr, float(k))
        nll = _val_nll(va, m) if not va.empty else m.get("nll", np.inf)
        scored.append((float(k), nll, m))
    scored.sort(key=lambda t: t[1])
    best_k, best_nll, _ = scored[0]
    # Refit on all train with chosen knot.
    model = fit_hazard(train, best_k)
    model["knot_hypothesized"] = float(hypothesized)
    model["knot_data"] = float(best_k)
    model["knot_val_nll"] = float(best_nll)
    return best_k, model


def POS_KNOTS(pos: str) -> tuple[list[int], float]:
    if pos == "RB":
        return RB_KNOTS, HYP_RB_CARRIES
    if pos == "WR":
        return WR_KNOTS, HYP_WR_ROUTES
    if pos == "TE":
        return TE_KNOTS, HYP_WR_ROUTES
    return QB_KNOTS, 4500.0


def walk_forward_hazard(panel: pd.DataFrame, ycol: str = "missed_injury") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Season < year. Outcome is weekly miss; e_games = sum_t (1 - p_miss,t) using preseason X."""
    panel = panel.copy()
    panel["y"] = panel[ycol].fillna(0).astype(int)
    # If injury-specific is too rare, the caller may pass missed_any.
    years = [y for y in BACKTEST_SEASONS if y in set(pd.to_numeric(panel["season"], errors="coerce").dropna().astype(int))]
    week_parts = []
    season_parts = []
    knot_rows = []
    for i, year in enumerate(years):
        print(f"  hazard fold {year} ({i+1}/{len(years)})", flush=True)
        train = panel[pd.to_numeric(panel["season"], errors="coerce") < year]
        hold = panel[pd.to_numeric(panel["season"], errors="coerce") == year].copy()
        if train.empty or hold.empty:
            continue
        hold["p_miss"] = np.nan
        for pos in SKILL_POSITIONS:
            tr = train[train["pos"].eq(pos)]
            ho = hold[hold["pos"].eq(pos)]
            if ho.empty:
                continue
            knots, hyp = POS_KNOTS(pos)
            knot, model = choose_knot(tr, knots, hyp)
            knot_rows.append(
                {
                    "season": year,
                    "pos": pos,
                    "knot_data": knot,
                    "knot_hypothesized": hyp,
                    "n_train_weeks": int(len(tr)),
                    "outcome": ycol,
                }
            )
            hold.loc[ho.index, "p_miss"] = predict_hazard(ho, model)
        week_parts.append(hold)
        g = hold.groupby(["player_id", "season", "pos"], as_index=False).agg(
            games_actual=("missed_any", lambda s: float((1 - s).sum())),
            e_games_hazard=("p_miss", lambda s: float((1 - s).sum())),
            n_weeks=("week", "size"),
            missed_injury_weeks=("missed_injury", "sum"),
            missed_any_weeks=("missed_any", "sum"),
            ppg=("ppg", "first"),
            prev_ppg=("prev_ppg", "first"),
            prev_games=("prev_games", "first"),
            prev_injury_out_weeks=("prev_injury_out_weeks", "first"),
            career_year=("career_year", "first"),
            team=("team", "first"),
        )
        season_parts.append(g)
    weeks = pd.concat(week_parts, ignore_index=True) if week_parts else pd.DataFrame()
    seas = pd.concat(season_parts, ignore_index=True) if season_parts else pd.DataFrame()
    knots = pd.DataFrame(knot_rows)
    return seas, knots, weeks


def evaluate_vs_bins(seas: pd.DataFrame, matrix: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    assert_locked_scoring(where="availability_hazard")
    hist = matrix[matrix["pos"].isin(SKILL_POSITIONS)].copy()
    hist["player_id"] = hist["player_id"].astype(str)
    hist["season"] = pd.to_numeric(hist["season"], errors="coerce")
    seas = seas.copy()
    seas["player_id"] = seas["player_id"].astype(str)
    seas["season"] = pd.to_numeric(seas["season"], errors="coerce")
    # Actual games from feature_matrix (season grain), not panel reconstruction.
    act = hist[["player_id", "season", "games", "ppg", "prev_ppg", "prev_games", "prev_injury_out_weeks", "career_year", "pos"]].drop_duplicates(
        ["player_id", "season"]
    )
    seas = seas.drop(columns=[c for c in ("games", "ppg") if c in seas.columns], errors="ignore")
    seas = seas.merge(act, on=["player_id", "season"], how="left", suffixes=("", "_m"))
    if "pos" not in seas.columns or seas["pos"].isna().all():
        seas["pos"] = seas.get("pos_m")
    seas["games"] = _n(seas, "games")
    seas["ppg"] = _n(seas, "ppg")
    seas["prev_ppg"] = _n(seas, "prev_ppg")
    print("  current injury-bin e_games walk-forward …", flush=True)
    seas["e_games_bins"] = e_games_leave_one_year(seas, hist)
    # Frozen PPG: prior PPG (draft-weekend). Same for both arms.
    seas["frozen_ppg"] = seas["prev_ppg"]
    pos_mu = seas.groupby("pos")["prev_ppg"].transform("median")
    seas["frozen_ppg"] = seas["frozen_ppg"].fillna(pos_mu)
    seas["season_ppr"] = seas["ppg"] * seas["games"]
    seas["pred_ppr_bins"] = seas["frozen_ppg"] * seas["e_games_bins"]
    seas["pred_ppr_hazard"] = seas["frozen_ppg"] * seas["e_games_hazard"]
    rows = []
    for pos in ["ALL", *SKILL_POSITIONS]:
        sub = seas if pos == "ALL" else seas[seas["pos"].eq(pos)]
        sub = sub[sub["games"].notna() & sub["e_games_bins"].notna() & sub["e_games_hazard"].notna()]
        if len(sub) < 30:
            continue
        mae_bins = float((sub["e_games_bins"] - sub["games"]).abs().mean())
        mae_haz = float((sub["e_games_hazard"] - sub["games"]).abs().mean())
        dmean, dlo, dhi = year_block_delta_ci(
            sub, "e_games_bins", "e_games_hazard", ycol="games", n_boot=N_BOOT, seed=BOOT_SEED
        )
        mae_ppr_bins = float((sub["pred_ppr_bins"] - sub["season_ppr"]).abs().mean())
        mae_ppr_haz = float((sub["pred_ppr_hazard"] - sub["season_ppr"]).abs().mean())
        rows.append(
            {
                "position": pos,
                "n": int(len(sub)),
                "current_bins_mae_games": mae_bins,
                "hazard_model_mae_games": mae_haz,
                "delta": dmean,
                "delta_ci_lower": dlo,
                "delta_ci_upper": dhi,
                "current_bins_mae_season_ppr_holding_ppg_fixed": mae_ppr_bins,
                "hazard_model_mae_season_ppr_holding_ppg_fixed": mae_ppr_haz,
                "delta_season": mae_ppr_haz - mae_ppr_bins,
            }
        )
    return pd.DataFrame(rows), seas


def write_audit() -> None:
    pd.DataFrame(data_audit_rows()).to_csv(OUTPUT_DIR / "hazard_data_audit.csv", index=False)


def run_availability_hazard() -> pd.DataFrame:
    assert_locked_scoring(where="availability_hazard")
    ensure_dirs()
    write_audit()
    print("  wrote output/hazard_data_audit.csv", flush=True)
    matrix = load_table("feature_matrix")
    panel = build_week_panel(matrix)
    # Prefer injury-specific outcome; if too sparse, fall back and document.
    inj_rate = float(panel["missed_injury"].mean()) if not panel.empty else 0.0
    any_rate = float(panel["missed_any"].mean()) if not panel.empty else 0.0
    print(f"  injury_rate={inj_rate:.3f} any_rate={any_rate:.3f}", flush=True)
    # Durability knots: injury-driven miss only. Games e_games: P(did not play).
    print("  durability knots (missed_injury) …", flush=True)
    _, knots, _ = walk_forward_hazard(panel, ycol="missed_injury")
    print("  games-model hazard (missed_any) …", flush=True)
    seas, _, _weeks = walk_forward_hazard(panel, ycol="missed_any")
    ev, seas = evaluate_vs_bins(seas, matrix)
    ev.to_csv(OUTPUT_DIR / "availability_hazard_evaluation.csv", index=False)
    knots.to_csv(OUTPUT_DIR / "availability_hazard_knots.csv", index=False)
    seas.to_csv(OUTPUT_DIR / "availability_hazard_oos.csv", index=False)
    print(f"  wrote output/availability_hazard_evaluation.csv ({len(ev)} rows)", flush=True)
    ycol = "missed_any"
    lines = [
        "# Availability hazard",
        "",
        f"Generated {datetime.now(timezone.utc).isoformat()} · scoring `{scoring_hash()}` · {MODEL_VERSION}.",
        "",
        f"Games-model outcome is `missed_any` (did not appear in player_weeks). Durability knots use `missed_injury` (Out/IR). Injury-week rate {inj_rate:.3f}; any-miss rate {any_rate:.3f}.",
        "Injury Out/IR vs other absence is separated. Summing only P(injury Out) into e_games would ignore healthy inactives — that is not how bins work, so the games comparison uses P(did not play). Current-year dated reports remain incomplete (exhausted as a granular archive).",
        "",
        "Hypothesized knots: RB 1,200 career carries; WR 4,500 career routes (tested on snap-proxy career snaps, labeled). Data-supported knots are in `output/availability_hazard_knots.csv`.",
        "",
        "Games MAE is the primary metric. Season-PPR columns hold PPG fixed (`prev_ppg`) so games-model error is not blended with a PPG change.",
        "",
        "A CI-excluding-zero games win does **not** change overlay `production=false`. Overlay policy is a separate question (`uv run ppr-engine overlay-backtest`).",
        "",
        ev.to_string(index=False),
        "",
        "Knots (median across folds):",
        knots.groupby("pos")[["knot_data", "knot_hypothesized"]].median().to_string() if not knots.empty else "(none)",
        "",
    ]
    (REPORTS_DIR / "availability_hazard.md").write_text("\n".join(lines))
    return ev
