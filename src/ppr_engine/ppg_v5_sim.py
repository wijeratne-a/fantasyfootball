"""Score the 2026 board with PPG v5 (rookie wiring fix) and run championship MC.

Research-only. Does not change DraftScore, Spec A, or the live pick queue.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ppr_engine.archetypes import yprr_median_by_pos
from ppr_engine.championship import get_playoff_format
from ppr_engine.championship_audit import KIND_SEED, _sum_mc
from ppr_engine.config import (
    APPLY_SEASON,
    BACKTEST_SEASONS,
    CHAMPIONSHIP_SEED,
    LEAGUE_TEAMS,
    MC_DRAWS,
    MC_DRAWS_FAST,
    PLAYOFF_FORMAT_NAME,
    SKILL_POSITIONS,
    profile_for_slot,
)
from ppr_engine.draft_backtest import _year_boards
from ppr_engine.draft_sim import board_to_players
from ppr_engine.ingest import load_table
from ppr_engine.league import normalize_league
from ppr_engine.lineup_ev import replacement_ppg, team_bye_table
from ppr_engine.market import eligible_history
from ppr_engine.names import norm_name
from ppr_engine.paths import OUTPUT_DIR, ensure_dirs
from ppr_engine.ppg_v4 import (
    SHIFT_COLS,
    _attach_lag_team,
    _choose_w,
    _n,
    _pos_means,
    _rookie_volume_lookup,
    _team_table,
    component_ppg,
)
from ppr_engine.ppg_v4_sim import _pid_str, _run_adp_greedy, _run_opponents
from ppr_engine.ppg_v5 import (
    BROKEN_2026_NAMES,
    MODEL_VERSION,
    _choose_k_xfp,
    _pid,
    _pos_mean_xfp,
    component_xfp,
    confirm_scoring,
    is_nfl_gsis,
)
from ppr_engine.projection_baseline import assign_cohort
from ppr_engine.projection_championship import (
    _delta,
    _pct_names_diff,
    _slot_delta,
    frozen_cols_changed,
    swap_e_ppg,
)
from ppr_engine.scoring_spec import scoring_hash

VARIANTS = ("production", "v4", "v5")
V4_POS_MEAN_FALLBACK = {"QB": 5.867171, "RB": 2.473137, "WR": 3.012790, "TE": 1.933586}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _map_pred(oos: pd.DataFrame, col: str) -> dict[tuple[int, str], float]:
    out: dict[tuple[int, str], float] = {}
    if oos is None or oos.empty or col not in oos.columns:
        return out
    season = pd.to_numeric(oos["season"], errors="coerce")
    pid = _pid(oos["player_id"])
    val = pd.to_numeric(oos[col], errors="coerce")
    for s, p, v in zip(season, pid, val):
        if pd.isna(s) or pd.isna(v) or not p:
            continue
        out[(int(s), str(p))] = float(v)
    return out


def v5_variant_boards(prod: dict[int, pd.DataFrame], hist: pd.DataFrame, oos: pd.DataFrame) -> dict[str, dict[int, pd.DataFrame]]:
    mp4 = _map_pred(oos, "pred_blend_t2")
    mp5 = _map_pred(oos, "pred_blend_v5")
    hist_s = pd.to_numeric(hist["season"], errors="coerce")
    out: dict[str, dict[int, pd.DataFrame]] = {"production": prod, "v4": {}, "v5": {}}
    for year, board in prod.items():
        for name, mp in (("v4", mp4), ("v5", mp5)):
            series = pd.Series(
                [mp.get((int(year), str(pid))) for pid in board["player_id"].astype(str)],
                index=board.index,
                dtype=float,
            )
            swapped = swap_e_ppg(board, series)
            broken = frozen_cols_changed(board, swapped)
            if broken:
                raise RuntimeError(f"{name} swap mutated frozen cols {broken} in {year}")
            out[name][year] = swapped
    return out


def _summarize(rows: dict[str, list[dict]], rng: np.random.Generator, n_teams: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    adp = rows["adp"]
    summary = []
    slots = []
    for name in VARIANTS:
        eng = rows[name]
        s = _sum_mc(eng)
        a = _sum_mc(adp)
        d_adp, lo_adp, hi_adp = _delta(eng, adp, rng)
        d_prod = lo_prod = hi_prod = None
        d_v4 = lo_v4 = hi_v4 = None
        if name != "production":
            d_prod, lo_prod, hi_prod = _delta(eng, rows["production"], rng)
        if name == "v5" and "v4" in rows:
            d_v4, lo_v4, hi_v4 = _delta(eng, rows["v4"], rng)
        summary.append(
            {
                "variant": name,
                "n": s.get("n"),
                "p_title": s.get("mean_p_title"),
                "p_playoff": s.get("mean_p_playoff"),
                "starter_ev": s.get("mean_starter_ev"),
                "mean_reaches": float(np.mean([r.get("n_reach") or 0 for r in eng])),
                "share_rosters_diff_from_production": 0.0 if name == "production" else _pct_names_diff(rows["production"], eng),
                "delta_vs_adp": d_adp,
                "delta_vs_adp_lo": lo_adp,
                "delta_vs_adp_hi": hi_adp,
                "delta_vs_production": d_prod,
                "delta_vs_production_lo": lo_prod,
                "delta_vs_production_hi": hi_prod,
                "delta_vs_v4": d_v4,
                "delta_vs_v4_lo": lo_v4,
                "delta_vs_v4_hi": hi_v4,
            }
        )
        for slot in range(1, n_teams + 1):
            se = _sum_mc([r for r in eng if int(r["slot"]) == slot])
            sa = _sum_mc([r for r in adp if int(r["slot"]) == slot])
            ds, ls, hs = _slot_delta(eng, adp, slot, rng)
            dp = lp = hp = None
            dv = lv = hv = None
            if name != "production":
                dp, lp, hp = _slot_delta(eng, rows["production"], slot, rng)
            if name == "v5":
                dv, lv, hv = _slot_delta(eng, rows["v4"], slot, rng)
            slots.append(
                {
                    "variant": name,
                    "slot": slot,
                    "profile": profile_for_slot(slot, n_teams)["name"],
                    "p_title": se.get("mean_p_title"),
                    "adp_p_title": sa.get("mean_p_title"),
                    "delta_vs_adp": ds,
                    "delta_vs_production": dp,
                    "delta_vs_production_lo": lp,
                    "delta_vs_production_hi": hp,
                    "delta_vs_v4": dv,
                    "delta_vs_v4_lo": lv,
                    "delta_vs_v4_hi": hv,
                    "mean_reaches": float(np.mean([r.get("n_reach") or 0 for r in eng if int(r["slot"]) == slot])),
                }
            )
    adp_sum = _sum_mc(adp)
    summary.append(
        {
            "variant": "adp",
            "n": adp_sum.get("n"),
            "p_title": adp_sum.get("mean_p_title"),
            "p_playoff": adp_sum.get("mean_p_playoff"),
            "starter_ev": adp_sum.get("mean_starter_ev"),
            "mean_reaches": 0.0,
            "share_rosters_diff_from_production": 1.0,
            "delta_vs_adp": 0.0,
            "delta_vs_adp_lo": 0.0,
            "delta_vs_adp_hi": 0.0,
            "delta_vs_production": None,
            "delta_vs_production_lo": None,
            "delta_vs_production_hi": None,
            "delta_vs_v4": None,
            "delta_vs_v4_lo": None,
            "delta_vs_v4_hi": None,
        }
    )
    return pd.DataFrame(summary), pd.DataFrame(slots)


def _draft_2026_lookup() -> pd.DataFrame:
    dp = load_table("draft_picks").copy()
    dp["season"] = pd.to_numeric(dp["season"], errors="coerce")
    dp["name_norm"] = dp["pfr_player_name"].map(norm_name)
    dp["pos_simple"] = dp["position"].astype(str).str.upper().replace({"FB": "RB", "HB": "RB"})
    return dp


def attach_board_history(hist: pd.DataFrame, board: pd.DataFrame) -> pd.DataFrame:
    """Fix the v4 wiring gap: draft_round from 2026 picks; last NFL season by gsis, never name-only for 2026 class."""
    b = board.copy()
    b["player_id"] = _pid_str(b["player_id"])
    b["name_norm"] = b["name"].map(norm_name) if "name" in b.columns else ""
    dp = _draft_2026_lookup()
    d26 = dp[dp["season"].eq(2026)]
    h = hist.copy()
    h["player_id"] = _pid(h["player_id"])
    name_col = "player_name" if "player_name" in h.columns else "name"
    h["name_norm"] = h[name_col].map(norm_name) if name_col in h.columns else ""
    h["season"] = pd.to_numeric(h["season"], errors="coerce")

    # 2026 draft_round / gsis by name, prefer same skill position.
    d26u = d26.sort_values(["name_norm", "round", "pick"]).drop_duplicates("name_norm")
    b = b.merge(
        d26u[["name_norm", "round", "gsis_id", "pos_simple"]].rename(
            columns={"round": "draft_round_2026", "gsis_id": "gsis_2026", "pos_simple": "draft_pos_2026"}
        ),
        on="name_norm",
        how="left",
    )
    career = dp.sort_values(["name_norm", "season"]).drop_duplicates("name_norm", keep="last")
    b = b.merge(
        career[["name_norm", "round", "gsis_id"]].rename(columns={"round": "career_draft_round", "gsis_id": "career_gsis"}),
        on="name_norm",
        how="left",
    )
    if "draft_round" not in b.columns:
        b["draft_round"] = np.nan
    b["draft_round"] = pd.to_numeric(b["draft_round"], errors="coerce")
    b["draft_round"] = b["draft_round"].fillna(pd.to_numeric(b["draft_round_2026"], errors="coerce"))
    b["draft_round"] = b["draft_round"].fillna(pd.to_numeric(b["career_draft_round"], errors="coerce"))

    resolved = []
    paths = []
    last_seasons = []
    for i, row in b.iterrows():
        g26 = row.get("gsis_2026")
        gcar = row.get("career_gsis")
        in_2026 = pd.notna(row.get("draft_round_2026"))
        gsis = g26 if is_nfl_gsis(g26) else (gcar if is_nfl_gsis(gcar) else "")
        pid = str(row.get("player_id") or "")
        if is_nfl_gsis(pid):
            gsis = pid
        hist_id = h[h["player_id"].eq(str(gsis))] if gsis else h.iloc[0:0]
        if in_2026 and not (gsis and len(hist_id)):
            # True 2026 draftee (or Hunter-style gsis with no stats). Do not attach hist by name.
            resolved.append(str(gsis) if gsis else f"__rook_{i}")
            paths.append("rookie_draft_capital")
            last_seasons.append(np.nan)
            continue
        if gsis and len(hist_id):
            last = hist_id.sort_values("season").iloc[-1]
            resolved.append(str(last["player_id"]))
            paths.append("last_nfl_season_by_gsis")
            last_seasons.append(int(last["season"]))
            continue
        # No hist, but we have draft capital (2025 class with no stats, name-mismatch 2026 class, etc.)
        if pd.notna(row.get("draft_round")):
            resolved.append(str(gsis) if gsis else f"__rook_{i}")
            paths.append("rookie_draft_capital")
            last_seasons.append(np.nan)
            continue
        # Veterans not in 2026 class: last hist by name.
        by_name = h[h["name_norm"].eq(row["name_norm"])]
        if len(by_name):
            last = by_name.sort_values("season").iloc[-1]
            resolved.append(str(last["player_id"]))
            paths.append("last_nfl_season_by_name")
            last_seasons.append(int(last["season"]))
            continue
        resolved.append(f"__board_{i}")
        paths.append("unmatched")
        last_seasons.append(np.nan)
    b["player_id"] = resolved
    b["forecast_path"] = paths
    b["hist_season_used"] = last_seasons
    return b


def _lag_from_hist_row(hist: pd.DataFrame, player_id: str, season: float) -> pd.Series | None:
    if pd.isna(season):
        return None
    sub = hist[(_pid(hist["player_id"]).eq(str(player_id))) & (pd.to_numeric(hist["season"], errors="coerce").eq(int(season)))]
    if sub.empty:
        return None
    return sub.iloc[-1]


def forecast_2026_board_v5(hist: pd.DataFrame, board: pd.DataFrame, oos: pd.DataFrame, folds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = hist[pd.to_numeric(hist["season"], errors="coerce") <= 2025].copy()
    print("  choosing k_xfp / w_v5 on 2011–2025 for 2026 apply…", flush=True)
    k_xfp, _ = _choose_k_xfp(train)
    means = _pos_means(train)
    lu = _rookie_volume_lookup(train)
    mu_x = _pos_mean_xfp(train)
    kv = float(folds["k_vol_v4"].iloc[-1]) if folds is not None and not folds.empty and "k_vol_v4" in folds.columns else 4.0
    kt = float(folds["k_td_v4"].iloc[-1]) if folds is not None and not folds.empty and "k_td_v4" in folds.columns else 12.0
    train_c = train[train["season"].isin(BACKTEST_SEASONS)].copy()
    train_c["pred_comp_v5"] = component_xfp(train_c, k_xfp, mu_x).where(
        train_c["lag_xfp_ppg"].notna(),
        component_ppg(train_c, "pbp_on_field", kv, kt, means, lu),
    )
    w_by_pos = {p: _choose_w(train_c, "pred_comp_v5", p) for p in SKILL_POSITIONS}

    scored_board = attach_board_history(hist, board)
    rows = []
    for _, brow in scored_board.iterrows():
        hold = pd.DataFrame([{c: np.nan for c in hist.columns}])
        hold["season"] = APPLY_SEASON
        hold["pos"] = brow.get("pos")
        hold["team"] = brow.get("team")
        hold["player_id"] = brow.get("player_id")
        hold["draft_round"] = brow.get("draft_round")
        hold["new_oc"] = bool(brow.get("new_oc") or False)
        hold["new_qb"] = bool(brow.get("new_qb") or False)
        hold["new_hc"] = bool(brow.get("new_hc") or False)
        src = _lag_from_hist_row(hist, str(brow.get("player_id")), brow.get("hist_season_used"))
        if src is not None:
            for c in SHIFT_COLS + ["xfp_ppg", "xfp_plays", "games", "ppg"]:
                if c in src.index:
                    hold[f"lag_{c}"] = src[c]
            hold["prior_ppg"] = src.get("ppg")
            hold["lag_games"] = src.get("games")
            hold["lag_xfp_ppg"] = src.get("xfp_ppg")
            hold["lag_xfp_plays"] = src.get("xfp_plays")
            for c in src.index:
                if str(c).startswith("lag_tb_") or c in {"pos", "team"}:
                    continue
        else:
            hold["prior_ppg"] = np.nan
            hold["lag_xfp_ppg"] = np.nan
        hold["cohort"] = assign_cohort(hold)
        rows.append(hold.iloc[0])
    merged = pd.DataFrame(rows).reset_index(drop=True)
    for c in scored_board.columns:
        if c not in merged.columns:
            merged[c] = scored_board[c].values
        elif c in ("pos", "team", "player_id", "draft_round", "name", "adp", "forecast_path", "hist_season_used", "name_norm"):
            merged[c] = scored_board[c].values
    # 2026 team budgets as lag (same as v4: attach last completed season team table shifted to APPLY_SEASON).
    team = _team_table(hist)
    merged = merged.drop(columns=[c for c in merged.columns if str(c).startswith("lag_tb_")], errors="ignore")
    merged = _attach_lag_team(merged, team)
    if "new_oc" not in merged.columns:
        merged["new_oc"] = False
    merged["pred_comp_xfp"] = component_xfp(merged, k_xfp, mu_x)
    merged["pred_comp_v4"] = component_ppg(merged, "pbp_on_field", kv, kt, means, lu)
    merged["pred_comp_v5"] = merged["pred_comp_xfp"].where(merged["lag_xfp_ppg"].notna(), merged["pred_comp_v4"])
    merged["w_v5"] = merged["pos"].map(w_by_pos)
    blended = merged["w_v5"] * merged["pred_comp_v5"] + (1 - merged["w_v5"]) * pd.to_numeric(merged["prior_ppg"], errors="coerce")
    rook = pd.to_numeric(merged["prior_ppg"], errors="coerce").isna()
    blended = blended.where(~rook, merged["pred_comp_v5"])
    blended = blended.fillna(merged["pred_comp_v5"])
    pos_mean = merged["pos"].map(lambda p: means.get(str(p), {}).get("ppg", np.nan))
    merged["used_pos_mean"] = blended.isna() & pos_mean.notna()
    blended = blended.fillna(pos_mean)
    merged["v5_ppg"] = blended.clip(lower=0.0, upper=45.0)
    merged["prod_e_ppg"] = pd.to_numeric(merged.get("e_ppg"), errors="coerce")
    merged["prior_ppg"] = pd.to_numeric(merged["prior_ppg"], errors="coerce")
    merged["k_xfp"] = k_xfp
    merged["model_version"] = MODEL_VERSION
    merged["matched_hist"] = merged["forecast_path"].astype(str).str.startswith("last_nfl")

    v4b = pd.read_csv(OUTPUT_DIR / "ppg_v4_board_2026.csv") if (OUTPUT_DIR / "ppg_v4_board_2026.csv").exists() else pd.DataFrame()
    if not v4b.empty:
        v4b["name_norm"] = v4b["name"].map(norm_name)
        merged = merged.merge(v4b[["name_norm", "v4_ppg", "matched_2025"]].drop_duplicates("name_norm"), on="name_norm", how="left")

    cols = [
        "adp", "name", "pos", "team", "player_id", "cohort", "forecast_path", "hist_season_used",
        "draft_round", "prior_ppg", "lag_xfp_ppg", "prod_e_ppg", "pred_comp_v4", "pred_comp_xfp",
        "pred_comp_v5", "v5_ppg", "w_v5", "v4_ppg", "matched_2025", "matched_hist", "used_pos_mean",
        "e_games", "k_xfp", "model_version",
    ]
    out = merged[[c for c in cols if c in merged.columns]].sort_values("adp")

    # Verification for the 27
    fix_rows = []
    for name in BROKEN_2026_NAMES:
        nn = norm_name(name)
        r = out[out["name"].map(norm_name).eq(nn)]
        if r.empty:
            continue
        rr = r.iloc[0]
        pos = str(rr.get("pos"))
        v5p = float(pd.to_numeric(pd.Series([rr.get("v5_ppg")]), errors="coerce").iloc[0])
        fallback = V4_POS_MEAN_FALLBACK.get(pos)
        is_fb = fallback is not None and abs(v5p - fallback) < 0.05
        fix_rows.append(
            {
                "name": name,
                "pos": pos,
                "draft_round_2026": rr.get("draft_round"),
                "forecast_path": rr.get("forecast_path"),
                "hist_season_used": rr.get("hist_season_used"),
                "player_id": rr.get("player_id"),
                "prior_ppg": rr.get("prior_ppg"),
                "lag_xfp_ppg": rr.get("lag_xfp_ppg"),
                "v4_ppg": rr.get("v4_ppg"),
                "v5_ppg": v5p,
                "v4_component": rr.get("pred_comp_v4"),
                "is_positional_mean_fallback": bool(is_fb or rr.get("used_pos_mean")),
            }
        )
    rook_fix = pd.DataFrame(fix_rows)
    rook_fix.to_csv(OUTPUT_DIR / "ppg_v5_rookie_fix_verification.csv", index=False)
    return out, rook_fix


def run_ppg_v5_sims(
    *,
    hist: pd.DataFrame,
    oos: pd.DataFrame,
    folds: pd.DataFrame,
    n_teams: int = LEAGUE_TEAMS,
    n_draws: int | None = None,
    skip_opponents: bool = False,
) -> dict:
    ensure_dirs()
    n_teams = normalize_league(n_teams)
    n_draws = MC_DRAWS if n_draws is None else int(n_draws)
    print(f"  scoring hash {confirm_scoring()}", flush=True)
    board = pd.read_csv(OUTPUT_DIR / "board_2026.csv")
    print("  scoring every 2026 draft player (rookie wiring fix on)…", flush=True)
    scored, rook_fix = forecast_2026_board_v5(hist, board, oos, folds)
    scored.to_csv(OUTPUT_DIR / "ppg_v5_board_2026.csv", index=False)
    print(f"  wrote ppg_v5_board_2026.csv ({len(scored)} players); rookie-fix n={len(rook_fix)}", flush=True)
    if not rook_fix.empty:
        n_fb = int(rook_fix["is_positional_mean_fallback"].sum())
        print(f"  still on positional mean: {n_fb}/{len(rook_fix)}", flush=True)

    matrix = load_table("feature_matrix")
    pred_path = OUTPUT_DIR / "backtest_predictions.csv"
    if not pred_path.exists():
        raise SystemExit("missing backtest_predictions.csv — run: uv run ppr-engine backtest")
    preds = pd.read_csv(pred_path)
    elig = eligible_history(matrix)
    try:
        byes = team_bye_table(load_table("schedules"))
    except FileNotFoundError:
        byes = pd.DataFrame()
    print("  building historical year boards (production e_ppg)…", flush=True)
    prod = _year_boards(matrix, preds, elig, byes)
    print("  swapping e_ppg → v4 blend / v5 blend (Spec A frozen)…", flush=True)
    boards = v5_variant_boards(prod, elig, oos)
    fmt = get_playoff_format(PLAYOFF_FORMAT_NAME, n_teams)
    rng = np.random.default_rng(CHAMPIONSHIP_SEED)
    print(
        f"  championship MC: {n_teams} slots × {len(prod)} years × {n_draws} draws, variants {VARIANTS}, format {fmt}",
        flush=True,
    )
    # Reuse v4_sim loops by temporarily agreeing on variant names.
    from ppr_engine import ppg_v4_sim as v4sim

    old = v4sim.VARIANTS
    v4sim.VARIANTS = VARIANTS
    try:
        main_rows = _run_adp_greedy(boards, elig, n_teams=n_teams, n_draws=n_draws, seed=CHAMPIONSHIP_SEED)
        opp_rows: list[dict] = []
        if not skip_opponents:
            print("  opponent robustness…", flush=True)
            opp_rows = _run_opponents(boards, elig, n_teams=n_teams, n_draws=MC_DRAWS_FAST, seed=CHAMPIONSHIP_SEED + 11)
    finally:
        v4sim.VARIANTS = old
    summary, slots = _summarize(main_rows, rng, n_teams)
    summary.to_csv(OUTPUT_DIR / "ppg_v5_championship_summary.csv", index=False)
    slots.to_csv(OUTPUT_DIR / "ppg_v5_championship_by_slot.csv", index=False)
    slim = []
    for variant, recs in main_rows.items():
        for r in recs:
            slim.append(
                {
                    "variant": variant,
                    "season": r.get("season"),
                    "slot": r.get("slot"),
                    "p_title": r.get("p_title"),
                    "p_playoff": r.get("p_playoff"),
                    "starter_ev": r.get("starter_ev"),
                    "n_reach": r.get("n_reach"),
                    "pick_names": r.get("pick_names"),
                }
            )
    pd.DataFrame(slim).to_csv(OUTPUT_DIR / "ppg_v5_championship_year_rows.csv", index=False)
    if opp_rows:
        pd.DataFrame(opp_rows)[
            [c for c in ("variant", "season", "slot", "opponent", "picker", "p_title", "p_playoff", "starter_ev", "n_reach") if c in pd.DataFrame(opp_rows).columns or True]
        ].to_csv(OUTPUT_DIR / "ppg_v5_championship_opponents.csv", index=False)
    return {"summary": summary, "slots": slots, "rookie_fix": rook_fix, "board": scored}
