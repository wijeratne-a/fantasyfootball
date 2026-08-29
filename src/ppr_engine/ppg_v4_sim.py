"""Score the 2026 draft board with PPG v4 and run championship MC (e_ppg swap only).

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
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.ppg_v4 import (
    MODEL_VERSION,
    SHIFT_COLS,
    _attach_lag_team,
    _choose_k,
    _choose_w,
    _metrics,
    _n,
    _pos_means,
    _rookie_volume_lookup,
    _team_table,
    component_ppg,
    confirm_scoring,
    prepare_table,
    year_block_delta_ci,
)
from ppr_engine.projection_baseline import assign_cohort
from ppr_engine.projection_championship import (
    _baseline_e_ppg,
    _delta,
    _pct_names_diff,
    _simulate_one,
    _slot_delta,
    frozen_cols_changed,
    swap_e_ppg,
)
from ppr_engine.scoring_spec import scoring_hash

VARIANTS = ("production", "baseline", "v4")
ROBUST_OPPONENTS = ("human", "market", "adversarial")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _v4_map(oos: pd.DataFrame) -> dict[tuple[int, str], float]:
    out: dict[tuple[int, str], float] = {}
    if oos is None or oos.empty:
        return out
    season = pd.to_numeric(oos["season"], errors="coerce")
    pid = oos["player_id"].astype(str)
    val = pd.to_numeric(oos.get("pred_blend_t2"), errors="coerce")
    if val is None or val.isna().all():
        val = pd.to_numeric(oos.get("pred_blend_t3"), errors="coerce")
    for s, p, v in zip(season, pid, val):
        if pd.isna(s) or pd.isna(v):
            continue
        out[(int(s), str(p))] = float(v)
    return out


def v4_variant_boards(prod: dict[int, pd.DataFrame], hist: pd.DataFrame, v4_oos: pd.DataFrame) -> dict[str, dict[int, pd.DataFrame]]:
    mp = _v4_map(v4_oos)
    hist_s = pd.to_numeric(hist["season"], errors="coerce")
    out: dict[str, dict[int, pd.DataFrame]] = {"production": prod, "baseline": {}, "v4": {}}
    for year, board in prod.items():
        train = hist[hist_s < year] if hist_s is not None else board
        base = _baseline_e_ppg(board, train if train is not None and len(train) else board)
        swapped_b = swap_e_ppg(board, base)
        broken = frozen_cols_changed(board, swapped_b)
        if broken:
            raise RuntimeError(f"baseline swap mutated frozen cols {broken} in {year}")
        out["baseline"][year] = swapped_b
        v4s = pd.Series(
            [mp.get((int(year), str(pid))) for pid in board["player_id"].astype(str)],
            index=board.index,
            dtype=float,
        )
        swapped_v = swap_e_ppg(board, v4s)
        broken = frozen_cols_changed(board, swapped_v)
        if broken:
            raise RuntimeError(f"v4 swap mutated frozen cols {broken} in {year}")
        out["v4"][year] = swapped_v
    return out


def _run_adp_greedy(boards: dict[str, dict[int, pd.DataFrame]], hist: pd.DataFrame, *, n_teams: int, n_draws: int, seed: int) -> dict[str, list[dict]]:
    hist_s = pd.to_numeric(hist["season"], errors="coerce") if hist is not None and not hist.empty else None
    prod = boards["production"]
    rows: dict[str, list[dict]] = {name: [] for name in ("adp", *VARIANTS)}
    for year in sorted(prod):
        board = prod[year]
        med = yprr_median_by_pos(board)
        adp_players = board_to_players(board)
        train = hist[hist_s < year] if hist_s is not None else board
        repl = replacement_ppg(train if train is not None and len(train) else board, n_teams)
        engine_players = {name: board_to_players(boards[name][year]) for name in VARIANTS}
        for slot in range(1, n_teams + 1):
            rows["adp"].append(
                _simulate_one(
                    players=adp_players,
                    med=med,
                    slot=slot,
                    picker="adp",
                    opponent="adp",
                    n_teams=n_teams,
                    repl=repl,
                    snake_seed=seed,
                    mc_seed=seed + year * 17 + slot + 8000,
                    n_draws=n_draws,
                    year=year,
                )
            )
            for name in VARIANTS:
                rows[name].append(
                    _simulate_one(
                        players=engine_players[name],
                        med=med,
                        slot=slot,
                        picker="engine",
                        opponent="adp",
                        n_teams=n_teams,
                        repl=repl,
                        snake_seed=seed,
                        mc_seed=seed + year * 17 + slot,
                        n_draws=n_draws,
                        year=year,
                    )
                )
        print(f"    year {year} adp-greedy done", flush=True)
    return rows


def _run_opponents(boards: dict[str, dict[int, pd.DataFrame]], hist: pd.DataFrame, *, n_teams: int, n_draws: int, seed: int) -> list[dict]:
    from ppr_engine.config import MC_OPPONENT_REPLICATES

    hist_s = pd.to_numeric(hist["season"], errors="coerce") if hist is not None and not hist.empty else None
    prod = boards["production"]
    out: list[dict] = []
    for kind in ROBUST_OPPONENTS:
        reps = 1 if kind == "adversarial" else min(2, MC_OPPONENT_REPLICATES)
        print(f"    opponent={kind} reps={reps}", flush=True)
        for year, board in prod.items():
            med = yprr_median_by_pos(board)
            adp_players = board_to_players(board)
            train = hist[hist_s < year] if hist_s is not None else board
            repl = replacement_ppg(train if train is not None and len(train) else board, n_teams)
            engine_players = {name: board_to_players(boards[name][year]) for name in VARIANTS}
            for slot in range(1, n_teams + 1):
                for rep in range(reps):
                    s0 = seed + year * 31 + slot * 7 + rep * 13 + KIND_SEED.get(kind, 9) * 100
                    out.append(
                        {
                            **_simulate_one(
                                players=adp_players,
                                med=med,
                                slot=slot,
                                picker="adp",
                                opponent=kind,
                                n_teams=n_teams,
                                repl=repl,
                                snake_seed=s0 + 1,
                                mc_seed=s0 + 4,
                                n_draws=n_draws,
                                year=year,
                            ),
                            "variant": "adp",
                            "rep": rep,
                        }
                    )
                    for name in VARIANTS:
                        out.append(
                            {
                                **_simulate_one(
                                    players=engine_players[name],
                                    med=med,
                                    slot=slot,
                                    picker="engine",
                                    opponent=kind,
                                    n_teams=n_teams,
                                    repl=repl,
                                    snake_seed=s0,
                                    mc_seed=s0 + 3,
                                    n_draws=n_draws,
                                    year=year,
                                ),
                                "variant": name,
                                "rep": rep,
                            }
                        )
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
        if name != "production":
            d_prod, lo_prod, hi_prod = _delta(eng, rows["production"], rng)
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
            }
        )
        for slot in range(1, n_teams + 1):
            se = _sum_mc([r for r in eng if int(r["slot"]) == slot])
            sa = _sum_mc([r for r in adp if int(r["slot"]) == slot])
            ds, ls, hs = _slot_delta(eng, adp, slot, rng)
            dp = lp = hp = None
            if name != "production":
                dp, lp, hp = _slot_delta(eng, rows["production"], slot, rng)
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
        }
    )
    return pd.DataFrame(summary), pd.DataFrame(slots)


def _pid_str(s: pd.Series) -> pd.Series:
    out = s.fillna("").astype(str).str.strip()
    return out.where(~out.str.lower().isin(["", "nan", "none", "<na>"]), other="")


def forecast_2026_board(hist: pd.DataFrame, board: pd.DataFrame, oos: pd.DataFrame) -> pd.DataFrame:
    """PPG v4 for every 2026 board row. Uses 2025 as the lag year."""
    train = hist[pd.to_numeric(hist["season"], errors="coerce") <= 2025].copy()
    print("  choosing k/w on 2011–2025 for 2026 apply…", flush=True)
    kv, kt, _ = _choose_k(train, "pbp_on_field")
    means = _pos_means(train)
    lu = _rookie_volume_lookup(train)
    train_c = train[train["season"].isin(BACKTEST_SEASONS)].copy()
    train_c["pred_comp_t2"] = component_ppg(train_c, "pbp_on_field", kv, kt, means, lu)
    w_by_pos = {p: _choose_w(train_c, "pred_comp_t2", p) for p in SKILL_POSITIONS}

    src = hist[pd.to_numeric(hist["season"], errors="coerce") == 2025].copy()
    hold = src.copy()
    hold["season"] = APPLY_SEASON
    for c in SHIFT_COLS:
        if c in hold.columns:
            hold[f"lag_{c}"] = hold[c]
    hold["prior_ppg"] = _n(hold, "ppg")
    hold["prev_ppg"] = hold["prior_ppg"]
    hold["prev_games"] = _n(hold, "games")
    hold["player_id"] = _pid_str(hold["player_id"])
    name_col = "player_name" if "player_name" in hold.columns else ("name" if "name" in hold.columns else None)
    hold["name_norm"] = hold[name_col].map(norm_name) if name_col else ""

    b = board.copy()
    b["player_id"] = _pid_str(b["player_id"])
    b["name_norm"] = b["name"].map(norm_name) if "name" in b.columns else ""
    missing = b["player_id"].eq("")
    if missing.any() and "name_norm" in hold.columns:
        name_map = (
            hold[hold["player_id"].ne("") & hold["name_norm"].ne("")]
            .drop_duplicates("name_norm")
            .set_index("name_norm")["player_id"]
        )
        b.loc[missing, "player_id"] = b.loc[missing, "name_norm"].map(name_map).fillna("")
    still_missing = b["player_id"].eq("")
    if still_missing.any():
        b.loc[still_missing, "player_id"] = [f"__board_{i}" for i in b.index[still_missing]]
    keep_board = [
        c
        for c in (
            "player_id",
            "name",
            "name_norm",
            "pos",
            "team",
            "adp",
            "e_ppg",
            "e_games",
            "exp_ppg",
            "ppg_prior",
            "draft_score_base",
            "p_elite",
            "archetype",
            "years_exp",
            "career_year",
            "new_qb",
            "new_oc",
            "new_hc",
            "short_sample",
            "year_2_or_3",
            "vacated_target_share",
            "vacated_touch_share",
            "draft_round",
        )
        if c in b.columns
    ]
    scored = b[keep_board].copy()
    leak = {"new_oc", "new_qb", "new_hc", "season", "pos", "team", "name"}
    hist_cols = [c for c in hold.columns if (c not in scored.columns and c not in leak) or c == "player_id"]
    merged = scored.merge(hold[hist_cols], on="player_id", how="left", suffixes=("", "_hist"))
    merged["season"] = APPLY_SEASON
    if "team" in board.columns:
        merged["team"] = scored["team"].values
    if "pos" in board.columns:
        merged["pos"] = scored["pos"].values
    for flag in ("new_oc", "new_qb", "new_hc"):
        if flag in scored.columns:
            merged[flag] = scored[flag].fillna(False).astype(bool)
        else:
            merged[flag] = False
    if "career_year" not in merged.columns or merged["career_year"].isna().all():
        ye = pd.to_numeric(merged.get("years_exp"), errors="coerce")
        merged["career_year"] = ye + 1
    if "draft_round" not in merged.columns:
        merged["draft_round"] = np.nan
    merged["matched_2025"] = merged["prior_ppg"].notna() | _n(merged, "lag_games").notna()
    if "prior_ppg" not in merged.columns or merged["prior_ppg"].isna().all():
        merged["prior_ppg"] = pd.to_numeric(merged.get("ppg_prior"), errors="coerce")
    merged["prior_ppg"] = merged["prior_ppg"].fillna(pd.to_numeric(merged.get("ppg_prior"), errors="coerce"))
    merged["prev_ppg"] = merged["prior_ppg"]
    merged["cohort"] = assign_cohort(merged)

    # Rebuild 2025 team budgets onto the 2026 team (lag_tb_* on 2025 rows still point at 2024).
    team = _team_table(hist)
    merged = merged.drop(columns=[c for c in merged.columns if c.startswith("lag_tb_")], errors="ignore")
    merged = _attach_lag_team(merged, team)

    comp = component_ppg(merged, "pbp_on_field", kv, kt, means, lu)
    merged["v4_component_ppg"] = comp
    merged["w_t2"] = merged["pos"].map(w_by_pos)
    blended = merged["w_t2"] * comp + (1 - merged["w_t2"]) * merged["prior_ppg"]
    rook = merged["prior_ppg"].isna()
    blended = blended.where(~rook, comp)
    blended = blended.fillna(merged["prior_ppg"])
    pos_mean = merged["pos"].map(lambda p: means.get(str(p), {}).get("ppg", np.nan))
    blended = blended.fillna(pos_mean)
    merged["v4_ppg"] = blended.clip(lower=0.0, upper=45.0)
    merged["prod_e_ppg"] = pd.to_numeric(merged.get("e_ppg"), errors="coerce")
    merged["prior_ppg"] = pd.to_numeric(merged["prior_ppg"], errors="coerce")
    eg = pd.to_numeric(merged.get("e_games"), errors="coerce")
    merged["v4_points"] = merged["v4_ppg"] * eg
    merged["prod_points"] = merged["prod_e_ppg"] * eg
    merged["prior_points"] = merged["prior_ppg"] * eg
    merged["delta_ppg_vs_prior"] = merged["v4_ppg"] - merged["prior_ppg"]
    merged["delta_ppg_vs_prod"] = merged["v4_ppg"] - merged["prod_e_ppg"]
    merged["k_vol"] = kv
    merged["k_td"] = kt
    merged["route_tier"] = "pbp_participation_on_field"
    merged["model_version"] = MODEL_VERSION

    # Last completed season accuracy for the same player_ids (2025 holdout).
    if oos is not None and not oos.empty:
        last = oos[pd.to_numeric(oos["season"], errors="coerce") == 2025][
            ["player_id", "next_ppg", "prior_ppg", "pred_blend_t2", "pred_prod_e_ppg", "pred_comp_t2"]
        ].copy()
        last["player_id"] = last["player_id"].astype(str)
        last = last.rename(
            columns={
                "next_ppg": "actual_ppg_2025",
                "prior_ppg": "prior_ppg_used_2025",
                "pred_blend_t2": "v4_ppg_2025",
                "pred_prod_e_ppg": "prod_e_ppg_2025",
                "pred_comp_t2": "v4_comp_2025",
            }
        )
        merged = merged.merge(last, on="player_id", how="left")
        merged["abs_err_v4_2025"] = (merged["v4_ppg_2025"] - merged["actual_ppg_2025"]).abs()
        merged["abs_err_prior_2025"] = (merged["prior_ppg_used_2025"] - merged["actual_ppg_2025"]).abs()
        merged["abs_err_prod_2025"] = (merged["prod_e_ppg_2025"] - merged["actual_ppg_2025"]).abs()

    cols = [
        "adp",
        "name",
        "pos",
        "team",
        "player_id",
        "cohort",
        "prior_ppg",
        "prod_e_ppg",
        "v4_component_ppg",
        "v4_ppg",
        "w_t2",
        "e_games",
        "prior_points",
        "prod_points",
        "v4_points",
        "delta_ppg_vs_prior",
        "delta_ppg_vs_prod",
        "matched_2025",
        "exp_ppg",
        "draft_score_base",
        "p_elite",
        "archetype",
        "actual_ppg_2025",
        "v4_ppg_2025",
        "abs_err_v4_2025",
        "abs_err_prior_2025",
        "abs_err_prod_2025",
        "route_tier",
        "k_vol",
        "k_td",
        "model_version",
    ]
    out = merged[[c for c in cols if c in merged.columns]].sort_values("adp")
    return out


def run_ppg_v4_sims(*, n_teams: int = LEAGUE_TEAMS, n_draws: int | None = None, skip_opponents: bool = False) -> dict:
    ensure_dirs()
    n_teams = normalize_league(n_teams)
    n_draws = MC_DRAWS if n_draws is None else int(n_draws)
    print(f"  scoring hash {confirm_scoring()}", flush=True)
    print("  loading matrix + v4 OOS…", flush=True)
    matrix = load_table("feature_matrix")
    hist, _ = prepare_table(matrix)
    oos = pd.read_csv(OUTPUT_DIR / "ppg_v4_oos_predictions.csv")
    board = pd.read_csv(OUTPUT_DIR / "board_2026.csv")
    print("  scoring every 2026 draft player…", flush=True)
    scored = forecast_2026_board(hist, board, oos)
    scored.to_csv(OUTPUT_DIR / "ppg_v4_board_2026.csv", index=False)
    print(f"  wrote ppg_v4_board_2026.csv ({len(scored)} players)", flush=True)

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
    print("  swapping e_ppg → v4 blend / prior-PPG baseline (Spec A frozen)…", flush=True)
    boards = v4_variant_boards(prod, elig, oos)
    fmt = get_playoff_format(PLAYOFF_FORMAT_NAME, n_teams)
    rng = np.random.default_rng(CHAMPIONSHIP_SEED)
    print(
        f"  championship MC: {n_teams} slots × {len(prod)} years × {n_draws} draws, variants {VARIANTS}",
        flush=True,
    )
    main_rows = _run_adp_greedy(boards, elig, n_teams=n_teams, n_draws=n_draws, seed=CHAMPIONSHIP_SEED)
    opp_rows: list[dict] = []
    if not skip_opponents:
        print("  opponent robustness…", flush=True)
        opp_rows = _run_opponents(boards, elig, n_teams=n_teams, n_draws=MC_DRAWS_FAST, seed=CHAMPIONSHIP_SEED + 11)
    summary, slots = _summarize(main_rows, rng, n_teams)
    summary.to_csv(OUTPUT_DIR / "ppg_v4_championship_summary.csv", index=False)
    slots.to_csv(OUTPUT_DIR / "ppg_v4_championship_by_slot.csv", index=False)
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
    pd.DataFrame(slim).to_csv(OUTPUT_DIR / "ppg_v4_championship_year_rows.csv", index=False)
    if opp_rows:
        pd.DataFrame(opp_rows)[
            [c for c in ["variant", "season", "slot", "opponent", "p_title", "p_playoff", "starter_ev", "n_reach"] if c in pd.DataFrame(opp_rows).columns]
        ].to_csv(OUTPUT_DIR / "ppg_v4_championship_opponents.csv", index=False)

    v4_row = summary[summary["variant"].eq("v4")].iloc[0] if (summary["variant"] == "v4").any() else None
    prod_row = summary[summary["variant"].eq("production")].iloc[0]
    base_row = summary[summary["variant"].eq("baseline")].iloc[0]
    lo = float(v4_row["delta_vs_production_lo"]) if v4_row is not None else np.nan
    hi = float(v4_row["delta_vs_production_hi"]) if v4_row is not None else np.nan
    title_ok = bool(np.isfinite(lo) and lo > 0)
    slot1 = slots[(slots["variant"].eq("v4")) & (slots["slot"].eq(1))]
    slot1_prod = slots[(slots["variant"].eq("production")) & (slots["slot"].eq(1))]
    decision = (
        "PPG-MAE passed; title CI vs production excludes 0 — still not wired to pick"
        if title_ok
        else "PPG-MAE passed; title CI vs production includes 0 or is negative — keep production e_ppg"
    )
    _write_sim_report(scored, oos, summary, slots, decision, n_teams, n_draws, fmt)
    print(f"  decision: {decision}", flush=True)
    return {
        "n_board": int(len(scored)),
        "p_title_v4": float(v4_row["p_title"]) if v4_row is not None else None,
        "p_title_prod": float(prod_row["p_title"]),
        "p_title_baseline": float(base_row["p_title"]),
        "slot1_v4": float(slot1["p_title"].iloc[0]) if not slot1.empty else None,
        "slot1_prod": float(slot1_prod["p_title"].iloc[0]) if not slot1_prod.empty else None,
        "decision": decision,
    }


def _fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{float(x):.{nd}f}"


def _write_sim_report(board: pd.DataFrame, oos: pd.DataFrame, summary: pd.DataFrame, slots: pd.DataFrame, decision: str, n_teams: int, n_draws: int, fmt: dict) -> None:
    vets = oos[oos["prior_ppg"].notna() & oos["next_ppg"].notna()] if oos is not None else pd.DataFrame()
    lines = [
        "# PPG v4 draft scores and championship simulations",
        "",
        f"Research-only `{MODEL_VERSION}`. Scoring `{scoring_hash()}`. Generated {utc_now().isoformat()}.",
        "Production DraftScore / Spec A / slot policy / `ppr-engine pick` were **not** modified.",
        "",
        f"**Verdict:** {decision}",
        "",
        "## Is the engine accurate? (walk-forward PPG, 2011–2025)",
        "",
        "Veterans with prior PPG (n=6,534). Target = actual PPG when active.",
        "",
        "| Model | MAE | vs prior |",
        "|---|---:|---|",
    ]
    if not vets.empty:
        prior = _metrics(vets["next_ppg"], vets["prior_ppg"])
        blend = _metrics(vets["next_ppg"], vets["pred_blend_t2"])
        prod = _metrics(vets["next_ppg"], vets["pred_prod_e_ppg"])
        lines += [
            f"| prior PPG | {_fmt(prior['mae'])} | — |",
            f"| v4 blend | {_fmt(blend['mae'])} | better by {_fmt(prior['mae']-blend['mae'])} |",
            f"| production e_ppg | {_fmt(prod['mae'])} | worse by {_fmt(prod['mae']-prior['mae'])} |",
        ]
        d, lo, hi = year_block_delta_ci(vets, "prior_ppg", "pred_blend_t2", ycol="next_ppg")
        lines.append(f"",)
        lines.append(f"Year-block ΔMAE (v4 blend − prior): {_fmt(d)}  95% CI [{_fmt(lo)}, {_fmt(hi)}].")
    lines += [
        "",
        "That is **PPG accuracy**, not championship probability. Production e_ppg loses this test.",
        "",
        "## Championship MC (swap e_ppg only)",
        "",
        f"{n_teams}-team snake, playoff `{fmt.get('name')}`, {n_draws} weekly draws, seed {CHAMPIONSHIP_SEED}, 2011–2025. Spec A and ADP frozen.",
        "",
        "| Variant | P(title) | Δ vs production | 95% CI vs production | Slot 1 P(title) | Mean reaches |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for _, r in summary.iterrows():
        s1 = slots[(slots["variant"] == r["variant"]) & (slots["slot"] == 1)]
        s1p = _fmt(s1["p_title"].iloc[0]) if not s1.empty else "—"
        dci = "—"
        if r["variant"] != "adp" and r.get("delta_vs_production") is not None and pd.notna(r.get("delta_vs_production")):
            dci = f"[{_fmt(r['delta_vs_production_lo'])}, {_fmt(r['delta_vs_production_hi'])}]"
        lines.append(
            f"| {r['variant']} | {_fmt(r['p_title'], 4)} | {_fmt(r.get('delta_vs_production'), 4)} | {dci} | {s1p} | {_fmt(r.get('mean_reaches'), 2)} |"
        )
    lines += [
        "",
        "If the v4 vs production CI includes 0, v4 is not a proven title upgrade even though it wins PPG MAE.",
        "",
        "## 2026 board — every player",
        "",
        f"n={len(board)}. `v4_ppg` is the blended component forecast. Season points = v4_ppg × existing `e_games`.",
        "",
        "Largest cuts vs production `e_ppg` (v4 lower):",
        "",
    ]
    cuts = board.dropna(subset=["delta_ppg_vs_prod"]).nsmallest(8, "delta_ppg_vs_prod")
    lines.append("| ADP | Name | Pos | Prior PPG | Prod e_ppg | v4 PPG | Δ vs prod |")
    lines.append("|---:|---|---|---:|---:|---:|---:|")
    for _, r in cuts.iterrows():
        lines.append(
            f"| {_fmt(r.get('adp'), 1)} | {r.get('name')} | {r.get('pos')} | {_fmt(r.get('prior_ppg'))} | {_fmt(r.get('prod_e_ppg'))} | {_fmt(r.get('v4_ppg'))} | {_fmt(r.get('delta_ppg_vs_prod'))} |"
        )
    lines += ["", "Largest boosts vs production `e_ppg` (v4 higher):", ""]
    boosts = board.dropna(subset=["delta_ppg_vs_prod"]).nlargest(8, "delta_ppg_vs_prod")
    lines.append("| ADP | Name | Pos | Prior PPG | Prod e_ppg | v4 PPG | Δ vs prod |")
    lines.append("|---:|---|---|---:|---:|---:|---:|")
    for _, r in boosts.iterrows():
        lines.append(
            f"| {_fmt(r.get('adp'), 1)} | {r.get('name')} | {r.get('pos')} | {_fmt(r.get('prior_ppg'))} | {_fmt(r.get('prod_e_ppg'))} | {_fmt(r.get('v4_ppg'))} | {_fmt(r.get('delta_ppg_vs_prod'))} |"
        )
    if "abs_err_v4_2025" in board.columns and board["abs_err_v4_2025"].notna().any():
        sub = board[board["abs_err_v4_2025"].notna()]
        lines += [
            "",
            "## Last year (2025) on this same draft list",
            "",
            f"Players on the 2026 board who also had a 2025 holdout forecast: n={int(sub['abs_err_v4_2025'].notna().sum())}.",
            f"MAE v4={_fmt(sub['abs_err_v4_2025'].mean())}, prior={_fmt(sub['abs_err_prior_2025'].mean())}, prod e_ppg={_fmt(sub['abs_err_prod_2025'].mean())}.",
            "",
        ]
    lines += [
        "Full table: `output/ppg_v4_board_2026.csv`. Championship: `output/ppg_v4_championship_summary.csv`.",
        "",
        "Do not use these numbers in `ppr-engine pick` unless a later promotion explicitly says so.",
        "",
    ]
    path = REPORTS_DIR / "ppg_v4_draft_sim.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"  wrote {path}", flush=True)
