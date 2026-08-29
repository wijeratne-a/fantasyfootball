"""Score the 2026 8-team ADP board against the historical breakout blueprint."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ppr_engine.blueprint import eval_rules
from ppr_engine.config import (
    APPLY_SEASON,
    DRAFT_SLOT,
    LEAGUE_TEAMS,
    LEAGUE_WINNER_ADP,
    MIN_GAMES,
    SEASONS,
    SKILL_POSITIONS,
    SLEEPER_P_ELITE,
    SLOT_QUEUE_PICKER,
    SUPPORTED_LEAGUE_SIZES,
    profile_for_slot,
)
from ppr_engine.league import normalize_league
from ppr_engine.context_features import attach_context
from ppr_engine.draft_score import attach_draft_profile, rescore_with_health
from ppr_engine.draft_sim import recommended_queue
from ppr_engine.adp_snapshots import attach_adp_movement, attach_live_risk_delta, content_hash, snapshot_adp
from ppr_engine.live_status import apply_live_status
from ppr_engine.features import LAG_BOOLS, LAG_FEATURES, attach_next_man
from ppr_engine.ingest import load_or_fetch_adp, load_table, save_table
from ppr_engine.model import fit_p_elite, predict_p_elite
from ppr_engine.points import attach_e_ppg_z, fit_e_ppg, predict_e_ppg
from ppr_engine.paths import OUTPUT_DIR, ensure_dirs
from ppr_engine.board_contract import (
    INCUMBENT_IDENTITY,
    RIDGE_DISPLAY_IDENTITY,
    IncumbentUnavailable,
    assign_incumbent_and_ridge_display,
    attach_identity_aliases,
    inspect_data_health,
    write_board_with_manifest,
)
from ppr_engine.scoring_spec import assert_locked_scoring
from ppr_engine.names import last_first_token, norm_name
from ppr_engine.scheme_era import era_flags, era_interactions
from ppr_engine.scoring import canon_pos


def _shipped_sim_weights(n_teams: int) -> dict | None:
    """Grid overlay on top of the slot profile when draft-backtest shipped a best cell."""
    n = normalize_league(n_teams)
    path = OUTPUT_DIR / ("draft_backtest.json" if n == 8 else f"draft_backtest_{n}.json")
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("shipped_weights") != "grid_best":
        return None
    best = (payload.get("grid") or {}).get("best") or {}
    weights = best.get("weights")
    return weights if isinstance(weights, dict) else None


def _attach_visible_flags(board: pd.DataFrame) -> pd.DataFrame:
    """Explanation-only flags. Does not change Spec A or DraftScore."""
    from ppr_engine.pick_dispatch import info_confidence

    out = board.copy()
    confs = []
    reasons = []
    for _, r in out.iterrows():
        d = r.to_dict()
        c = info_confidence(d)
        bits = []
        if c != "high":
            bits.append(c)
        if bool(d.get("short_sample")):
            bits.append("short_sample")
        if bool(d.get("year_2_or_3")):
            bits.append("early_career")
        if bool(d.get("new_qb")):
            bits.append("new_qb_context")
        if bool(d.get("new_hc")):
            bits.append("new_coach_context")
        if d.get("live_status"):
            bits.append(f"live:{d.get('live_status')}")
        if d.get("adp_stale"):
            bits.append("adp_stale")
        confs.append(c)
        reasons.append("; ".join(bits))
    out["data_completeness"] = confs
    # Frozen pick_dispatch still keys player dicts on information_confidence.
    # Same join-completeness value, not a calibration claim.
    out["information_confidence"] = confs
    out["confidence_reasons"] = reasons
    out["role_uncertainty"] = (
        pd.to_numeric(out.get("vacated_target_share"), errors="coerce").isna()
        & out["pos"].astype(str).isin(["WR", "RB", "TE"])
        & out.get("year_2_or_3", False).astype(bool)
        if "year_2_or_3" in out.columns
        else False
    )
    out["new_qb_context"] = out["new_qb"].astype(bool) if "new_qb" in out.columns else False
    out["new_coach_context"] = out["new_hc"].astype(bool) if "new_hc" in out.columns else False
    _vac = pd.to_numeric(out.get("vacated_target_share"), errors="coerce")
    _source_row_found = _vac.notna()
    out["vacated_volume_context"] = _vac.fillna(0).gt(0.15)  # silent-fill-ok: no vacated-volume row means 0 share
    _ = _source_row_found
    out["depth_chart_competition"] = out["thin_wr_room"].astype(bool) if "thin_wr_room" in out.columns else False
    from ppr_engine.trust_flags import attach_trust_flags, load_trust_inputs

    hist, rosters, overrides = load_trust_inputs()
    out = attach_trust_flags(out, hist=hist, rosters=rosters, overrides=overrides)
    return out


def apply_2026(
    analysis: dict | None = None,
    slot: int | None = None,
    *,
    n_teams: int | None = None,
) -> pd.DataFrame:
    ensure_dirs()
    assert_locked_scoring(where="apply_2026")
    primary = normalize_league(n_teams if n_teams is not None else LEAGUE_TEAMS)
    if analysis is None:
        analysis = json.loads((OUTPUT_DIR / "analysis.json").read_text())
    matrix = load_table("feature_matrix")
    adp = load_or_fetch_adp(LEAGUE_TEAMS)
    adp26 = adp[pd.to_numeric(adp["season"], errors="coerce") == APPLY_SEASON].copy()
    if adp26.empty:
        latest = pd.to_numeric(adp["season"], errors="coerce").max()
        adp26 = adp[pd.to_numeric(adp["season"], errors="coerce") == latest].copy()
        adp26["adp_year_used"] = int(latest)
    else:
        adp26["adp_year_used"] = APPLY_SEASON

    hist = matrix[matrix["season"] == APPLY_SEASON - 1].copy()
    hist["name_norm"] = hist["player_name"].map(norm_name)
    hist["pos"] = hist["pos"].astype(str)

    adp26["pos"] = adp26["position"].map(lambda p: canon_pos(p) or str(p).upper())
    adp26["name_norm"] = adp26["name"].map(norm_name)

    board = adp26.merge(
        hist,
        on=["name_norm", "pos"],
        how="left",
        suffixes=("_adp", "_hist"),
    )
    miss = board["player_id"].isna()
    if miss.any():
        hist = hist.copy()
        hist["last"], hist["first"] = zip(*hist["player_name"].map(lambda n: last_first_token(n)))
        hist["init"] = hist["first"].str[:1]
        board.loc[miss, "last"] = board.loc[miss, "name"].map(lambda n: last_first_token(n)[0])
        board.loc[miss, "init"] = board.loc[miss, "name"].map(lambda n: last_first_token(n)[1][:1])
        extra = hist.drop_duplicates(["pos", "last", "init"], keep="first")
        extra = extra.rename(columns={c: f"{c}_fb" for c in extra.columns if c not in {"pos", "last", "init"}})
        board = board.merge(extra, on=["pos", "last", "init"], how="left")
        for c in hist.columns:
            if c in {"pos", "last", "init", "name_norm"}:
                continue
            fb = f"{c}_fb"
            if fb in board.columns and c in board.columns:
                board[c] = board[c].where(board[c].notna(), board[fb])
            elif fb in board.columns:
                board[c] = board[fb]
        board = board.drop(columns=[c for c in board.columns if c.endswith("_fb")], errors="ignore")

    # Stash 2024 (already on prev_* of the 2025 row) before overwriting with 2025.
    for col in (
        "wopr",
        "wopr_shrunk",
        "backfield_touch_share",
        "xfp_per_game",
        "xfp_per_game_shrunk",
        "weighted_opp_per_game",
        "weighted_opp_per_game_shrunk",
        "target_share",
        "target_share_shrunk",
    ):
        src = f"prev_{col}"
        if src in board.columns:
            board[f"prev2_{col}"] = board[src]

    # 2025 is N-1 for 2026: overwrite every prev_* with the 2025 contemporaneous value.
    lag_src = set(LAG_FEATURES) | set(LAG_BOOLS)
    for col in lag_src:
        if col in board.columns:
            board[f"prev_{col}"] = board[col]

    m26 = matrix[matrix["season"] == APPLY_SEASON]
    if not m26.empty:
        m26 = m26.copy()
        m26["name_norm"] = m26["player_name"].map(norm_name)
        flags = m26[
            [
                c
                for c in [
                    "name_norm",
                    "pos",
                    "new_hc",
                    "new_oc",
                    "new_qb",
                    "vacated_target_share",
                    "vacated_touch_share",
                    "ol_upgrade_proxy",
                    "qb_upgrade_proxy",
                    "thin_wr_room",
                    "year_2_or_3",
                    "team",
                ]
                if c in m26.columns
            ]
        ]
        board = board.merge(flags, on=["name_norm", "pos"], how="left", suffixes=("", "_y2026"))
        for c in [
            "new_hc",
            "new_oc",
            "new_qb",
            "vacated_target_share",
            "vacated_touch_share",
            "ol_upgrade_proxy",
            "qb_upgrade_proxy",
            "thin_wr_room",
        ]:
            y = f"{c}_y2026"
            if y in board.columns:
                board[c] = board[y].where(board[y].notna(), board.get(c))

    board = attach_next_man(board)
    for col in (
        "upcoming_sos_dvp",
        "acquired_via_trade",
        "trade_acquired_share",
        "qb_prior_pass_epa",
        "new_dc",
        "ol_upgrade_draft",
        "role_floor",
    ):
        if col in matrix.columns and col not in board.columns:
            board[col] = np.nan
    try:
        sos = load_table("upcoming_sos")
        sos26 = sos[pd.to_numeric(sos["season"], errors="coerce") == APPLY_SEASON]
        if not sos26.empty:
            board = board.merge(
                sos26[["team", "pos", "upcoming_sos_dvp"]].rename(columns={"upcoming_sos_dvp": "upcoming_sos_dvp_26"}),
                on=["team", "pos"],
                how="left",
            )
            board["upcoming_sos_dvp"] = board["upcoming_sos_dvp_26"].where(
                board["upcoming_sos_dvp_26"].notna(), board.get("upcoming_sos_dvp")
            )
    except FileNotFoundError:
        pass
    board = attach_context(board)
    flags = era_flags(APPLY_SEASON)
    for k, v in flags.items():
        board[k] = v
    board = era_interactions(board)

    hist_eligible = matrix[
        matrix["season"].isin(SEASONS) & (pd.to_numeric(matrix["games"], errors="coerce") >= MIN_GAMES)
    ]
    spec = "A"
    models = fit_p_elite(hist_eligible, spec=spec)
    board["p_elite"] = predict_p_elite(board, models, apply_short_penalty=True)
    board["p_elite_spec"] = spec
    ep_models = fit_e_ppg(hist_eligible)
    ridge = predict_e_ppg(board, ep_models)
    try:
        board = assign_incumbent_and_ridge_display(board, ridge)
    except IncumbentUnavailable as exc:
        raise SystemExit(str(exc)) from exc
    board["e_ppg_z"] = attach_e_ppg_z(board)

    scored_rows = []
    for pos in SKILL_POSITIONS:
        rules = analysis["blueprints"][pos]["rules"]
        sub = board[board["pos"] == pos].copy()
        for _, r in sub.iterrows():
            hits, detail = eval_rules(r, rules, fallback_contemporaneous=True)
            adp_val = r.get("adp_adp", r.get("adp"))
            try:
                adp_n = float(adp_val) if pd.notna(adp_val) else np.nan
            except (TypeError, ValueError):
                adp_n = np.nan
            late = bool(pd.isna(adp_n) or adp_n > LEAGUE_WINNER_ADP)
            p_el = r.get("p_elite")
            try:
                p_el = float(p_el) if pd.notna(p_el) else np.nan
            except (TypeError, ValueError):
                p_el = np.nan
            short = bool(r.get("short_sample"))
            matched = bool(pd.notna(r.get("player_id")))
            near = hits >= max(2, len(rules) - 1)
            # Old sleeper stamp (late + 4/5) is late_unproven only.
            late_unproven = late and near and matched
            sleeper = (
                late
                and matched
                and (not short)
                and pd.notna(p_el)
                and p_el >= SLEEPER_P_ELITE
            )
            scored_rows.append(
                {
                    "name": r.get("name") or r.get("player_name"),
                    "pos": pos,
                    "team": r.get("team_adp") or r.get("adp_team") or r.get("team"),
                    "adp": adp_n,
                    "adp_year": r.get("adp_year_used"),
                    "player_id": r.get("player_id"),
                    "matched_history": matched,
                    "ppg_prior": r.get("ppg"),
                    "games_prior": r.get("games"),
                    "short_sample": short,
                    "target_share_prior": r.get("target_share"),
                    "route_participation_prior": r.get("route_participation"),
                    "vacated_target_share": r.get("vacated_target_share"),
                    "vacated_touch_share": r.get("vacated_touch_share"),
                    "next_man_target": r.get("next_man_target"),
                    "next_man_touch": r.get("next_man_touch"),
                    "new_hc": r.get("new_hc"),
                    "new_qb": r.get("new_qb"),
                    "year_2_or_3": r.get("year_2_or_3"),
                    "career_year": r.get("career_year"),
                    "years_exp": r.get("years_exp"),
                    "prev_games": r.get("games"),
                    "prev_ppg": r.get("ppg"),
                    "bye": r.get("bye"),
                    "prev_rush_yards": r.get("prev_rush_yards"),
                    "prev_rushing_qb_400": r.get("prev_rushing_qb_400"),
                    "prev_target_share": r.get("prev_target_share", r.get("target_share")),
                    "prev_yprr": r.get("prev_yprr"),
                    "prev_backfield_touch_share": r.get("prev_backfield_touch_share"),
                    "prev_offense_snap_pct": r.get("prev_offense_snap_pct"),
                    "prev_route_participation": r.get("prev_route_participation"),
                    "prev_air_yards_share": r.get("prev_air_yards_share"),
                    "prev_sum_targets": r.get("prev_sum_targets"),
                    "prev_sum_carries": r.get("prev_sum_carries"),
                    "prev_sum_receptions": r.get("prev_sum_receptions"),
                    "prev_inside5_carry_share": r.get("prev_inside5_carry_share"),
                    "prev_sum_passing_attempts": r.get("prev_sum_passing_attempts"),
                    "prev_xfp_per_game": r.get("prev_xfp_per_game"),
                    "prev_tprr": r.get("prev_tprr"),
                    "prev_injury_out_weeks": r.get("prev_injury_out_weeks", r.get("injury_out_weeks")),
                    "thin_wr_room": r.get("thin_wr_room"),
                    "e_ppg": None if pd.isna(r.get("e_ppg")) else round(float(r.get("e_ppg")), 3),
                    "ridge_display_e_ppg": None
                    if pd.isna(r.get("ridge_display_e_ppg"))
                    else round(float(r.get("ridge_display_e_ppg")), 3),
                    "production_forecast_identity": r.get("production_forecast_identity") or INCUMBENT_IDENTITY,
                    "e_ppg_z": None if pd.isna(r.get("e_ppg_z")) else round(float(r.get("e_ppg_z")), 3),
                    "blueprint_hits": hits,
                    "blueprint_n": len(rules),
                    "blueprint_score": hits / len(rules) if rules else 0.0,
                    "p_elite": None if pd.isna(p_el) else round(p_el, 4),
                    "p_model": None if pd.isna(p_el) else round(p_el, 4),
                    "late_round": late,
                    "late_unproven": late_unproven and not sleeper,
                    "sleeper": sleeper,
                    "rule_detail": "; ".join(detail),
                }
            )
    out = pd.DataFrame(scored_rows)
    slot_n = int(slot if slot is not None else DRAFT_SLOT)
    primary_board = None
    keep_drop = [
        "prev_rush_yards",
        "prev_rushing_qb_400",
        "prev_yprr",
        "prev_offense_snap_pct",
        "prev_route_participation",
        "prev_air_yards_share",
        "prev_sum_receptions",
        "prev_sum_passing_attempts",
        "prev_xfp_per_game",
        "prev_tprr",
        "career_year",
        "archetype_bonus",
        "archetype_bonus_r4_6",
        "archetype_bonus_late",
    ]
    for n in SUPPORTED_LEAGUE_SIZES:
        board_n = _board_for_league(out, hist_eligible, n, hist_all=matrix[matrix["season"].isin(SEASONS)])
        board_n["p_elite"] = pd.to_numeric(board_n["p_model"], errors="coerce")
        board_n = attach_identity_aliases(board_n)
        board_n = board_n.sort_values(["adp", "pos"], ascending=[True, True], na_position="last")
        drop = [c for c in keep_drop if c in board_n.columns]
        board_out = board_n.drop(columns=drop, errors="ignore")
        profile = profile_for_slot(slot_n, n)
        queue = recommended_queue(
            board_n,
            slot_n,
            n_teams=n,
            weights=_shipped_sim_weights(n),
            profile=profile,
        )
        _write_authorized_league_board(board_out, n, primary=n == primary)
        queue.to_csv(OUTPUT_DIR / f"queue_2026_{n}.csv", index=False)
        if n == primary:
            save_table("board_2026", board_out)
            queue.to_csv(OUTPUT_DIR / "queue_2026.csv", index=False)
            try:
                from ppr_engine.adp_snapshots import freshness_state
                from ppr_engine.slot_policy import policy_version

                meta = {
                    "board_hash": content_hash(board_out),
                    "queue_hash": content_hash(queue),
                    "n_players": int(len(board_out)),
                    "n_teams": n,
                    "slot": slot_n,
                    "slot_policy_version": policy_version(),
                    "adp_freshness": freshness_state(n),
                    "forecast_identity": INCUMBENT_IDENTITY,
                    "pick_consumes": "board_2026.csv + board_2026.csv.manifest.json",
                }
                (OUTPUT_DIR / "board_2026.meta.json").write_text(json.dumps(meta, indent=2, default=str))
            except Exception:
                pass
            if n == 8:
                for extra_slot, extra_picker in SLOT_QUEUE_PICKER.items():
                    if extra_slot == slot_n:
                        continue
                    extra_profile = profile_for_slot(extra_slot, n)
                    extra_q = recommended_queue(
                        board_n,
                        extra_slot,
                        n_teams=n,
                        weights=_shipped_sim_weights(n) if extra_picker == "engine" else None,
                        profile=extra_profile,
                        picker=extra_picker,
                    )
                    extra_q.to_csv(OUTPUT_DIR / f"queue_2026_slot{extra_slot}.csv", index=False)
                    print(
                        f"  2026 {n}-team slot {extra_slot} {extra_picker} queue "
                        f"{extra_profile.get('name')} ({len(extra_q)} picks)"
                    )
            sleepers = board_out[board_out["sleeper"]].sort_values(["p_model", "adp"], ascending=[False, True])
            sleepers.to_csv(OUTPUT_DIR / "sleepers_2026.csv", index=False)
            late = board_out[board_out["late_unproven"]].sort_values(["p_model", "adp"], ascending=[False, True])
            late.to_csv(OUTPUT_DIR / "late_unproven_2026.csv", index=False)
            primary_board = board_out
            print(
                f"  2026 {n}-team board {len(board_out)} players; P(elite) sleepers {len(sleepers)}; "
                f"late+role unproven {len(late)}; queue slot {slot_n} {profile.get('name')} ({len(queue)} picks)"
            )
        else:
            print(f"  2026 {n}-team board {len(board_out)} players; queue slot {slot_n} {profile.get('name')} ({len(queue)} picks)")
    return primary_board if primary_board is not None else out


def _board_for_league(
    base: pd.DataFrame,
    hist_eligible: pd.DataFrame,
    n_teams: int,
    hist_all: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Re-ADP + DraftScore for a league size. Spec A p_model is unchanged."""
    board = base.copy()
    adp_n = load_or_fetch_adp(n_teams, year=APPLY_SEASON)
    adp26 = adp_n[pd.to_numeric(adp_n["season"], errors="coerce") == APPLY_SEASON].copy()
    if adp26.empty:
        adp26 = adp_n.copy()
    if "position" in adp26.columns:
        adp26["pos"] = adp26["position"].map(lambda p: canon_pos(p) or str(p).upper())
    elif "pos" not in adp26.columns:
        adp26["pos"] = ""
    adp26["name_key"] = adp26["name"].map(norm_name)
    board["name_key"] = board["name"].map(norm_name)
    overlay_cols = ["name_key", "pos", "adp"]
    if "bye" in adp26.columns:
        overlay_cols.append("bye")
    if "team" in adp26.columns:
        overlay_cols.append("team")
    overlay = adp26[overlay_cols].drop_duplicates(["name_key", "pos"], keep="first")
    rename = {"adp": "adp_n"}
    if "bye" in overlay.columns:
        rename["bye"] = "bye_n"
    if "team" in overlay.columns:
        rename["team"] = "team_n"
    overlay = overlay.rename(columns=rename)
    board = board.merge(overlay, on=["name_key", "pos"], how="left")
    if n_teams != LEAGUE_TEAMS:
        scaled = 1.0 + (pd.to_numeric(board["adp"], errors="coerce") - 1.0) * (n_teams / 8.0)
        board["adp"] = board["adp_n"].where(board["adp_n"].notna(), scaled)
    else:
        board["adp"] = board["adp_n"].where(board["adp_n"].notna(), board["adp"])
    if "bye_n" in board.columns:
        board["bye"] = board["bye_n"].where(board["bye_n"].notna(), board.get("bye"))
    if "team_n" in board.columns:
        board["team"] = board["team_n"].where(board["team_n"].notna(), board.get("team"))
    board = board.drop(columns=["name_key", "adp_n", "bye_n", "team_n"], errors="ignore")
    board = attach_draft_profile(board, hist_eligible, n_teams=n_teams, hist_all=hist_all)
    injuries_cur = pd.DataFrame()
    try:
        injuries_cur = load_table("injuries_2026")
    except FileNotFoundError:
        injuries_cur = pd.DataFrame()
    board = apply_live_status(board, injuries_current=injuries_cur, season=APPLY_SEASON)
    unmatched = board.attrs.get("live_unmatched") or []
    if unmatched:
        print(f"  overlay unmatched names: {unmatched}")
    live_s = board["live_status"].fillna("").astype(str) if "live_status" in board.columns else pd.Series("", index=board.index)
    live_hits = board[~live_s.str.lower().isin(["", "nan", "none"])]
    if not live_hits.empty:
        print(
            "  live status: "
            + "; ".join(
                f"{r['name']} {r['live_status']} avail={r['live_availability_mult']:.2f} role={r['live_role_mult']:.2f}"
                for _, r in live_hits.head(12).iterrows()
            )
        )
    try:
        adp_now = load_or_fetch_adp(n_teams, year=APPLY_SEASON)
        snapshot_adp(adp_now, n_teams=n_teams)
    except Exception:
        adp_now = None
    board = attach_adp_movement(board, n_teams=n_teams, current_adp=None)
    board = _attach_visible_flags(board)
    board = attach_live_risk_delta(board)
    board = rescore_with_health(board, n_teams=n_teams, health_col="score_health_factor")
    ppg = pd.to_numeric(board.get("ppg_prior"), errors="coerce")
    hf = pd.to_numeric(board.get("score_health_factor"), errors="coerce").fillna(
        pd.to_numeric(board.get("health_factor"), errors="coerce").fillna(1.0)
    )
    role = pd.to_numeric(board.get("live_role_mult"), errors="coerce").fillna(1.0)
    overlay_on = bool(
        board.get("live_overlay_production", pd.Series(False)).astype(bool).any()
        if "live_overlay_production" in board.columns
        else False
    )
    if overlay_on:
        raise SystemExit(
            "APPLY BLOCKED: injury/depth overlay production is enabled; "
            "empty or unapproved overlay cannot write a pick-eligible board."
        )
    hist_hf = pd.to_numeric(board.get("health_factor"), errors="coerce").fillna(1.0)
    board["exp_ppg"] = ppg.fillna(0) * hist_hf
    _ = hf, role
    return board


def _write_authorized_league_board(board_out: pd.DataFrame, n_teams: int, *, primary: bool) -> None:
    """Write incumbent pick-eligible board + ridge display-only sibling. No FSE score merge."""
    from datetime import datetime, timezone

    health = inspect_data_health(n_teams=n_teams)
    created = datetime.now(timezone.utc)
    promo = {
        "required": False,
        "status": "incumbent_locked",
        "decision_id": None,
        "decision_artifact": None,
        "authorized_by": "config/incumbent_forecast_lock.json",
        "authorized_at_utc": created.isoformat(),
    }
    cols = {"e_ppg": "e_ppg", "e_games": "e_games", "e_points": "e_points"}
    league_path = OUTPUT_DIR / f"board_2026_{n_teams}.csv"
    write_board_with_manifest(
        board_out,
        league_path,
        forecast_identity=INCUMBENT_IDENTITY,
        forecast_identity_status="incumbent",
        pick_eligible=True,
        pick_eligibility_reason="locked_incumbent_and_valid_contract",
        prediction_columns=cols,
        promotion=promo,
        created_at_utc=created,
        as_of_utc=created,
        data_health=health,
        n_teams=n_teams,
        now=created,
    )
    if primary:
        write_board_with_manifest(
            board_out,
            OUTPUT_DIR / "board_2026.csv",
            forecast_identity=INCUMBENT_IDENTITY,
            forecast_identity_status="incumbent",
            pick_eligible=True,
            pick_eligibility_reason="locked_incumbent_and_valid_contract",
            prediction_columns=cols,
            promotion=promo,
            created_at_utc=created,
            as_of_utc=created,
            data_health=health,
            n_teams=n_teams,
            now=created,
        )
    ridge_board = board_out.copy()
    if "ridge_display_e_ppg" in ridge_board.columns:
        ridge_board["e_ppg"] = ridge_board["ridge_display_e_ppg"]
    if "ridge_display_e_points" in ridge_board.columns:
        ridge_board["e_points"] = ridge_board["ridge_display_e_points"]
    ridge_board["production_forecast_identity"] = RIDGE_DISPLAY_IDENTITY
    ridge_path = OUTPUT_DIR / f"board_2026_{n_teams}_ridge_display.csv"
    write_board_with_manifest(
        ridge_board,
        ridge_path,
        forecast_identity=RIDGE_DISPLAY_IDENTITY,
        forecast_identity_status="display_only",
        pick_eligible=False,
        pick_eligibility_reason="ridge_display_only",
        prediction_columns=cols,
        promotion={
            "required": True,
            "status": "not_approved",
            "decision_id": None,
            "decision_artifact": None,
            "authorized_by": None,
            "authorized_at_utc": None,
        },
        created_at_utc=created,
        as_of_utc=created,
        data_health=health,
        n_teams=n_teams,
        now=created,
    )
