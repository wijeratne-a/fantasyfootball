"""Correlation audit, positional tests, breakout blueprint, and trap flags."""

from __future__ import annotations

import json

import pandas as pd

from ppr_engine.blueprint import correlate, fit_blueprints
from ppr_engine.config import (
    ELITE_N,
    MIN_GAMES,
    SEASONS,
    SKILL_POSITIONS,
)
from ppr_engine.ingest import load_table, save_table
from ppr_engine.paths import OUTPUT_DIR, ensure_dirs
from ppr_engine.scoring_spec import assert_locked_scoring


def run_analysis(matrix: pd.DataFrame | None = None) -> dict:
    ensure_dirs()
    assert_locked_scoring(where="analysis")
    df = matrix if matrix is not None else load_table("feature_matrix")
    df = df[df["season"].isin(SEASONS)].copy()
    eligible = df[df["games"] >= MIN_GAMES].copy()

    corr_df = correlate(eligible)
    correlations = corr_df.to_dict(orient="records")
    save_table("correlation_table", corr_df)

    positional = {
        "QB": _qb_dive(eligible),
        "RB": _rb_dive(eligible),
        "WR": _wr_dive(eligible),
        "TE": _te_dive(eligible),
    }
    blueprints = fit_blueprints(eligible, corr_df)
    traps = _traps(eligible, corr_df)
    winners = _league_winners(df)
    sample_counts = _sample_counts(df)

    payload = {
        "sample_counts": sample_counts,
        "correlations": correlations,
        "positional": positional,
        "blueprints": blueprints,
        "traps": traps,
        "league_winners": winners,
    }
    path = OUTPUT_DIR / "analysis.json"
    path.write_text(json.dumps(payload, indent=2, default=str))
    print(f"  wrote {path}")
    return payload


def _sample_counts(df: pd.DataFrame) -> dict:
    out = {"seasons": SEASONS, "min_games": MIN_GAMES, "elite_n": ELITE_N, "by_pos": {}}
    for pos in SKILL_POSITIONS:
        g = df[df["pos"] == pos]
        elig = g[g["games"] >= MIN_GAMES]
        out["by_pos"][pos] = {
            "player_seasons": int(len(g)),
            "eligible": int(len(elig)),
            "elite": int(elig["elite"].sum()),
            "league_winners": int(g["league_winner"].sum()),
            "adp_matched": int(g["adp"].notna().sum()),
        }
    return out


def _rate(mask_num: pd.Series, mask_den: pd.Series) -> dict:
    n = int(mask_den.sum())
    k = int((mask_num & mask_den).sum())
    return {"k": k, "n": n, "rate": None if n == 0 else round(k / n, 3)}


def _qb_dive(df: pd.DataFrame) -> dict:
    q = df[df["pos"] == "QB"].copy()
    elite = q["elite"]
    rush400 = q.get("rushing_qb_400", pd.Series(False, index=q.index)).fillna(False).astype(bool)
    if "prev_rush_yards" in q.columns:
        prev400 = q["prev_rush_yards"].fillna(0) >= 400
    else:
        prev400 = pd.Series(False, index=q.index)
    att = pd.to_numeric(q.get("sum_passing_attempts"), errors="coerce")
    high_att = att >= att.median() if att.notna().any() else pd.Series(False, index=q.index)
    return {
        "elite_given_400_rush": _rate(elite, rush400),
        "elite_given_not_400_rush": _rate(elite, ~rush400),
        "elite_given_prev_400_rush": _rate(elite, prev400),
        "elite_given_high_pass_attempts": _rate(elite, high_att),
        "elite_given_new_oc": _rate(elite, q.get("new_oc", pd.Series(False, index=q.index)).fillna(False).astype(bool)),
        "elite_given_ol_upgrade": _rate(elite, q.get("ol_upgrade_proxy", pd.Series(False, index=q.index)).fillna(False).astype(bool)),
        "elite_given_new_hc": _rate(elite, q.get("new_hc", pd.Series(False, index=q.index)).fillna(False).astype(bool)),
        "median_rush_yards_elite": _median(q.loc[elite, "rush_yards"]),
        "median_rush_yards_rest": _median(q.loc[~elite, "rush_yards"]),
        "median_pass_attempts_elite": _median(q.loc[elite, "sum_passing_attempts"]),
        "median_pass_attempts_rest": _median(q.loc[~elite, "sum_passing_attempts"]),
        "median_sack_rate_elite": _median(q.loc[elite, "sack_rate"]),
        "median_sack_rate_rest": _median(q.loc[~elite, "sack_rate"]),
        "note": (
            "Rushing floor vs passing volume: compare elite rates. OL upgrade is sack-rate YoY, "
            "not PFF pass-block win rate. New OC is only populated if the coaches file includes OC."
        ),
    }


def _rb_dive(df: pd.DataFrame) -> dict:
    r = df[df["pos"] == "RB"].copy()
    elite = r["elite"]
    rec = pd.to_numeric(r.get("sum_receptions"), errors="coerce")
    rec_hi = rec >= rec.median() if rec.notna().any() else pd.Series(False, index=r.index)
    i5 = pd.to_numeric(r.get("inside5_carry_share"), errors="coerce")
    i5_hi = i5 >= i5.median() if i5.notna().any() else pd.Series(False, index=r.index)
    vac = pd.to_numeric(r.get("vacated_touch_share"), errors="coerce").fillna(0) >= 0.15
    return {
        "elite_given_high_receptions": _rate(elite, rec_hi),
        "elite_given_low_receptions": _rate(elite, ~rec_hi),
        "elite_given_high_inside5_share": _rate(elite, i5_hi),
        "elite_given_low_inside5_share": _rate(elite, ~i5_hi),
        "elite_given_vacated_backfield": _rate(elite, vac),
        "elite_given_new_hc": _rate(elite, r.get("new_hc", pd.Series(False, index=r.index)).fillna(False).astype(bool)),
        "elite_given_ol_upgrade": _rate(elite, r.get("ol_upgrade_proxy", pd.Series(False, index=r.index)).fillna(False).astype(bool)),
        "median_receptions_elite": _median(r.loc[elite, "sum_receptions"]),
        "median_receptions_rest": _median(r.loc[~elite, "sum_receptions"]),
        "median_inside5_share_elite": _median(r.loc[elite, "inside5_carry_share"]),
        "median_inside5_share_rest": _median(r.loc[~elite, "inside5_carry_share"]),
        "median_backfield_share_elite": _median(r.loc[elite, "backfield_touch_share"]),
        "median_backfield_share_rest": _median(r.loc[~elite, "backfield_touch_share"]),
        "note": "Both pass-catching and goal-line separate elites; committees and vacated backfields are the draft-weekend filters.",
    }


def _wr_dive(df: pd.DataFrame) -> dict:
    w = df[df["pos"] == "WR"].copy()
    elite = w["elite"]
    y23 = w.get("year_2_or_3", pd.Series(False, index=w.index)).fillna(False).astype(bool)
    vac = pd.to_numeric(w.get("vacated_target_share"), errors="coerce").fillna(0) >= 0.15
    new_team = False
    if "team" in w.columns:
        w = w.sort_values(["player_id", "season"])
        w["prev_team"] = w.groupby("player_id")["team"].shift(1)
        new_team = w["prev_team"].notna() & (w["team"] != w["prev_team"])
    ts = pd.to_numeric(w.get("target_share"), errors="coerce")
    return {
        "elite_given_year_2_or_3": _rate(elite, y23),
        "elite_given_not_year_2_or_3": _rate(elite, ~y23),
        "elite_given_vacated_wr_targets": _rate(elite, vac),
        "elite_given_new_team": _rate(elite, pd.Series(new_team, index=w.index)),
        "elite_target_share_ge_20": _rate(elite, ts >= 0.20),
        "elite_target_share_ge_25": _rate(elite, ts >= 0.25),
        "median_target_share_elite": _median(w.loc[elite, "target_share"]),
        "median_target_share_rest": _median(w.loc[~elite, "target_share"]),
        "median_air_yards_share_elite": _median(w.loc[elite, "air_yards_share"]),
        "median_air_yards_share_rest": _median(w.loc[~elite, "air_yards_share"]),
        "median_yprr_elite": _median(w.loc[elite, "yprr"]),
        "median_yprr_rest": _median(w.loc[~elite, "yprr"]),
        "note": "Year-2/3 breakouts vs veteran team changes vs vacated WR1 target share. Slot vs perimeter is not in public PBP; air-yards share is the depth proxy.",
    }


def _te_dive(df: pd.DataFrame) -> dict:
    t = df[df["pos"] == "TE"].copy()
    elite = t["elite"]
    rp = pd.to_numeric(t.get("route_participation"), errors="coerce")
    ts = pd.to_numeric(t.get("target_share"), errors="coerce")
    rp70 = rp >= 0.70
    ts18 = ts >= 0.18
    both = rp70 & ts18
    qb_up = t.get("qb_upgrade_proxy", pd.Series(False, index=t.index)).fillna(False).astype(bool)
    thin = t.get("thin_wr_room", pd.Series(False, index=t.index)).fillna(False).astype(bool)
    return {
        "elite_given_route_ge_70": _rate(elite, rp70),
        "elite_given_target_share_ge_18": _rate(elite, ts18),
        "elite_given_both_thresholds": _rate(elite, both),
        "elite_missing_both_thresholds": _rate(elite, ~both),
        "share_of_elites_hitting_both": _rate(both, elite),
        "elite_given_qb_upgrade": _rate(elite, qb_up),
        "elite_given_thin_wr_room": _rate(elite, thin),
        "median_route_participation_elite": _median(t.loc[elite, "route_participation"]),
        "median_route_participation_rest": _median(t.loc[~elite, "route_participation"]),
        "median_target_share_elite": _median(t.loc[elite, "target_share"]),
        "median_target_share_rest": _median(t.loc[~elite, "target_share"]),
        "note": (
            "Tests the 70% route-participation / 18% target-share TE1 rule against 2021–2025. "
            "Route participation is offense snap % (proxy), not charted routes."
        ),
    }


def _traps(df: pd.DataFrame, corr: pd.DataFrame) -> list[dict]:
    traps = []
    # 1. High FPOE last year (luck) among high-ADP non-elites.
    if "prev_fpoe" in df.columns and "adp" in df.columns:
        for pos in SKILL_POSITIONS:
            sub = df[(df["pos"] == pos) & df["adp"].notna() & (df["adp"] <= 60)]
            if sub.empty:
                continue
            lucky = sub[pd.to_numeric(sub["prev_fpoe"], errors="coerce") > sub["prev_fpoe"].median()]
            miss = lucky[~lucky["elite"]]
            traps.append(
                {
                    "flag": "high_prior_fpoe_early_adp",
                    "pos": pos,
                    "label": "Early ADP + high prior FPOE (touchdown/efficiency luck)",
                    "miss_rate": None if lucky.empty else round(len(miss) / len(lucky), 3),
                    "n": int(len(lucky)),
                }
            )
    # 2. Easy prior DVP without volume.
    if "prev_sos_dvp_ppg" in df.columns:
        for pos in ("RB", "WR"):
            sub = df[df["pos"] == pos]
            easy = pd.to_numeric(sub["prev_sos_dvp_ppg"], errors="coerce") >= pd.to_numeric(
                sub["prev_sos_dvp_ppg"], errors="coerce"
            ).quantile(0.75)
            low_vol = pd.to_numeric(sub.get("prev_target_share"), errors="coerce").fillna(0) < 0.12
            combo = sub[easy & low_vol]
            traps.append(
                {
                    "flag": "easy_schedule_no_volume",
                    "pos": pos,
                    "label": "Easy prior-year DVP without a real target share",
                    "elite_rate": None if combo.empty else round(float(combo["elite"].mean()), 3),
                    "n": int(len(combo)),
                }
            )
    # 3. Ambiguous backfields: RB without 50%+ backfield share on a below-average offense.
    rb = df[df["pos"] == "RB"]
    if "backfield_touch_share" in rb.columns:
        amb = rb[
            pd.to_numeric(rb["backfield_touch_share"], errors="coerce").fillna(0) < 0.50
        ]
        traps.append(
            {
                "flag": "ambiguous_backfield",
                "pos": "RB",
                "label": "Backfield touch share under 50% (committee)",
                "elite_rate": None if amb.empty else round(float(amb["elite"].mean()), 3),
                "n": int(len(amb)),
            }
        )
    # 4. Environment features that look predictive in ADP but not in elite finish.
    env = corr[corr["family"] == "environment"]
    for _, row in env.iterrows():
        if row["score_0_10"] is not None and row["score_0_10"] < 3:
            traps.append(
                {
                    "flag": "noise_environment",
                    "pos": row["pos"],
                    "label": f"{row['label']} scores only {row['score_0_10']}/10 vs elite finish",
                    "score": row["score_0_10"],
                    "r": row["r_elite"],
                }
            )
    return traps


def _league_winners(df: pd.DataFrame) -> list[dict]:
    w = df[df["league_winner"]].copy()
    cols = [
        c
        for c in [
            "season",
            "player_name",
            "pos",
            "team",
            "adp",
            "ppg",
            "ppr_pts",
            "pos_rank_ppg",
            "games",
            "target_share",
            "vacated_target_share",
            "vacated_touch_share",
            "new_hc",
            "new_qb",
            "year_2_or_3",
        ]
        if c in w.columns
    ]
    w = w.sort_values(["season", "pos", "ppg"], ascending=[True, True, False])
    return w[cols].fillna("").to_dict(orient="records")


def _median(s: pd.Series):
    v = pd.to_numeric(s, errors="coerce")
    if v.dropna().empty:
        return None
    return round(float(v.median()), 4)
