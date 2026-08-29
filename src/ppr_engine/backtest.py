"""Walk-forward backtest of the published blueprint on 2011–2025."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ppr_engine.blueprint import (
    HONESTY_FEATURES,
    correlate,
    eval_rules,
    fit_blueprints,
    r_to_score,
    safe_pointbiserial,
)
from ppr_engine.config import (
    BACKTEST_SEASONS,
    ELITE_N,
    ERA_SINGLE_HIGH,
    ERA_TWO_HIGH,
    LEAGUE_WINNER_ADP,
    MIN_GAMES,
    SEASONS,
    SHORT_SAMPLE_GAMES,
    SKILL_POSITIONS,
    SLEEPER_P_ELITE,
)
from ppr_engine.context_features import attach_context
from ppr_engine.features import attach_next_man
from ppr_engine.ingest import load_table
from ppr_engine.model import fit_p_elite, predict_p_elite
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.scoring_spec import assert_locked_scoring

HOLDOUT_YEARS = list(BACKTEST_SEASONS)
# "Clearly above" ADP: engine 5/5 precision must beat the ADP top-N rate.
ADP_MARGIN = 0.0


def run_backtest(matrix: pd.DataFrame | None = None) -> dict:
    """Fit on [2022, T−1], score year T with T−1 features + T ADP, label with T elite."""
    ensure_dirs()
    assert_locked_scoring(where="backtest")
    df = matrix if matrix is not None else load_table("feature_matrix")
    df = df[df["season"].isin(SEASONS)].copy()
    if "next_man_target" not in df.columns or "short_sample" not in df.columns:
        df = attach_next_man(df)
    if "role_floor" not in df.columns:
        df = attach_context(df)
    if df.empty:
        raise FileNotFoundError(
            "feature_matrix has no 2022–2025 rows. Run `uv run ppr-engine ingest` then analyze."
        )

    pred_rows: list[dict] = []
    folds: list[dict] = []
    honesty_rows: list[dict] = []

    for holdout_year in HOLDOUT_YEARS:
        train_seasons = [s for s in SEASONS if s < holdout_year]
        train = df[(df["season"].isin(train_seasons)) & (df["games"] >= MIN_GAMES)].copy()
        holdout = df[(df["season"] == holdout_year) & (df["games"] >= MIN_GAMES)].copy()
        if train.empty or holdout.empty:
            print(f"  skip {holdout_year}: train={len(train)} holdout={len(holdout)}")
            continue
        min_n = 12 if len(train_seasons) == 1 else 20
        corr = correlate(train)
        blueprints = fit_blueprints(train, corr, min_n=min_n)
        models_a = fit_p_elite(train, spec="A")
        models_era = fit_p_elite(train, spec="ERA")
        holdout = holdout.copy()
        holdout["p_elite_a"] = predict_p_elite(holdout, models_a, apply_short_penalty=True)
        holdout["p_elite_era"] = predict_p_elite(holdout, models_era, apply_short_penalty=True)
        holdout["p_elite"] = holdout["p_elite_era"]

        fold_preds: list[dict] = []
        for _, row in holdout.iterrows():
            pos = str(row.get("pos") or "")
            if pos not in blueprints:
                continue
            rules = blueprints[pos]["rules"]
            hits, detail = eval_rules(row, rules, fallback_contemporaneous=False)
            n_rules = len(rules)
            adp_val = pd.to_numeric(pd.Series([row.get("adp")]), errors="coerce").iloc[0]
            late = bool(pd.isna(adp_val) or float(adp_val) > LEAGUE_WINNER_ADP)
            elite = bool(row.get("elite"))
            full = n_rules > 0 and hits == n_rules
            near = n_rules > 0 and hits >= max(1, n_rules - 1)
            p_el = _num(row.get("p_elite"))
            short = bool(row.get("short_sample"))
            sleeper = late and (not short) and p_el is not None and p_el >= SLEEPER_P_ELITE
            fold_preds.append(
                {
                    "season": int(holdout_year),
                    "player_id": row.get("player_id"),
                    "player_name": row.get("player_name"),
                    "pos": pos,
                    "team": row.get("team"),
                    "adp": None if pd.isna(adp_val) else float(adp_val),
                    "ppg": _num(row.get("ppg")),
                    "games": _num(row.get("games")),
                    "prev_games": _num(row.get("prev_games")),
                    "short_sample": short,
                    "elite": elite,
                    "league_winner": bool(row.get("league_winner")),
                    "blueprint_hits": hits,
                    "blueprint_n": n_rules,
                    "blueprint_score": hits / n_rules if n_rules else 0.0,
                    "p_elite": p_el,
                    "p_elite_a": _num(row.get("p_elite_a")),
                    "p_elite_era": _num(row.get("p_elite_era")),
                    "flag_5_of_5": full,
                    "flag_ge_4_of_5": near,
                    "late_round": late,
                    "late_unproven": late and near and not sleeper,
                    "sleeper": sleeper,
                    "next_man_target": _num(row.get("next_man_target")),
                    "next_man_touch": _num(row.get("next_man_touch")),
                    "rule_detail": "; ".join(detail),
                    "train_seasons": ",".join(str(s) for s in train_seasons),
                }
            )
        pred_rows.extend(fold_preds)
        pred_df = pd.DataFrame(fold_preds)
        fold_metrics = _metrics_block(pred_df, holdout_year)
        folds.append(
            {
                "holdout_year": holdout_year,
                "train_seasons": train_seasons,
                "min_n": min_n,
                "n_train_eligible": int(len(train)),
                "n_holdout_eligible": int(len(holdout)),
                "rules": {pos: blueprints[pos]["rules"] for pos in SKILL_POSITIONS},
                "metrics": fold_metrics,
            }
        )
        honesty_rows.extend(_honesty_fold(train, holdout, holdout_year, corr))

    preds = pd.DataFrame(pred_rows)
    pooled = _metrics_block(preds, f"pooled_{BACKTEST_SEASONS[0]}_{BACKTEST_SEASONS[-1]}")
    if not preds.empty:
        yr = pd.to_numeric(preds["season"], errors="coerce")
        lo_s, hi_s = ERA_SINGLE_HIGH
        lo_t, hi_t = ERA_TWO_HIGH
        pooled["era_single_high"] = _metrics_for_slice(preds[yr.between(lo_s, hi_s)])
        pooled["era_two_high"] = _metrics_for_slice(preds[yr.between(lo_t, hi_t)])
        pooled["era_mixed"] = _metrics_for_slice(preds[~yr.between(lo_s, hi_s) & ~yr.between(lo_t, hi_t)])
    verdict = _verdict(pooled)
    payload = {
        "window": BACKTEST_SEASONS,
        "holdout_years": HOLDOUT_YEARS,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "method": (
            f"Walk-forward over {BACKTEST_SEASONS[0]}–{BACKTEST_SEASONS[-1]} ({len(BACKTEST_SEASONS)} outcome years). "
            "Train on every earlier season in the 2010–2025 matrix; score year T with T-1 features only. "
            "Spec ERA z-scores volume within season×position (16 vs 17 games, passing boom) and adds "
            "lagged league single-high rate (NGS coverage 2016+; calendar prior before that) plus "
            "scheme×role interactions (deep WR vs single-high, receiving RB / rushing QB vs two-high). "
            "Spec A is role + next-man without era adjustment. Elite = top-12 QB/TE or top-24 RB/WR by PPG, min 8 games."
        ),
        "folds": folds,
        "pooled": pooled,
        "feature_honesty": honesty_rows,
        "verdict": verdict,
    }

    json_path = OUTPUT_DIR / "backtest.json"
    json_path.write_text(json.dumps(payload, indent=2, default=str))
    csv_path = OUTPUT_DIR / "backtest_predictions.csv"
    preds.to_csv(csv_path, index=False)
    write_volume_05(payload, preds)
    print(f"  wrote {json_path}")
    print(f"  wrote {csv_path}")
    print(f"  verdict: {verdict['label']} — {verdict['reason']}")
    return payload


def _num(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(x) else x


def _prf(flagged: pd.Series, elite: pd.Series) -> dict:
    flagged = flagged.fillna(False).astype(bool)
    elite = elite.fillna(False).astype(bool)
    n_flag = int(flagged.sum())
    n_elite = int(elite.sum())
    tp = int((flagged & elite).sum())
    return {
        "n_flagged": n_flag,
        "n_elite": n_elite,
        "tp": tp,
        "precision": None if n_flag == 0 else round(tp / n_flag, 4),
        "recall": None if n_elite == 0 else round(tp / n_elite, 4),
    }


def _adp_baseline(sub: pd.DataFrame) -> dict:
    """ADP top-12 (QB/TE) or top-24 (RB/WR) among players with a published ADP.

    Top-N is taken *within each season* so a pooled 2023–2025 slice is the
    union of each year's board, not the 72 cheapest names across all years.
    """
    if sub.empty:
        return _prf(pd.Series(dtype=bool), pd.Series(dtype=bool))
    flagged = pd.Series(False, index=sub.index)
    seasons = sub["season"].dropna().unique() if "season" in sub.columns else [None]
    for season in seasons:
        year = sub if season is None else sub[sub["season"] == season]
        for pos in SKILL_POSITIONS:
            pos_sub = year[year["pos"] == pos]
            has_adp = pos_sub[pos_sub["adp"].notna()].sort_values("adp", ascending=True)
            top = has_adp.head(ELITE_N[pos])
            flagged.loc[top.index] = True
    return _prf(flagged, sub["elite"])


def _sleeper_metrics(sub: pd.DataFrame, col: str = "sleeper") -> dict:
    if sub.empty or col not in sub.columns:
        return {"n_flagged": 0, "n_elite": 0, "tp": 0, "precision": None, "recall": None, "traps": 0}
    m = _prf(sub[col], sub["elite"])
    m["traps"] = int(sub[col].fillna(False).astype(bool).sum()) - m["tp"]
    return m


def _rank_top_n(sub: pd.DataFrame, col: str, *, ascending: bool) -> dict:
    """Per-season, per-position top ELITE_N by `col` (ADP low, P(elite) high)."""
    if sub.empty or col not in sub.columns:
        return _prf(pd.Series(dtype=bool), pd.Series(dtype=bool))
    flagged = pd.Series(False, index=sub.index)
    seasons = sub["season"].dropna().unique() if "season" in sub.columns else [None]
    for season in seasons:
        year = sub if season is None else sub[sub["season"] == season]
        for pos in SKILL_POSITIONS:
            pos_sub = year[year["pos"] == pos]
            ranked = pos_sub[pos_sub[col].notna()].sort_values(col, ascending=ascending)
            top = ranked.head(ELITE_N[pos])
            flagged.loc[top.index] = True
    return _prf(flagged, sub["elite"])


def _p_elite_matched_k(sub: pd.DataFrame, col: str = "p_elite") -> dict:
    """Same count of flags as 5/5, but take the highest P(elite) names."""
    if sub.empty or col not in sub.columns:
        return _prf(pd.Series(dtype=bool), pd.Series(dtype=bool))
    flagged = pd.Series(False, index=sub.index)
    seasons = sub["season"].dropna().unique() if "season" in sub.columns else [None]
    for season in seasons:
        year = sub if season is None else sub[sub["season"] == season]
        for pos in SKILL_POSITIONS:
            pos_sub = year[year["pos"] == pos]
            k = int(pos_sub["flag_5_of_5"].fillna(False).sum()) if "flag_5_of_5" in pos_sub.columns else 0
            top = pos_sub[pos_sub[col].notna()].sort_values(col, ascending=False).head(k)
            flagged.loc[top.index] = True
    return _prf(flagged, sub["elite"])


def _brier(sub: pd.DataFrame, col: str) -> float | None:
    if sub.empty or col not in sub.columns:
        return None
    p = pd.to_numeric(sub[col], errors="coerce")
    y = sub["elite"].fillna(False).astype(float)
    d = pd.DataFrame({"p": p, "y": y}).dropna()
    if d.empty:
        return None
    return round(float(((d["p"] - d["y"]) ** 2).mean()), 4)


def _log_loss(sub: pd.DataFrame, col: str) -> float | None:
    if sub.empty or col not in sub.columns:
        return None
    p = pd.to_numeric(sub[col], errors="coerce")
    y = sub["elite"].fillna(False).astype(float)
    d = pd.DataFrame({"p": p, "y": y}).dropna()
    if d.empty:
        return None
    pclip = d["p"].clip(1e-6, 1 - 1e-6)
    ll = -(d["y"] * np.log(pclip) + (1 - d["y"]) * np.log(1 - pclip)).mean()
    return round(float(ll), 4)


def _metrics_for_slice(sub: pd.DataFrame) -> dict:
    empty = _prf(pd.Series(dtype=bool), pd.Series(dtype=bool))
    if sub.empty:
        return {
            "n": 0,
            "n_elite": 0,
            "flag_5_of_5": empty,
            "flag_ge_4_of_5": empty,
            "adp_top_n": empty,
            "p_elite_top_n": empty,
            "p_elite_a_top_n": empty,
            "p_elite_matched_k": empty,
            "p_elite_a_matched_k": empty,
            "sleeper": _sleeper_metrics(sub),
            "late_unproven": _sleeper_metrics(sub, "late_unproven"),
            "brier_p_elite": None,
            "brier_p_elite_a": None,
            "brier_5_of_5": None,
            "brier_adp": None,
            "log_loss_p_elite": None,
        }
    adp_flag = _adp_flag(sub)
    return {
        "n": int(len(sub)),
        "n_elite": int(sub["elite"].sum()),
        "flag_5_of_5": _prf(sub["flag_5_of_5"], sub["elite"]),
        "flag_ge_4_of_5": _prf(sub["flag_ge_4_of_5"], sub["elite"]),
        "adp_top_n": _prf(adp_flag, sub["elite"]),
        "p_elite_top_n": _rank_top_n(sub, "p_elite", ascending=False),
        "p_elite_a_top_n": _rank_top_n(sub, "p_elite_a", ascending=False) if "p_elite_a" in sub.columns else _rank_top_n(sub, "p_elite", ascending=False),
        "p_elite_matched_k": _p_elite_matched_k(sub, "p_elite"),
        "p_elite_a_matched_k": _p_elite_matched_k(sub, "p_elite_a") if "p_elite_a" in sub.columns else empty,
        "sleeper": _sleeper_metrics(sub),
        "late_unproven": _sleeper_metrics(sub, "late_unproven"),
        "brier_p_elite": _brier(sub, "p_elite"),
        "brier_p_elite_a": _brier(sub, "p_elite_a") if "p_elite_a" in sub.columns else None,
        "brier_5_of_5": _brier(sub.assign(_hard=sub["flag_5_of_5"].astype(float)), "_hard"),
        "brier_adp": _brier(sub.assign(_hard=adp_flag.astype(float)), "_hard"),
        "log_loss_p_elite": _log_loss(sub, "p_elite"),
    }


def _adp_flag(sub: pd.DataFrame) -> pd.Series:
    flagged = pd.Series(False, index=sub.index)
    if sub.empty or "adp" not in sub.columns:
        return flagged
    seasons = sub["season"].dropna().unique() if "season" in sub.columns else [None]
    for season in seasons:
        year = sub if season is None else sub[sub["season"] == season]
        for pos in SKILL_POSITIONS:
            pos_sub = year[year["pos"] == pos]
            has_adp = pos_sub[pos_sub["adp"].notna()].sort_values("adp", ascending=True)
            flagged.loc[has_adp.head(ELITE_N[pos]).index] = True
    return flagged


def _metrics_block(pred_df: pd.DataFrame, label) -> dict:
    out = {"label": label, "overall": _metrics_for_slice(pred_df), "by_pos": {}}
    if pred_df.empty:
        for pos in SKILL_POSITIONS:
            out["by_pos"][pos] = _metrics_for_slice(pred_df)
        return out
    for pos in SKILL_POSITIONS:
        out["by_pos"][pos] = _metrics_for_slice(pred_df[pred_df["pos"] == pos])
    return out


def _honesty_fold(train: pd.DataFrame, holdout: pd.DataFrame, year: int, train_corr: pd.DataFrame) -> list[dict]:
    rows = []
    for pos, feats in HONESTY_FEATURES.items():
        tr = train[train["pos"] == pos]
        ho = holdout[holdout["pos"] == pos]
        for col, label in feats:
            if col not in ho.columns:
                continue
            r_in, p_in, n_in = safe_pointbiserial(tr[col], tr["elite"].astype(int)) if col in tr.columns else (np.nan, np.nan, 0)
            r_out, p_out, n_out = safe_pointbiserial(ho[col], ho["elite"].astype(int))
            in_score = r_to_score(r_in) if not np.isnan(r_in) else 0.0
            overfit = bool(in_score >= 8.0 and (np.isnan(r_out) or abs(r_out) < 0.05))
            in_row = train_corr[(train_corr["pos"] == pos) & (train_corr["feature"] == col)]
            published_score = None if in_row.empty else float(in_row.iloc[0]["score_0_10"])
            rows.append(
                {
                    "holdout_year": year,
                    "pos": pos,
                    "feature": col,
                    "label": label,
                    "r_train": None if np.isnan(r_in) else round(float(r_in), 4),
                    "score_train": round(in_score, 1),
                    "score_published_in_fold": published_score,
                    "n_train": n_in,
                    "r_holdout": None if np.isnan(r_out) else round(float(r_out), 4),
                    "p_holdout": None if np.isnan(p_out) else round(float(p_out), 4),
                    "n_holdout": n_out,
                    "overfit": overfit,
                }
            )
    return rows


def _verdict(pooled: dict) -> dict:
    o = pooled["overall"]
    five = o["flag_5_of_5"]
    pe = o.get("p_elite_top_n") or {}
    pe_a = o.get("p_elite_a_top_n") or {}
    matched = o.get("p_elite_matched_k") or {}
    adp = o["adp_top_n"]
    p_five = five.get("precision")
    p_pe = pe.get("precision")
    p_pe_a = pe_a.get("precision")
    p_match = matched.get("precision")
    p_match_a = (o.get("p_elite_a_matched_k") or {}).get("precision")
    p_adp = adp.get("precision")
    n_flag = five.get("n_flagged") or 0
    brier_pe = o.get("brier_p_elite")
    brier_a = o.get("brier_p_elite_a")
    brier_five = o.get("brier_5_of_5")
    ranking_beats_adp = p_pe is not None and p_adp is not None and p_pe > p_adp + ADP_MARGIN
    same_k_beats_five = p_match is not None and p_five is not None and p_match > p_five
    better_probs = (
        brier_pe is not None and brier_five is not None and brier_pe < brier_five
    )
    era_beats_a = (
        (brier_pe is not None and brier_a is not None and brier_pe < brier_a)
        or (p_match is not None and p_match_a is not None and p_match > p_match_a)
    )
    qb = (pooled.get("by_pos") or {}).get("QB") or {}
    wr = (pooled.get("by_pos") or {}).get("WR") or {}
    qb_top_e = (qb.get("p_elite_top_n") or {}).get("precision")
    qb_top_a = (qb.get("p_elite_a_top_n") or {}).get("precision")
    qb_brier_e = qb.get("brier_p_elite")
    qb_brier_a = qb.get("brier_p_elite_a")
    wr_top_e = (wr.get("p_elite_top_n") or {}).get("precision")
    wr_top_a = (wr.get("p_elite_a_top_n") or {}).get("precision")
    qb_better = (
        (qb_brier_e is not None and qb_brier_a is not None and qb_brier_e < qb_brier_a)
        and (qb_top_e is not None and qb_top_a is not None and qb_top_e > qb_top_a)
    )
    wr_better = wr_top_e is not None and wr_top_a is not None and wr_top_e > wr_top_a
    improved = bool(ranking_beats_adp or same_k_beats_five or better_probs)
    checklist_ok = p_five is not None and n_flag >= 5 and p_five > (p_adp or 0) + ADP_MARGIN
    winning_spec = "ERA" if era_beats_a else "A"
    bits = [
        f"P(elite) ERA top-N {None if p_pe is None else f'{p_pe:.1%}'} vs role-only A {None if p_pe_a is None else f'{p_pe_a:.1%}'} vs ADP {None if p_adp is None else f'{p_adp:.1%}'}",
        f"same-K ERA {None if p_match is None else f'{p_match:.1%}'} vs A {None if p_match_a is None else f'{p_match_a:.1%}'}",
        f"Brier ERA {brier_pe} vs A {brier_a} vs 5/5 {brier_five} (lower is better)",
        f"QB top-N ERA {None if qb_top_e is None else f'{qb_top_e:.1%}'} vs A {None if qb_top_a is None else f'{qb_top_a:.1%}'} Brier ERA {qb_brier_e} vs A {qb_brier_a}",
        f"WR top-N ERA {None if wr_top_e is None else f'{wr_top_e:.1%}'} vs A {None if wr_top_a is None else f'{wr_top_a:.1%}'}",
        f"winning spec {winning_spec}",
    ]
    if improved and (ranking_beats_adp or checklist_ok):
        label = "VALIDATED — IMPROVED"
        reason = "The P(elite) + next-man + short-sample fixes beat the old checklist and/or ADP. " + "; ".join(bits) + "."
        validated = True
    elif checklist_ok:
        label = "VALIDATED"
        reason = "5/5 still beats ADP; the new score did not clearly improve the ranking. " + "; ".join(bits) + "."
        validated = True
    else:
        label = "NOT VALIDATED"
        reason = "Neither 5/5 nor P(elite) top-N clearly beat ADP. " + "; ".join(bits) + "."
        validated = False
    return {
        "validated": validated,
        "improved": improved,
        "label": label,
        "reason": reason,
        "engine_precision_5_of_5": p_five,
        "p_elite_top_n_precision": p_pe,
        "p_elite_matched_k_precision": p_match,
        "adp_precision": p_adp,
        "brier_p_elite": brier_pe,
        "brier_p_elite_a": brier_a,
        "brier_5_of_5": brier_five,
        "n_flagged_5_of_5": n_flag,
        "era_beats_a": bool(era_beats_a),
        "qb_better": bool(qb_better),
        "wr_better": bool(wr_better),
        "winning_spec": winning_spec,
    }


def _fmt_prf(m: dict) -> str:
    p = m.get("precision")
    r = m.get("recall")
    ps = "—" if p is None else f"{p:.1%}"
    rs = "—" if r is None else f"{r:.1%}"
    return f"{ps} prec / {rs} rec ({m.get('tp', 0)}/{m.get('n_flagged', 0)} flags, {m.get('n_elite', 0)} elites)"


def write_volume_05(payload: dict, preds: pd.DataFrame) -> None:
    ensure_dirs()
    v = payload["verdict"]
    pooled = payload["pooled"]
    o = pooled["overall"]
    lines = [
        "# Volume 5 — Fifteen-year walk-forward backtest",
        "",
        f"*Generated {payload['generated_utc']} · window {BACKTEST_SEASONS[0]}–{BACKTEST_SEASONS[-1]} · holdouts {', '.join(str(y) for y in HOLDOUT_YEARS)}*",
        "",
        f"## Verdict: **{v['label']}**",
        "",
        v["reason"],
        "",
        f"Walk-forward on {BACKTEST_SEASONS[0]}–{BACKTEST_SEASONS[-1]}: spec ERA (within-season volume z-scores + "
        f"lagged league single-high rate + scheme×role) vs spec A vs ADP. "
        f"Single-high calendar era {ERA_SINGLE_HIGH[0]}–{ERA_SINGLE_HIGH[1]}; two-high {ERA_TWO_HIGH[0]}–{ERA_TWO_HIGH[1]}.",
        "",
        "## Did the upgrades improve accuracy?",
        "",
        f"- Improved vs old checklist: **{'yes' if v.get('improved') else 'no'}**",
        f"- Spec ERA beats role-only A (Brier and/or same-K): **{'yes' if v.get('era_beats_a') else 'no'}** — ship spec `{v.get('winning_spec', 'A')}`",
        f"- QB improved (top-N and Brier): **{'yes' if v.get('qb_better') else 'no'}**",
        f"- WR ranking improved: **{'yes' if v.get('wr_better') else 'no'}**",
        f"- Brier (lower better): ERA `{pooled['overall'].get('brier_p_elite')}` vs A `{pooled['overall'].get('brier_p_elite_a')}` vs 5/5 `{pooled['overall'].get('brier_5_of_5')}` vs ADP `{pooled['overall'].get('brier_adp')}`",
        f"- Same-K precision: ERA `{_fmt_prf(o.get('p_elite_matched_k') or {})}` vs A `{_fmt_prf(o.get('p_elite_a_matched_k') or {})}`",
        f"- Log-loss P(elite): `{pooled['overall'].get('log_loss_p_elite')}`",
        "",
        "## Method",
        "",
        payload["method"],
        "",
        "- **5/5** means every fitted rule hit (or all N rules if the fold fit fewer than 5).",
        "- **P(elite) top-N** takes the same count as ADP (top-12 QB/TE, top-24 RB/WR) by model probability.",
        "- **P(elite) @ 5/5 count** takes as many names as the checklist flagged, but the highest P(elite).",
        "- **ADP baseline** is the published 8-team PPR ADP top-12 (QB/TE) or top-24 (RB/WR) that year.",
        f"- **Sleeper** is now ADP > {LEAGUE_WINNER_ADP}, P(elite) ≥ {SLEEPER_P_ELITE}, and prior games ≥ {SHORT_SAMPLE_GAMES}.",
        f"- **Late unproven** is the old stamp (ADP > {LEAGUE_WINNER_ADP} and ≥4/5) that did not clear the new sleeper bar.",
        "- Scoring uses year T−1 features only. Same-season target share is not allowed.",
        "",
        "## Pooled 2011–2025 — ranking (same K as ADP)",
        "",
        "| Slice | P(elite) top-N | 5/5 | ADP top-12/24 |",
        "|---|---|---|---|",
    ]
    lines.append(
        f"| Overall | {_fmt_prf(o['p_elite_top_n'])} | {_fmt_prf(o['flag_5_of_5'])} | {_fmt_prf(o['adp_top_n'])} |"
    )
    for pos in SKILL_POSITIONS:
        m = pooled["by_pos"][pos]
        lines.append(
            f"| {pos} | {_fmt_prf(m['p_elite_top_n'])} | {_fmt_prf(m['flag_5_of_5'])} | {_fmt_prf(m['adp_top_n'])} |"
        )
    lines += [
        "",
        "## Pooled — same flag count as 5/5",
        "",
        "| Slice | P(elite) @ 5/5 count | 5/5 | ≥4/5 | New sleeper | Late unproven (old stamp) |",
        "|---|---|---|---|---|---|",
        f"| Overall | {_fmt_prf(o['p_elite_matched_k'])} | {_fmt_prf(o['flag_5_of_5'])} | "
        f"{_fmt_prf(o['flag_ge_4_of_5'])} | {_fmt_prf(o['sleeper'])} | {_fmt_prf(o['late_unproven'])} |",
    ]
    for pos in SKILL_POSITIONS:
        m = pooled["by_pos"][pos]
        lines.append(
            f"| {pos} | {_fmt_prf(m['p_elite_matched_k'])} | {_fmt_prf(m['flag_5_of_5'])} | "
            f"{_fmt_prf(m['flag_ge_4_of_5'])} | {_fmt_prf(m['sleeper'])} | {_fmt_prf(m['late_unproven'])} |"
        )
    era_lines = [
        "",
        "## By scheme era",
        "",
        f"Single-high calendar years {ERA_SINGLE_HIGH[0]}–{ERA_SINGLE_HIGH[1]} (Cover-3 peak). "
        f"Two-high {ERA_TWO_HIGH[0]}–{ERA_TWO_HIGH[1]} (Fangio / quarters). Mixed = the rest, including 2024–2025.",
        "",
        "| Era | P(elite) top-N | A top-N | ADP | Brier ERA | Brier A |",
        "|---|---|---|---|---|---|",
    ]
    for key, label in (
        ("era_single_high", "Single-high"),
        ("era_two_high", "Two-high"),
        ("era_mixed", "Mixed"),
    ):
        m = pooled.get(key) or {}
        era_lines.append(
            f"| {label} | {_fmt_prf(m.get('p_elite_top_n') or {})} | {_fmt_prf(m.get('p_elite_a_top_n') or {})} | "
            f"{_fmt_prf(m.get('adp_top_n') or {})} | {m.get('brier_p_elite')} | {m.get('brier_p_elite_a')} |"
        )
    lines += era_lines
    lines += [
        "",
        "## By holdout year",
        "",
    ]
    for fold in payload["folds"]:
        y = fold["holdout_year"]
        lines.append(f"### {y} (trained on {', '.join(str(s) for s in fold['train_seasons'])})")
        lines.append("")
        lines.append(
            f"Train eligible n={fold['n_train_eligible']}; holdout eligible n={fold['n_holdout_eligible']}; "
            f"blueprint min complete-cases = {fold['min_n']}."
        )
        lines.append("")
        lines.append("| Slice | P(elite) top-N | 5/5 | ADP top-12/24 |")
        lines.append("|---|---|---|---|")
        om = fold["metrics"]["overall"]
        lines.append(
            f"| Overall | {_fmt_prf(om['p_elite_top_n'])} | {_fmt_prf(om['flag_5_of_5'])} | {_fmt_prf(om['adp_top_n'])} |"
        )
        for pos in SKILL_POSITIONS:
            m = fold["metrics"]["by_pos"][pos]
            lines.append(
                f"| {pos} | {_fmt_prf(m['p_elite_top_n'])} | {_fmt_prf(m['flag_5_of_5'])} | {_fmt_prf(m['adp_top_n'])} |"
            )
        lines.append("")
        lines.append("Rules this fold:")
        lines.append("")
        for pos in SKILL_POSITIONS:
            rules = fold["rules"][pos]
            if not rules:
                lines.append(f"- **{pos}:** no rules cleared the sample floor.")
                continue
            bits = []
            for r in rules:
                if r["kind"] == "flag":
                    bits.append(f"{r['label']} (flag)")
                elif r["kind"] == "min":
                    bits.append(f"{r['label']} ≥ {r.get('threshold')}")
                else:
                    bits.append(f"{r['label']} ≤ {r.get('threshold')}")
            lines.append(f"- **{pos}:** " + "; ".join(bits))
        lines.append("")

    lines += [
        "## Feature honesty (published signals, holdout year only)",
        "",
        "In-sample scores on the train fold vs point-biserial on year T only. "
        "If the train score was high (≥8/10) and holdout r is ~0, the signal is labeled **overfit**.",
        "",
        "| Year | Pos | Signal | Train r (score) | Holdout r | n holdout | Overfit? |",
        "|---|---|---|---|---|---:|---|",
    ]
    overfit_n = 0
    for row in payload["feature_honesty"]:
        if row["overfit"]:
            overfit_n += 1
        r_tr = "—" if row["r_train"] is None else f"{row['r_train']:.3f} ({row['score_train']:.1f}/10)"
        r_ho = "—" if row["r_holdout"] is None else f"{row['r_holdout']:.3f}"
        lines.append(
            f"| {row['holdout_year']} | {row['pos']} | {row['label']} | {r_tr} | {r_ho} | "
            f"{row['n_holdout']} | {'YES' if row['overfit'] else 'no'} |"
        )
    survived = [r for r in payload["feature_honesty"] if not r["overfit"] and r["r_holdout"] is not None]
    died = [r for r in payload["feature_honesty"] if r["overfit"]]
    lines += [
        "",
        f"{overfit_n} of {len(payload['feature_honesty'])} published-signal × year cells flipped to overfit.",
        "",
    ]
    if died:
        lines.append("Signals that did **not** survive at least one holdout year:")
        lines.append("")
        for r in died:
            lines.append(f"- {r['holdout_year']} {r['pos']} {r['label']}")
        lines.append("")
    if survived:
        lines.append("Signals that kept a non-zero holdout r (not labeled overfit):")
        lines.append("")
        seen = set()
        for r in survived:
            key = (r["pos"], r["feature"])
            if key in seen:
                continue
            seen.add(key)
            lines.append(f"- {r['pos']} {r['label']}")
        lines.append("")

    lines += [
        "## Sleeper rule — new bar vs old stamp",
        "",
        f"New sleeper = ADP > {LEAGUE_WINNER_ADP}, P(elite) ≥ {SLEEPER_P_ELITE}, prior games ≥ {SHORT_SAMPLE_GAMES}. "
        "Late unproven = the old late + ≥4/5 stamp that did not clear that bar.",
        "",
    ]
    if preds.empty or "sleeper" not in preds.columns:
        lines.append("No sleeper flags in the holdout window.")
    else:
        sl = preds[preds["sleeper"]].sort_values(["season", "pos", "adp"], na_position="last")
        if sl.empty:
            lines.append("No names cleared the new sleeper bar in the holdout window.")
        else:
            lines.append("| Year | Player | Pos | ADP | P(elite) | Hits | Elite? | PPG |")
            lines.append("|---|---|---|---:|---:|---:|---|---:|")
            for _, r in sl.iterrows():
                adp = "" if pd.isna(r["adp"]) else f"{r['adp']:.1f}"
                ppg = "" if pd.isna(r["ppg"]) else f"{r['ppg']:.1f}"
                pe = "" if pd.isna(r.get("p_elite")) else f"{r['p_elite']:.2f}"
                lines.append(
                    f"| {int(r['season'])} | {r['player_name']} | {r['pos']} | {adp} | {pe} | "
                    f"{int(r['blueprint_hits'])}/{int(r['blueprint_n'])} | "
                    f"{'yes' if r['elite'] else 'TRAP'} | {ppg} |"
                )
            sm = o["sleeper"]
            lines += [
                "",
                f"New sleepers: {sm['tp']} real, {sm.get('traps', 0)} traps ({_fmt_prf(sm)}).",
            ]
        lu = o.get("late_unproven") or {}
        lines += [
            "",
            f"Old stamp (late unproven): {lu.get('tp', 0)} real, {lu.get('traps', 0)} traps ({_fmt_prf(lu)}).",
        ]
    lines += [
        "",
        "## What this means for the 2026 board",
        "",
    ]
    if v.get("winning_spec") == "A":
        lines.append(
            "Spec ERA (z-scored volume + single-high rate + scheme×role) did **not** beat spec A "
            "on Brier or same-K precision. The 2026 board stays on role-only P(elite)."
        )
    elif v.get("improved") and v["validated"]:
        lines.append(
            "Rank 2026 by **P(elite)** from spec ERA, not hit count. Keep 5/5 as a badge. "
            "Do not treat late + 4/5 as a league-winner stamp — that list is `late_unproven`."
        )
    elif v["validated"]:
        lines.append(
            "The checklist still beats ADP on 5/5 precision. The new score did not clearly improve the ranking — "
            "use P(elite) as a second sort, not a replacement, until the next data pass."
        )
    else:
        lines.append(
            "This holdout did not show that 5/5 or P(elite) top-N beat ADP. "
            "Treat the 2026 board as a research checklist, not a validated ranking."
        )
    lines += [
        "",
        "Artifacts: [`output/backtest.json`](../output/backtest.json), "
        "[`output/backtest_predictions.csv`](../output/backtest_predictions.csv).",
        "",
    ]
    path = REPORTS_DIR / "volume_05_backtest.md"
    path.write_text("\n".join(lines))
    print(f"  wrote {path}")
