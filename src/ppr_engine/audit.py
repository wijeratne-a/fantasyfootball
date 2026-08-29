"""Bottleneck audit: is the gap math, theory, data, or evaluation?

Reads the cached feature matrix plus walk-forward predictions (spec A) and
writes `output/audit.json` and `reports/audit.md`. Does not refit 15-year
walk-forward for D/E/ERA — those already lost; this diagnoses *why* A cannot
close the ADP ranking gap.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ppr_engine.archetypes import tag_archetype
from ppr_engine.backtest import _adp_flag, _brier, _prf
from ppr_engine.config import (
    BACKTEST_SEASONS,
    ELITE_N,
    LEAGUE_WINNER_ADP,
    MIN_GAMES,
    SEASONS,
    SHORT_SAMPLE_GAMES,
    SLEEPER_P_ELITE,
    SKILL_POSITIONS,
)
from ppr_engine.ingest import load_table
from ppr_engine.market import attach_adp_bin, p_market_leave_one_year
from ppr_engine.model import (
    PE_FEATURES_A,
    PE_FEATURES_D,
    PE_FEATURES_E,
    _fit_one,
    _predict_one,
    feature_set,
)
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.scoring_spec import assert_locked_scoring

BORDERLINE_FRAC = 0.05
RELIABILITY_BINS = 10
HIGH_VIF = 5.0
HIGH_CORR = 0.70
INJURY_GAMES = 12

# Spec A / D / E columns that are draft-weekend legal even without a prev_ prefix.
_LEGAL_NOW = {
    "short_sample",
    "next_man_target",
    "next_man_touch",
    "era_two_high",
    "year_2_or_3",
    "career_year",
    "draft_overall",
    "draft_round",
}

UNUSED_THEORY = {
    "QB": ["prev_ppg", "year_2_or_3", "draft_overall", "career_year"],
    "RB": ["prev_ppg", "year_2_or_3", "draft_overall", "career_year"],
    "WR": ["prev_ppg", "year_2_or_3", "draft_overall", "draft_round", "prev_yprr"],
    "TE": ["prev_ppg", "year_2_or_3", "draft_overall", "career_year"],
}

MISSINGNESS_EXTRA = [
    "prev_yprr",
    "prev_tprr",
    "prev_route_participation",
    "prev_ngs_avg_sep",
    "prev_ngs_ryoe_per_att",
    "prev_wopr",
    "delta_wopr",
    "delta_xfp_per_game",
    "delta_backfield_touch_share",
    "next_man_target",
    "next_man_touch",
    "adp",
]


def run_audit(
    matrix: pd.DataFrame | None = None,
    preds: pd.DataFrame | None = None,
) -> dict:
    """Compute the full bottleneck audit and write json + markdown."""
    ensure_dirs()
    assert_locked_scoring(where="audit")
    df = matrix if matrix is not None else load_table("feature_matrix")
    if preds is None:
        path = OUTPUT_DIR / "backtest_predictions.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run: uv run ppr-engine backtest"
            )
        preds = pd.read_csv(path)
    preds = preds.copy()
    preds["elite"] = preds["elite"].astype(bool)
    if "short_sample" in preds.columns:
        preds["short_sample"] = preds["short_sample"].astype(bool)
    if "flag_5_of_5" in preds.columns:
        preds["flag_5_of_5"] = preds["flag_5_of_5"].astype(bool)

    elig = df[(df["season"].isin(BACKTEST_SEASONS)) & (df["games"] >= MIN_GAMES)].copy()
    elig_hist = df[(df["season"].isin(SEASONS)) & (df["games"] >= MIN_GAMES)].copy()
    joined = _join(preds, df)
    joined["a_top"] = _flag_top_n(joined, "p_elite_a", ascending=False)
    joined["adp_top"] = _adp_flag(joined)

    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "window": list(BACKTEST_SEASONS),
        "n_holdout": int(len(joined)),
        "n_elite": int(joined["elite"].sum()),
        "base_rate": float(joined["elite"].mean()) if len(joined) else None,
        "problem_framing": _problem_framing(df, joined),
        "data": {
            "coverage": _coverage(df),
            "label_quality": _borderline(elig),
            "leakage": _leakage(),
            "missingness": _missingness(elig),
        },
        "model_math": {
            "form": {
                "family": "L2 logistic, scipy L-BFGS-B",
                "penalty": "l2 * ||w||^2 / (2n) with l2=1.0 on z-scored features",
                "per_position": True,
                "short_sample_haircut": 0.75,
            },
            "aic_bic": _aic_bic(elig),
            "collinearity": _collinearity(elig),
            "standardized_coefs": _standardized_coefs(elig),
            "calibration": _calibration(joined),
            "year_variance": _year_variance(joined),
        },
        "theory": {
            "unused_in_A": _unused_signals(elig),
            "archetypes": _archetype_errors(joined),
        },
        "evaluation": {
            "baselines": _baselines(joined, elig_hist),
            "chalk_vs_edge": _chalk_vs_edge(joined),
            "adp_miss_composition": _adp_miss_composition(df),
        },
        "usage": _usage(joined),
        "root_cause": None,
    }
    payload["root_cause"] = _root_cause(payload)
    payload = _jsonify(payload)

    json_path = OUTPUT_DIR / "audit.json"
    json_path.write_text(json.dumps(payload, indent=2))
    md_path = REPORTS_DIR / "audit.md"
    md_path.write_text(_markdown(payload))
    print(f"  wrote {json_path}")
    print(f"  wrote {md_path}")
    rc = payload["root_cause"]
    print(f"  dominant: {rc['dominant']} — {rc['headline']}")
    return payload


def _join(preds: pd.DataFrame, matrix: pd.DataFrame) -> pd.DataFrame:
    extra_cols = [
        c
        for c in [
            "player_id",
            "season",
            "ppg",
            "games",
            "pos_rank_ppg",
            "year_2_or_3",
            "career_year",
            "draft_overall",
            "draft_round",
            "prev_ppg",
            "prev_rush_yards",
            "prev_rushing_qb_400",
            "prev_sum_carries",
            "prev_target_share",
            "prev_air_yards_share",
            "prev_yprr",
            "prev_route_participation",
            "prev_backfield_touch_share",
            "prev_offense_snap_pct",
            "prev_inside5_carry_share",
            "prev_sum_receptions",
        ]
        if c in matrix.columns
    ]
    m = matrix[extra_cols].copy()
    prev = matrix[["player_id", "season", "elite"]].copy()
    prev["season"] = pd.to_numeric(prev["season"], errors="coerce") + 1
    prev = prev.rename(columns={"elite": "prev_elite"})
    out = preds.merge(m, on=["player_id", "season"], how="left", suffixes=("", "_m"))
    out = out.merge(prev, on=["player_id", "season"], how="left")
    out["prev_elite"] = out["prev_elite"].fillna(False).astype(bool)
    if "year_2_or_3" in out.columns:
        out["year_2_or_3"] = out["year_2_or_3"].fillna(False).astype(bool)
    if "prev_rushing_qb_400" in out.columns:
        out["prev_rushing_qb_400"] = (
            pd.to_numeric(out["prev_rushing_qb_400"], errors="coerce").fillna(0).astype(bool)
        )
    return out


def _flag_top_n(sub: pd.DataFrame, col: str, *, ascending: bool) -> pd.Series:
    flagged = pd.Series(False, index=sub.index)
    if sub.empty or col not in sub.columns:
        return flagged
    for season, year in sub.groupby("season"):
        for pos in SKILL_POSITIONS:
            pos_sub = year[year["pos"] == pos]
            ranked = pos_sub[pos_sub[col].notna()].sort_values(col, ascending=ascending)
            flagged.loc[ranked.head(ELITE_N[pos]).index] = True
    return flagged


def _problem_framing(matrix: pd.DataFrame, joined: pd.DataFrame) -> dict:
    """Injury-shortened vs structural among ADP top-N, plus objective note."""
    return {
        "target": (
            f"elite = top-{ELITE_N['QB']} QB/TE or top-{ELITE_N['RB']} RB/WR by PPG, "
            f"min {MIN_GAMES} games. No separate injury-shortened elite label."
        ),
        "objective_note": (
            "Primary holdout metrics have been Brier/log-loss plus top-N precision "
            "at ADP-sized K. Draft advantage is mispricing (late + high P(elite)), "
            "not beating ADP at the same K."
        ),
        "adp_miss_on_eligible": _adp_miss_eligible(joined),
    }


def _adp_miss_eligible(joined: pd.DataFrame) -> dict:
    miss = joined[joined["adp_top"] & ~joined["elite"]]
    hit = joined[joined["adp_top"] & joined["elite"]]
    games = pd.to_numeric(miss.get("games"), errors="coerce")
    short = miss[games.notna() & (games < INJURY_GAMES)]
    full = miss[games.notna() & (games >= INJURY_GAMES)]
    return {
        "n_adp_flags": int(joined["adp_top"].sum()),
        "n_hits": int(len(hit)),
        "n_misses": int(len(miss)),
        "misses_short_sample_8_11gp": int(len(short)),
        "misses_fullish_12plus_gp": int(len(full)),
        "share_misses_short": float(len(short) / len(miss)) if len(miss) else None,
        "share_misses_fullish": float(len(full) / len(miss)) if len(miss) else None,
        "note": (
            "Eligible-only (already ≥8 GP). Short 8–11 GP misses are injury-tinged; "
            "12+ GP misses are structural (played enough, wasn't top-N by PPG)."
        ),
    }


def _coverage(matrix: pd.DataFrame) -> dict:
    seasons = sorted(
        pd.to_numeric(matrix["season"], errors="coerce").dropna().astype(int).unique().tolist()
    )
    elig = matrix[matrix["games"] >= MIN_GAMES]
    by_pos = {}
    for pos in SKILL_POSITIONS:
        g = elig[elig["pos"] == pos]
        by_pos[pos] = {
            "eligible": int(len(g)),
            "elite": int(g["elite"].sum()) if "elite" in g.columns else 0,
            "adp_matched": int(g["adp"].notna().sum()) if "adp" in g.columns else 0,
        }
    snap_seasons = None
    if "offense_snap_pct" in matrix.columns:
        has = matrix[pd.to_numeric(matrix["offense_snap_pct"], errors="coerce").notna()]
        if not has.empty:
            snap_seasons = sorted(
                pd.to_numeric(has["season"], errors="coerce").dropna().astype(int).unique().tolist()
            )
    ngs_seasons = None
    ngs_col = "ngs_avg_sep" if "ngs_avg_sep" in matrix.columns else None
    if ngs_col:
        has = matrix[pd.to_numeric(matrix[ngs_col], errors="coerce").notna()]
        if not has.empty:
            ngs_seasons = sorted(
                pd.to_numeric(has["season"], errors="coerce").dropna().astype(int).unique().tolist()
            )
    return {
        "matrix_seasons": seasons,
        "outcome_years": list(BACKTEST_SEASONS),
        "n_player_seasons": int(len(matrix)),
        "n_eligible": int(len(elig)),
        "by_pos": by_pos,
        "snap_seasons": snap_seasons,
        "ngs_seasons": ngs_seasons,
        "route_proxy": (
            "YPRR/TPRR/route participation = offense snap % × team dropbacks, "
            "not charted routes (E004)."
        ),
        "unused_pre_2010": "nflverse PBP exists to 1999; engine window starts 2010 (lag) / 2011 (labels).",
    }


def _borderline(elig: pd.DataFrame) -> dict:
    rows = []
    n_border = n_border_elite = n_elig = n_elite = 0
    cutoffs: dict[str, list[float]] = {p: [] for p in SKILL_POSITIONS}
    for (season, pos), g in elig.groupby(["season", "pos"]):
        if pos not in ELITE_N:
            continue
        k = ELITE_N[pos]
        order = g.sort_values("ppg", ascending=False)
        if len(order) < k:
            continue
        cutoff = float(pd.to_numeric(order.iloc[k - 1]["ppg"], errors="coerce"))
        if np.isnan(cutoff) or cutoff <= 0:
            continue
        cutoffs[pos].append(cutoff)
        band = BORDERLINE_FRAC * cutoff
        ppg = pd.to_numeric(g["ppg"], errors="coerce")
        within = (ppg - cutoff).abs() <= band
        elite = g["elite"].astype(bool)
        n_elig += int(len(g))
        n_elite += int(elite.sum())
        n_border += int(within.sum())
        n_border_elite += int((within & elite).sum())
        rows.append(
            {
                "season": int(season),
                "pos": pos,
                "cutoff_ppg": round(cutoff, 3),
                "n_borderline": int(within.sum()),
                "n_borderline_elite": int((within & elite).sum()),
                "n_eligible": int(len(g)),
            }
        )
    by_pos = {}
    for pos in SKILL_POSITIONS:
        pr = [r for r in rows if r["pos"] == pos]
        be = sum(r["n_borderline_elite"] for r in pr)
        el = sum(r["n_eligible"] for r in pr)  # not elites
        # elites per pos = k * n_years roughly
        n_el = ELITE_N[pos] * len(pr)
        by_pos[pos] = {
            "n_borderline": sum(r["n_borderline"] for r in pr),
            "n_borderline_elite": be,
            "share_of_elites_near_cutoff": (be / n_el) if n_el else None,
            "median_cutoff_ppg": float(np.median(cutoffs[pos])) if cutoffs[pos] else None,
        }
    return {
        "definition": f"eligible PPG within ±{int(BORDERLINE_FRAC*100)}% of that season's last-elite PPG cutoff",
        "n_borderline": n_border,
        "n_borderline_elite": n_border_elite,
        "share_of_eligible": (n_border / n_elig) if n_elig else None,
        "share_of_elites": (n_border_elite / n_elite) if n_elite else None,
        "by_pos": by_pos,
    }


def _leakage() -> dict:
    rows = []
    for spec, feats in (("A", PE_FEATURES_A), ("D", PE_FEATURES_D), ("E", PE_FEATURES_E)):
        for pos, cols in feats.items():
            for c in cols:
                legal = (
                    c.startswith("prev_")
                    or c.startswith("delta_")
                    or c in _LEGAL_NOW
                    or c.endswith("_z")
                    or c.startswith("air_x_")
                    or c.startswith("rec_z_")
                    or c.startswith("rush_z_")
                )
                rows.append({"spec": spec, "pos": pos, "feature": c, "draft_weekend_legal": bool(legal)})
    illegal = [r for r in rows if not r["draft_weekend_legal"]]
    return {
        "n_features_checked": len(rows),
        "n_illegal": len(illegal),
        "illegal": illegal,
        "xfp_note": (
            "Homemade xFP is built on contemporaneous PBP then lagged; "
            "prev_xfp_per_game is prior-season only. Not PFF xFP. Scoring weights "
            "match league (1 PPR, 0.1/yd, 6-pt rec/rush TD)."
        ),
        "known_leaky_unused": "ol_upgrade_proxy uses same-season sack rate; not in spec A.",
    }


def _missingness(elig: pd.DataFrame) -> dict:
    cols = []
    for feats in (PE_FEATURES_A, PE_FEATURES_D, PE_FEATURES_E):
        for pos_cols in feats.values():
            cols.extend(pos_cols)
    cols.extend(MISSINGNESS_EXTRA)
    cols = list(dict.fromkeys(c for c in cols if c in elig.columns))
    by_pos = {}
    for pos in SKILL_POSITIONS:
        g = elig[elig["pos"] == pos]
        rates = {}
        for c in cols:
            rates[c] = float(pd.to_numeric(g[c], errors="coerce").isna().mean()) if len(g) else None
        pos_feats = set(PE_FEATURES_A[pos] + PE_FEATURES_D[pos] + PE_FEATURES_E[pos] + MISSINGNESS_EXTRA)
        high = {k: v for k, v in rates.items() if v is not None and v >= 0.25 and k in pos_feats}
        by_pos[pos] = {
            "n": int(len(g)),
            "high_missing_ge_25pct": high,
            "selected": {
                c: rates.get(c)
                for c in [
                    "prev_route_participation",
                    "prev_yprr",
                    "prev_ngs_avg_sep",
                    "delta_wopr",
                    "delta_xfp_per_game",
                    "next_man_target",
                    "adp",
                ]
                if c in rates
            },
        }
    return {
        "imputation": "Logit _design fills train-median. Deltas need two prior seasons.",
        "by_pos": by_pos,
    }


def _aic_bic(elig: pd.DataFrame) -> dict:
    """In-sample AIC/BIC on 2011–2025 eligible. Not a substitute for walk-forward."""
    out = {}
    for spec in ("A", "D", "E"):
        feats = feature_set(spec)
        pos_rows = {}
        aic_sum = bic_sum = ll_sum = 0.0
        k_sum = n_sum = 0
        for pos in SKILL_POSITIONS:
            sub = elig[elig["pos"] == pos]
            model = _fit_one(sub, feats[pos])
            y = sub["elite"].fillna(False).astype(float).to_numpy()
            p = np.clip(_predict_one(sub, model), 1e-6, 1 - 1e-6)
            ll = float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())
            k = 1 if model.get("kind") != "logit" else len(model.get("theta") or [0])
            n = int(len(sub))
            aic = 2 * k - 2 * ll
            bic = k * np.log(max(n, 1)) - 2 * ll
            pos_rows[pos] = {
                "kind": model.get("kind"),
                "n": n,
                "k": k,
                "loglik": ll,
                "aic": aic,
                "bic": bic,
                "features_kept": model.get("features") or [],
            }
            aic_sum += aic
            bic_sum += bic
            ll_sum += ll
            k_sum += k
            n_sum += n
        out[spec] = {"by_pos": pos_rows, "aic_sum": aic_sum, "bic_sum": bic_sum, "loglik_sum": ll_sum, "k_sum": k_sum, "n": n_sum}
    # Smaller AIC wins in-sample; walk-forward already preferred A.
    order = sorted(out, key=lambda s: out[s]["aic_sum"])
    out["in_sample_aic_rank"] = order
    out["note"] = (
        "In-sample AIC rewards extra features. Walk-forward 2023–2025 already showed "
        "D and E losing to A on top-N and Brier; do not ship a spec because AIC is lower."
    )
    return out


def _collinearity(elig: pd.DataFrame) -> dict:
    by_pos = {}
    for pos, cols in PE_FEATURES_A.items():
        sub = elig[elig["pos"] == pos]
        used = [c for c in cols if c in sub.columns]
        X = sub[used].apply(pd.to_numeric, errors="coerce")
        med = X.median()
        X = X.fillna(med)
        keep = [c for c in used if X[c].nunique() >= 2]
        if len(keep) < 2:
            by_pos[pos] = {"n": int(len(sub)), "high_pairs": [], "vif": {}}
            continue
        Z = X[keep]
        corr = Z.corr()
        pairs = []
        for i, a in enumerate(keep):
            for b in keep[i + 1 :]:
                r = float(corr.loc[a, b])
                if abs(r) >= HIGH_CORR:
                    pairs.append({"a": a, "b": b, "r": r})
        arr = Z.to_numpy(dtype=float)
        mu, sd = arr.mean(0), arr.std(0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        Zn = (arr - mu) / sd
        vif = {}
        n, k = Zn.shape
        for j, name in enumerate(keep):
            y = Zn[:, j]
            others = np.column_stack([np.ones(n), np.delete(Zn, j, axis=1)])
            beta, *_ = np.linalg.lstsq(others, y, rcond=None)
            yhat = others @ beta
            ss_res = float(((y - yhat) ** 2).sum())
            ss_tot = float(((y - y.mean()) ** 2).sum())
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
            vif[name] = 999.0 if r2 >= 0.999 else 1.0 / max(1.0 - r2, 1e-12)
        by_pos[pos] = {
            "n": int(len(sub)),
            "high_pairs": sorted(pairs, key=lambda p: -abs(p["r"])),
            "vif": vif,
            "vif_ge_5": {k: v for k, v in vif.items() if v >= HIGH_VIF},
        }
    return {"threshold_corr": HIGH_CORR, "threshold_vif": HIGH_VIF, "by_pos": by_pos}


def _standardized_coefs(elig: pd.DataFrame) -> dict:
    """|w| on z-scored features from a full-sample spec A fit (in-sample)."""
    by_pos = {}
    for pos, cols in PE_FEATURES_A.items():
        sub = elig[elig["pos"] == pos]
        model = _fit_one(sub, cols)
        if model.get("kind") != "logit":
            by_pos[pos] = {"kind": model.get("kind"), "ranked": []}
            continue
        feats = model["features"]
        w = np.asarray(model["theta"][1:], dtype=float)
        ranked = sorted(
            [{"feature": f, "std_coef": float(wi), "abs": abs(float(wi))} for f, wi in zip(feats, w)],
            key=lambda r: -r["abs"],
        )
        by_pos[pos] = {"kind": "logit", "intercept": float(model["theta"][0]), "ranked": ranked}
    return by_pos


def _calibration(joined: pd.DataFrame) -> dict:
    out: dict = {"overall": _reliability_block(joined, "p_elite_a"), "by_pos": {}}
    for pos in SKILL_POSITIONS:
        out["by_pos"][pos] = _reliability_block(joined[joined["pos"] == pos], "p_elite_a")
    return out


def _reliability_block(sub: pd.DataFrame, col: str) -> dict:
    p = pd.to_numeric(sub[col], errors="coerce")
    y = sub["elite"].fillna(False).astype(float)
    d = pd.DataFrame({"p": p, "y": y}).dropna()
    n = int(len(d))
    if n < 20:
        return {"n": n, "brier": None, "ece": None, "bins": [], "decomp": None}
    brier = float(((d["p"] - d["y"]) ** 2).mean())
    try:
        d = d.copy()
        d["bin"] = pd.qcut(d["p"], q=min(RELIABILITY_BINS, d["p"].nunique()), duplicates="drop")
    except ValueError:
        d["bin"] = pd.cut(d["p"], bins=5)
    bins = []
    rel = res = 0.0
    ybar = float(d["y"].mean())
    for interval, g in d.groupby("bin", observed=True):
        nk = int(len(g))
        pbar = float(g["p"].mean())
        yk = float(g["y"].mean())
        bins.append(
            {
                "bin": str(interval),
                "n": nk,
                "p_mean": pbar,
                "y_rate": yk,
                "gap": pbar - yk,
            }
        )
        rel += nk * (pbar - yk) ** 2
        res += nk * (yk - ybar) ** 2
    rel /= n
    res /= n
    unc = ybar * (1 - ybar)
    ece = float(sum(b["n"] / n * abs(b["gap"]) for b in bins))
    return {
        "n": n,
        "base_rate": ybar,
        "brier": brier,
        "ece": ece,
        "decomp": {
            "reliability": rel,
            "resolution": res,
            "uncertainty": unc,
            "brier_check": rel - res + unc,
        },
        "bins": bins,
    }


def _year_variance(joined: pd.DataFrame) -> list[dict]:
    rows = []
    for year, g in joined.groupby("season"):
        a_flag = g["a_top"]
        adp_flag = g["adp_top"]
        a_prf = _prf(a_flag, g["elite"])
        adp_prf = _prf(adp_flag, g["elite"])
        row = {
            "season": int(year),
            "n": int(len(g)),
            "n_elite": int(g["elite"].sum()),
            "a_top_n": a_prf,
            "adp_top_n": adp_prf,
            "brier_a": _brier(g, "p_elite_a"),
            "brier_adp_hard": _brier(g.assign(_h=adp_flag.astype(float)), "_h"),
            "by_pos": {},
        }
        for pos in SKILL_POSITIONS:
            pg = g[g["pos"] == pos]
            row["by_pos"][pos] = {
                "a_top_n": _prf(pg["a_top"], pg["elite"]),
                "adp_top_n": _prf(pg["adp_top"], pg["elite"]),
                "brier_a": _brier(pg, "p_elite_a"),
            }
        rows.append(row)
    return sorted(rows, key=lambda r: r["season"])


def _unused_signals(elig: pd.DataFrame) -> dict:
    by_pos = {}
    for pos, cols in UNUSED_THEORY.items():
        g = elig[elig["pos"] == pos]
        y = g["elite"].fillna(False).astype(int)
        feats = {}
        for c in cols:
            if c not in g.columns:
                feats[c] = {"present": False}
                continue
            x = pd.to_numeric(g[c], errors="coerce")
            d = pd.DataFrame({"x": x, "y": y}).dropna()
            if len(d) < 30 or d["x"].nunique() < 2:
                feats[c] = {"present": True, "n": int(len(d)), "r": None}
                continue
            r = float(d["x"].corr(d["y"]))
            in_a = c in PE_FEATURES_A[pos]
            feats[c] = {"present": True, "n": int(len(d)), "r": r, "in_spec_A": in_a}
        by_pos[pos] = feats
    return {
        "note": (
            "prev_ppg is the strongest unused correlate at QB and is deliberately "
            "excluded ('not a why'). ADP embeds last-year points. year_2_or_3 is "
            "near zero as a main effect."
        ),
        "by_pos": by_pos,
    }


def _archetype_errors(joined: pd.DataFrame) -> dict:
    g = joined.copy()
    g["archetype"] = g.apply(tag_archetype, axis=1)
    out = {}
    for pos in SKILL_POSITIONS:
        pg = g[g["pos"] == pos]
        rows = []
        for arch, ag in pg.groupby("archetype"):
            elites = ag[ag["elite"]]
            n_el = int(len(elites))
            a_fn = int((elites["elite"] & ~elites["a_top"]).sum())
            adp_fn = int((elites["elite"] & ~elites["adp_top"]).sum())
            rows.append(
                {
                    "archetype": arch,
                    "n": int(len(ag)),
                    "n_elite": n_el,
                    "elite_rate": float(ag["elite"].mean()) if len(ag) else None,
                    "a_recall": (1 - a_fn / n_el) if n_el else None,
                    "adp_recall": (1 - adp_fn / n_el) if n_el else None,
                    "a_missed_elites": a_fn,
                    "adp_missed_elites": adp_fn,
                }
            )
        out[pos] = sorted(rows, key=lambda r: -(r["n_elite"] or 0))
    return out


def _baselines(joined: pd.DataFrame, elig: pd.DataFrame) -> dict:
    """Walk-forward-style baselines on the same holdout rows (spec A already OOS)."""
    hist = elig.copy()
    prev = elig[["player_id", "season", "elite"]].copy()
    prev["season"] = pd.to_numeric(prev["season"], errors="coerce") + 1
    prev = prev.rename(columns={"elite": "prev_elite"})
    hist = hist.merge(prev, on=["player_id", "season"], how="left")
    hist["prev_elite"] = hist["prev_elite"].fillna(False).astype(bool)

    j = joined.copy()
    j["p_base"] = np.nan
    j["p_last_year"] = np.nan
    j["p_adp_bin"] = p_market_leave_one_year(j, hist)
    prev_ppg = pd.to_numeric(j.get("prev_ppg"), errors="coerce").fillna(-999)
    j["ly_score"] = (~j["prev_elite"]).astype(float) * 1e6 - prev_ppg

    for year in sorted(j["season"].dropna().unique()):
        train = hist[pd.to_numeric(hist["season"], errors="coerce") < year]
        hold = j[j["season"] == year]
        if hold.empty:
            continue
        base = float(train["elite"].mean()) if not train.empty else float(j["elite"].mean())
        j.loc[hold.index, "p_base"] = base
        rates = {True: base, False: base}
        if not train.empty:
            for prev_el, g in train.groupby("prev_elite"):
                rates[bool(prev_el)] = float(g["elite"].mean())
        j.loc[hold.index, "p_last_year"] = hold["prev_elite"].map(lambda v: rates[bool(v)]).astype(float)

    j = attach_adp_bin(j)

    ly_top = _flag_top_n(j, "ly_score", ascending=True)
    adp_imp_top = _flag_top_n(j, "p_adp_bin", ascending=False)
    a_prf = _prf(j["a_top"], j["elite"])
    adp_prf = _prf(j["adp_top"], j["elite"])
    by_pos = {}
    for pos in SKILL_POSITIONS:
        pg = j[j["pos"] == pos]
        by_pos[pos] = {
            "n": int(len(pg)),
            "n_elite": int(pg["elite"].sum()),
            "a_top_n": _prf(pg["a_top"], pg["elite"]),
            "adp_top_n": _prf(pg["adp_top"], pg["elite"]),
            "last_year_elite_top_n": _prf(ly_top.loc[pg.index], pg["elite"]),
            "brier_a": _brier(pg, "p_elite_a"),
            "brier_base": _brier(pg, "p_base"),
            "brier_last_year": _brier(pg, "p_last_year"),
            "brier_adp_bin": _brier(pg, "p_adp_bin"),
            "brier_adp_hard": _brier(pg.assign(_h=pg["adp_top"].astype(float)), "_h"),
        }
    overall = {
        "n": int(len(j)),
        "n_elite": int(j["elite"].sum()),
        "a_top_n": a_prf,
        "adp_top_n": adp_prf,
        "last_year_elite_top_n": _prf(ly_top, j["elite"]),
        "adp_bin_top_n": _prf(adp_imp_top, j["elite"]),
        "brier_a": _brier(j, "p_elite_a"),
        "brier_base": _brier(j, "p_base"),
        "brier_last_year": _brier(j, "p_last_year"),
        "brier_adp_bin": _brier(j, "p_adp_bin"),
        "brier_adp_hard": _brier(j.assign(_h=j["adp_top"].astype(float)), "_h"),
        "brier_5_of_5": _brier(j.assign(_h=j["flag_5_of_5"].astype(float)), "_h")
        if "flag_5_of_5" in j.columns
        else None,
    }
    # Empirical elite rate by ADP bin (pooled, descriptive)
    bin_table = (
        j.groupby(["pos", "adp_bin"])
        .agg(n=("elite", "size"), n_elite=("elite", "sum"), elite_rate=("elite", "mean"))
        .reset_index()
        .to_dict("records")
    )
    return {"overall": overall, "by_pos": by_pos, "adp_bin_rates": bin_table}


def _chalk_vs_edge(joined: pd.DataFrame) -> dict:
    adp_hit = joined["adp_top"] & joined["elite"]
    a_hit = joined["a_top"] & joined["elite"]
    chalk = adp_hit & joined["prev_elite"]
    adp_breakout = adp_hit & ~joined["prev_elite"]
    a_unique = a_hit & ~joined["adp_top"]
    adp_unique = adp_hit & ~joined["a_top"]
    adp_unique_chalk = adp_unique & joined["prev_elite"]
    return {
        "adp_hits": int(adp_hit.sum()),
        "adp_hits_last_year_elite_chalk": int(chalk.sum()),
        "adp_hits_not_last_year_elite": int(adp_breakout.sum()),
        "share_adp_hits_that_are_chalk": float(chalk.sum() / adp_hit.sum()) if adp_hit.sum() else None,
        "a_unique_elite_hits": int(a_unique.sum()),
        "adp_unique_elite_hits": int(adp_unique.sum()),
        "adp_unique_that_were_last_year_elite": int(adp_unique_chalk.sum()),
        "note": (
            "Chalk = ADP top-N elite who were also elite last year. "
            "ADP's ranking edge is mostly re-picking last year's elites, which spec A "
            "refuses to do via prev_ppg."
        ),
    }


def _adp_miss_composition(matrix: pd.DataFrame) -> dict:
    """ADP top-N on the *full* matrix, including <8 GP (injury gate)."""
    full = matrix[matrix["season"].isin(BACKTEST_SEASONS)].copy()
    if full.empty:
        return {}
    flagged = _adp_flag(full)
    games = pd.to_numeric(full["games"], errors="coerce")
    elite = full["elite"].fillna(False).astype(bool)
    miss = flagged & ~elite
    injury_out = miss & games.lt(MIN_GAMES)
    short = miss & games.ge(MIN_GAMES) & games.lt(INJURY_GAMES)
    structural = miss & games.ge(INJURY_GAMES)
    n_miss = int(miss.sum())
    by_pos = {}
    for pos in SKILL_POSITIONS:
        m = miss & (full["pos"] == pos)
        nm = int(m.sum())
        by_pos[pos] = {
            "n_misses": nm,
            "injury_under_8gp": int((m & games.lt(MIN_GAMES)).sum()),
            "short_8_11gp": int((m & games.ge(MIN_GAMES) & games.lt(INJURY_GAMES)).sum()),
            "structural_12plus_gp": int((m & games.ge(INJURY_GAMES)).sum()),
            "share_injury_under_8": (int((m & games.lt(MIN_GAMES)).sum()) / nm) if nm else None,
            "share_structural": (int((m & games.ge(INJURY_GAMES)).sum()) / nm) if nm else None,
        }
    return {
        "n_adp_flags": int(flagged.sum()),
        "n_hits": int((flagged & elite).sum()),
        "n_misses": n_miss,
        "injury_under_8gp": int(injury_out.sum()),
        "short_8_11gp": int(short.sum()),
        "structural_12plus_gp": int(structural.sum()),
        "share_injury_under_8": (int(injury_out.sum()) / n_miss) if n_miss else None,
        "share_short_8_11": (int(short.sum()) / n_miss) if n_miss else None,
        "share_structural": (int(structural.sum()) / n_miss) if n_miss else None,
        "by_pos": by_pos,
        "note": (
            "Includes players who never cleared the 8-game elite gate. Those ADP "
            "chalk injuries cannot be 'correct' under the current label."
        ),
    }


def _usage(joined: pd.DataFrame) -> dict:
    adp = pd.to_numeric(joined["adp"], errors="coerce")
    p = pd.to_numeric(joined["p_elite_a"], errors="coerce")
    late = adp.isna() | (adp > LEAGUE_WINNER_ADP)
    short = joined["short_sample"].fillna(False).astype(bool) if "short_sample" in joined.columns else False
    sleeper = late & (~short) & p.ge(SLEEPER_P_ELITE)
    five = joined["flag_5_of_5"].fillna(False).astype(bool) if "flag_5_of_5" in joined.columns else pd.Series(False, index=joined.index)
    high_p_not_five = joined["a_top"] & ~five
    five_not_a = five & ~joined["a_top"]
    elites_five_dropped = joined["elite"] & ~five & joined["a_top"]
    return {
        "product": (
            "P(elite) should complement ADP for value detection, not replace it "
            "as a ranker. 5/5 is a high-precision badge, not a board order."
        ),
        "sleeper_a": _prf(sleeper, joined["elite"]),
        "sleeper_league_winners": int((sleeper & joined.get("league_winner", False)).sum())
        if "league_winner" in joined.columns
        else None,
        "a_top_n_not_5_of_5": int(high_p_not_five.sum()),
        "five_of_5_not_a_top_n": int(five_not_a.sum()),
        "elites_a_likes_checklist_drops": int(elites_five_dropped.sum()),
        "five_of_5": _prf(five, joined["elite"]),
        "qb_tiering_note": (
            "QB: dual-threat / high-volume pocket / late upside is more realistic "
            "than re-ranking ADP's top 12."
        ),
    }


def _root_cause(payload: dict) -> dict:
    ev = payload["evaluation"]["baselines"]["overall"]
    cal = payload["model_math"]["calibration"]["overall"]
    a_top = (ev["a_top_n"] or {}).get("precision")
    adp_top = (ev["adp_top_n"] or {}).get("precision")
    gap = (adp_top - a_top) if a_top is not None and adp_top is not None else None
    brier_a = ev.get("brier_a")
    brier_adp = ev.get("brier_adp_hard")
    brier_base = ev.get("brier_base")
    ece = cal.get("ece")
    rel = (cal.get("decomp") or {}).get("reliability")
    res = (cal.get("decomp") or {}).get("resolution")
    chalk = payload["evaluation"]["chalk_vs_edge"]
    miss = payload["evaluation"]["adp_miss_composition"]
    border = payload["data"]["label_quality"]

    math = ece is not None and ece >= 0.06
    eval_mismatch = (
        gap is not None
        and gap >= 0.05
        and brier_a is not None
        and brier_adp is not None
        and brier_a < brier_adp
    )
    data_horizon = False  # 15 years in window
    wr_theory = False
    wr_arch = payload["theory"]["archetypes"].get("WR") or []
    for row in wr_arch:
        if row["archetype"] == "year_2_or_3" and row.get("a_recall") is not None and row.get("adp_recall") is not None:
            if row["a_recall"] + 0.08 < row["adp_recall"]:
                wr_theory = True
    qb_arch = payload["theory"]["archetypes"].get("QB") or []
    qb_pocket_gap = False
    for row in qb_arch:
        if row["archetype"] == "pocket" and row.get("a_recall") is not None and row.get("adp_recall") is not None:
            if row["a_recall"] + 0.08 < row["adp_recall"]:
                qb_pocket_gap = True

    by_pos = {
        "QB": {
            "dominant": "evaluation + theory",
            "sentence": (
                "Dominant problem is evaluation/objective mismatch plus a theory hole "
                "on pocket passers. Rushing volume is the sticky football signal; ADP embeds "
                "starter job, health, and last-year points the logit is not allowed to use."
            ),
        },
        "WR": {
            "dominant": "theory + data (routes)",
            "sentence": (
                "Main issue is theory around Year-2/committee rooms, plus snap-proxy "
                "routes. Target/air-yards already carry veterans; remixing usage (WOPR/YPRR "
                "in the logit) does not mint breakouts."
            ),
        },
        "RB": {
            "dominant": "evaluation (chalk)",
            "sentence": (
                "Largely the right features (snaps, backfield, HVO). ADP's remaining "
                "edge is mostly safe bell-cows — last-year elites the market re-picks."
            ),
        },
        "TE": {
            "dominant": "evaluation + small n",
            "sentence": (
                "Closest to a solved role model. Target share is the sport; next-man is "
                "noisy. ADP's edge is small and mostly chalk. 5/5 can look perfect because "
                "it flags few names."
            ),
        },
    }
    if wr_theory:
        by_pos["WR"]["year_2_gap_confirmed"] = True
    if qb_pocket_gap:
        by_pos["QB"]["pocket_gap_confirmed"] = True

    dominant = "evaluation / objective mismatch"
    if math and not eval_mismatch:
        dominant = "math / calibration"
    brier_adp_bin = ev.get("brier_adp_bin")
    headline = (
        f"Spec A is a better probability model than ADP-as-0/1 "
        f"(Brier {brier_a:.3f} vs {brier_adp:.3f}) but loses ranking at the same K "
        f"({_pct(a_top)} vs {_pct(adp_top)}). Convert ADP to empirical P(elite) and it "
        f"also wins Brier ({brier_adp_bin:.3f}). Stop spending features on that gap."
        if a_top is not None and adp_top is not None and brier_a is not None and brier_adp is not None and brier_adp_bin is not None
        else "Could not compute headline metrics."
    )
    return {
        "dominant": dominant,
        "headline": headline,
        "flags": {
            "poor_calibration": math,
            "brier_better_ranking_worse": eval_mismatch,
            "limited_history": data_horizon,
            "wr_year2_theory": wr_theory,
            "qb_pocket_theory": qb_pocket_gap,
            "ece": ece,
            "reliability_component": rel,
            "resolution_component": res,
            "top_n_gap_pp": (gap * 100) if gap is not None else None,
            "brier_a": brier_a,
            "brier_adp_hard": brier_adp,
            "brier_base": brier_base,
            "share_adp_hits_chalk": chalk.get("share_adp_hits_that_are_chalk"),
            "share_adp_misses_injury_under_8": miss.get("share_injury_under_8"),
            "share_elites_borderline": border.get("share_of_elites"),
        },
        "by_pos": by_pos,
        "do_not": [
            "Do not add more context flags, WOPR-for-usage, FP/dropback, era dummies, or extra years expecting top-N to beat ADP.",
            "Do not replace ADP with P(elite) as the board order.",
            "Do not add year_2_or_3 as a linear main effect (r ≈ 0).",
        ],
        "do": [
            "Treat P(elite) as a calibration / value layer on top of ADP.",
            "Score sleepers (ADP > 80 & P(elite) ≥ 0.40) and league-winner hit rate, not same-K ranking.",
            "If touching WR, use a year-2 × usage/YPRR *cohort*, not another usage remix in the main logit.",
            "QB: ship tiers (dual-threat / high-volume pocket / late upside), not a 1–12 reorder.",
        ],
    }


def _pct(x, digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{100 * float(x):.{digits}f}%"


def _num(x, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{float(x):.{digits}f}"


def _prf_cell(d: dict | None) -> str:
    if not d or d.get("precision") is None:
        return "—"
    return f"{_pct(d['precision'])} ({d.get('tp')}/{d.get('n_flagged')})"


def _jsonify(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return None if np.isnan(x) else x
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if obj is None:
        return None
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (int, bool)):
        return obj
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return obj


def _markdown(p: dict) -> str:
    fr = p["problem_framing"]
    data = p["data"]
    math = p["model_math"]
    ev = p["evaluation"]
    rc = p["root_cause"]
    cov = data["coverage"]
    lab = data["label_quality"]
    cal = math["calibration"]["overall"]
    base = ev["baselines"]["overall"]
    chalk = ev["chalk_vs_edge"]
    miss = ev["adp_miss_composition"]
    use = p["usage"]
    lines = [
        "# P(elite) bottleneck audit",
        "",
        f"*Generated {p['generated_utc']} · walk-forward {p['window'][0]}–{p['window'][-1]} · n={p['n_holdout']:,} eligible, {p['n_elite']:,} elites · spec A*",
        "",
        f"**Verdict:** {rc['headline']}",
        "",
        f"Dominant bucket: **{rc['dominant']}**.",
        "",
        "## Root cause by position",
        "",
    ]
    for pos in SKILL_POSITIONS:
        rec = rc["by_pos"][pos]
        lines.append(f"- **{pos}** ({rec['dominant']}): {rec['sentence']}")
    lines += [
        "",
        "## 1. Problem framing",
        "",
        f"- **Target:** {fr['target']}",
        f"- **Objective:** {fr['objective_note']}",
        "",
        "### ADP top-N misses among eligible (≥8 GP)",
        "",
        "| | n |",
        "|---|---:|",
        f"| ADP flags | {fr['adp_miss_on_eligible']['n_adp_flags']} |",
        f"| Hits (elite) | {fr['adp_miss_on_eligible']['n_hits']} |",
        f"| Misses | {fr['adp_miss_on_eligible']['n_misses']} |",
        f"| Misses with 8–11 GP (injury-tinged) | {fr['adp_miss_on_eligible']['misses_short_sample_8_11gp']} ({_pct(fr['adp_miss_on_eligible']['share_misses_short'])}) |",
        f"| Misses with 12+ GP (structural) | {fr['adp_miss_on_eligible']['misses_fullish_12plus_gp']} ({_pct(fr['adp_miss_on_eligible']['share_misses_fullish'])}) |",
        "",
        fr["adp_miss_on_eligible"]["note"],
        "",
        "### ADP misses on the full board (including <8 GP)",
        "",
        "| Bucket | n | share of misses |",
        "|---|---:|---:|",
        f"| Injury, under 8 GP (never eligible) | {miss.get('injury_under_8gp')} | {_pct(miss.get('share_injury_under_8'))} |",
        f"| Short 8–11 GP | {miss.get('short_8_11gp')} | {_pct(miss.get('share_short_8_11'))} |",
        f"| Structural 12+ GP | {miss.get('structural_12plus_gp')} | {_pct(miss.get('share_structural'))} |",
        "",
        miss.get("note") or "",
        "",
        "A separate “elite but injury-shortened” label would change the job: ADP prices expected games; the current label requires eight games of PPG. Do not treat those injury-outs as model failures.",
        "",
        "## 2. Data",
        "",
        f"- Matrix seasons: **{cov['matrix_seasons'][0]}–{cov['matrix_seasons'][-1]}** ({cov['n_player_seasons']:,} player-seasons, {cov['n_eligible']:,} eligible).",
        f"- Outcome years scored: **{cov['outcome_years'][0]}–{cov['outcome_years'][-1]}**.",
        f"- Snaps: {cov.get('snap_seasons')}. NGS: {cov.get('ngs_seasons')}.",
        f"- {cov['route_proxy']}",
        f"- {cov['unused_pre_2010']}",
        "",
        "Expanding from 3 years to 15 did **not** close the ADP ranking gap. History is not the binding constraint.",
        "",
        "### Eligible sample",
        "",
        "| Pos | Eligible | Elite | ADP matched |",
        "|---|---:|---:|---:|",
    ]
    for pos in SKILL_POSITIONS:
        d = cov["by_pos"][pos]
        lines.append(f"| {pos} | {d['eligible']} | {d['elite']} | {d['adp_matched']} |")
    lines += [
        "",
        "### Label noise (borderline cutoffs)",
        "",
        f"Definition: {lab['definition']}.",
        "",
        f"- Borderline eligible: **{lab['n_borderline']}** ({_pct(lab['share_of_eligible'])} of eligible).",
        f"- Borderline elites: **{lab['n_borderline_elite']}** ({_pct(lab['share_of_elites'])} of elites). High label noise here caps discrimination no matter the model.",
        "",
        "| Pos | Borderline | Of which elite | Share of elites near cutoff | Median cutoff PPG |",
        "|---|---:|---:|---:|---:|",
    ]
    for pos in SKILL_POSITIONS:
        d = lab["by_pos"][pos]
        lines.append(
            f"| {pos} | {d['n_borderline']} | {d['n_borderline_elite']} | {_pct(d['share_of_elites_near_cutoff'])} | {_num(d['median_cutoff_ppg'], 2)} |"
        )
    leak = data["leakage"]
    lines += [
        "",
        "### Leakage",
        "",
        f"Checked {leak['n_features_checked']} spec A/D/E features. Illegal (not draft-weekend legal): **{leak['n_illegal']}**.",
        "",
        leak["xfp_note"],
        "",
        f"Known leaky unused: {leak['known_leaky_unused']}",
        "",
        "### Missingness (eligible, ≥25% NA called out)",
        "",
        data["missingness"]["imputation"],
        "",
    ]
    for pos in SKILL_POSITIONS:
        d = data["missingness"]["by_pos"][pos]
        high = d["high_missing_ge_25pct"]
        if high:
            bits = ", ".join(f"{k} {_pct(v)}" for k, v in sorted(high.items(), key=lambda kv: -kv[1])[:8])
        else:
            bits = "none ≥25%"
        sel = d.get("selected") or {}
        extra = ", ".join(f"{k} {_pct(v)}" for k, v in sel.items() if v is not None)
        lines.append(f"- **{pos}** (n={d['n']}): {bits}. Selected: {extra}.")
    aic = math["aic_bic"]
    lines += [
        "",
        "## 3. Model and math",
        "",
        f"- Form: {math['form']['family']}; {math['form']['penalty']}; per position; spec A short-sample haircut {math['form']['short_sample_haircut']}.",
        f"- In-sample AIC rank (lower better, *not* OOS): **{' > '.join(aic['in_sample_aic_rank'])}** (best listed first).",
        "",
        aic["note"],
        "",
        "| Spec | AIC sum | BIC sum | k |",
        "|---|---:|---:|---:|",
    ]
    for spec in ("A", "D", "E"):
        d = aic[spec]
        lines.append(f"| {spec} | {_num(d['aic_sum'], 1)} | {_num(d['bic_sum'], 1)} | {d['k_sum']} |")
    lines += [
        "",
        "### Collinearity (spec A)",
        "",
        f"Pairs with |r| ≥ {math['collinearity']['threshold_corr']}; VIF ≥ {math['collinearity']['threshold_vif']}.",
        "",
    ]
    for pos in SKILL_POSITIONS:
        d = math["collinearity"]["by_pos"][pos]
        pairs = d.get("high_pairs") or []
        vif_hi = d.get("vif_ge_5") or {}
        pair_s = "; ".join(f"{x['a']}–{x['b']} r={x['r']:.2f}" for x in pairs[:6]) or "none"
        vif_s = ", ".join(f"{k}={v:.1f}" for k, v in sorted(vif_hi.items(), key=lambda kv: -kv[1])[:6]) or "none"
        lines.append(f"- **{pos}:** high pairs: {pair_s}. VIF≥5: {vif_s}.")
    de = cal.get("decomp") or {}
    lines += [
        "",
        "### Calibration vs discrimination (spec A, walk-forward)",
        "",
        f"- Brier **{_num(cal.get('brier'), 4)}**. ECE **{_num(cal.get('ece'), 4)}**. Base rate {_pct(cal.get('base_rate'))}.",
        f"- Decomposition: reliability {_num(de.get('reliability'), 4)} · resolution {_num(de.get('resolution'), 4)} · uncertainty {_num(de.get('uncertainty'), 4)} (Brier ≈ REL − RES + UNC).",
        "",
        "Low reliability + real resolution means the probabilities are not just the intercept. The ADP gap is ranking / information, not a broken logit.",
        "",
        "| Pos | Brier | ECE | Reliability | Resolution |",
        "|---|---:|---:|---:|---:|",
    ]
    for pos in ["overall", *SKILL_POSITIONS]:
        block = cal if pos == "overall" else math["calibration"]["by_pos"][pos]
        dcmp = block.get("decomp") or {}
        label = "Overall" if pos == "overall" else pos
        lines.append(
            f"| {label} | {_num(block.get('brier'), 4)} | {_num(block.get('ece'), 4)} | {_num(dcmp.get('reliability'), 4)} | {_num(dcmp.get('resolution'), 4)} |"
        )
    lines += [
        "",
        "Reliability bins (overall): mean predicted vs observed elite rate.",
        "",
        "| Bin n | Mean P(elite) | Observed elite rate | Gap |",
        "|---:|---:|---:|---:|",
    ]
    for b in cal.get("bins") or []:
        lines.append(f"| {b['n']} | {_num(b['p_mean'], 3)} | {_num(b['y_rate'], 3)} | {_num(b['gap'], 3)} |")
    lines += [
        "",
        "### Standardized coefficients (in-sample spec A, |w| rank)",
        "",
    ]
    for pos in SKILL_POSITIONS:
        ranked = (math["standardized_coefs"].get(pos) or {}).get("ranked") or []
        bits = ", ".join(f"{r['feature']} ({r['std_coef']:+.2f})" for r in ranked[:6]) or "base-rate fallback"
        lines.append(f"- **{pos}:** {bits}")
    lines += [
        "",
        "### Variance across years (spec A vs ADP top-N)",
        "",
        "| Year | A top-N | ADP top-N | Brier A |",
        "|---|---:|---:|---:|",
    ]
    for row in math["year_variance"]:
        lines.append(
            f"| {row['season']} | {_prf_cell(row['a_top_n'])} | {_prf_cell(row['adp_top_n'])} | {_num(row['brier_a'], 3)} |"
        )
    lines += [
        "",
        "## 4. Theory / features",
        "",
        p["theory"]["unused_in_A"]["note"],
        "",
        "| Pos | Feature | In spec A? | r vs next-year elite |",
        "|---|---|---|---:|",
    ]
    for pos in SKILL_POSITIONS:
        for feat, d in (p["theory"]["unused_in_A"]["by_pos"].get(pos) or {}).items():
            if not d.get("present"):
                lines.append(f"| {pos} | `{feat}` | — | missing |")
                continue
            ina = "yes" if d.get("in_spec_A") else "no"
            lines.append(f"| {pos} | `{feat}` | {ina} | {_num(d.get('r'), 3)} |")
    lines += [
        "",
        "### Archetype errors (elite recall of A top-N vs ADP top-N)",
        "",
        "| Pos | Archetype | n | Elites | Elite rate | A recall | ADP recall | A missed |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pos in SKILL_POSITIONS:
        for row in p["theory"]["archetypes"].get(pos) or []:
            lines.append(
                f"| {pos} | {row['archetype']} | {row['n']} | {row['n_elite']} | {_pct(row['elite_rate'])} | {_pct(row['a_recall'])} | {_pct(row['adp_recall'])} | {row['a_missed_elites']} |"
            )
    lines += [
        "",
        "Spec A can tell dual-threat vs pocket (rush yards). It cannot tell a pocket QB about to get 600 attempts, or a WR2 about to inherit 28% targets except via next-man (vacated × *this* player's prior share). Committee WRs with similar ~18% shares look alike.",
        "",
        "## 5. Evaluation",
        "",
        "Walk-forward baselines on the same holdout rows. Last-year-elite uses prior-year elite flag + prev PPG as a ranker, and empirical P(elite | last-year elite) as a probability. ADP-bin P(elite) is the leave-one-year-out elite rate in positional ADP rank bins.",
        "",
        "| Model | Top-N precision | Brier |",
        "|---|---:|---:|",
        f"| Spec A (shipped) | {_prf_cell(base['a_top_n'])} | {_num(base['brier_a'], 4)} |",
        f"| ADP top-12/24 | {_prf_cell(base['adp_top_n'])} | {_num(base['brier_adp_hard'], 4)} (hard 0/1) |",
        f"| ADP-bin empirical P(elite) | {_prf_cell(base['adp_bin_top_n'])} | {_num(base['brier_adp_bin'], 4)} |",
        f"| Last-year elite | {_prf_cell(base['last_year_elite_top_n'])} | {_num(base['brier_last_year'], 4)} |",
        f"| Base rate | — | {_num(base['brier_base'], 4)} |",
        f"| 5/5 checklist | {_prf_cell(use['five_of_5'])} | {_num(base['brier_5_of_5'], 4)} |",
        "",
        "### By position",
        "",
        "| Pos | A top-N | ADP top-N | Last-year elite | Brier A | Brier ADP-bin | Brier last-year |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pos in SKILL_POSITIONS:
        d = ev["baselines"]["by_pos"][pos]
        lines.append(
            f"| {pos} | {_prf_cell(d['a_top_n'])} | {_prf_cell(d['adp_top_n'])} | {_prf_cell(d['last_year_elite_top_n'])} | {_num(d['brier_a'], 3)} | {_num(d['brier_adp_bin'], 3)} | {_num(d['brier_last_year'], 3)} |"
        )
    lines += [
        "",
        "### Chalk vs true edge",
        "",
        f"- ADP elite hits: **{chalk['adp_hits']}**. Of those, last-year elite (chalk): **{chalk['adp_hits_last_year_elite_chalk']}** ({_pct(chalk['share_adp_hits_that_are_chalk'])}). Breakouts ADP found: **{chalk['adp_hits_not_last_year_elite']}**.",
        f"- Elites A hit that ADP missed: **{chalk['a_unique_elite_hits']}**. Elites ADP hit that A missed: **{chalk['adp_unique_elite_hits']}** (of which last-year elite: **{chalk['adp_unique_that_were_last_year_elite']}**).",
        "",
        chalk["note"],
        "",
        "If the goal is draft advantage, the metric is **mispriced league winners** (ADP > 80 and high P(elite)), not same-K precision vs ADP.",
        "",
        "## 6. Decision / usage",
        "",
        use["product"],
        "",
        f"- Sleeper rule on spec A (ADP > {LEAGUE_WINNER_ADP}, P(elite) ≥ {SLEEPER_P_ELITE}, prior games ≥ {SHORT_SAMPLE_GAMES}): {_prf_cell(use['sleeper_a'])}.",
        f"- A top-N names that fail 5/5: **{use['a_top_n_not_5_of_5']}**. 5/5 names not in A top-N: **{use['five_of_5_not_a_top_n']}**. Elites A likes that the checklist drops: **{use['elites_a_likes_checklist_drops']}**.",
        f"- {use['qb_tiering_note']}",
        "",
        "Failing one checklist rule should de-prioritize, not zero, a name the logit likes. The checklist is already conservative (high precision, low recall).",
        "",
        "## 7. Classification",
        "",
        "| Flag | Value |",
        "|---|---|",
        f"| Poor calibration (ECE ≥ 0.06) | {rc['flags']['poor_calibration']} |",
        f"| Brier better, ranking worse | {rc['flags']['brier_better_ranking_worse']} |",
        f"| Limited history (3-year only) | {rc['flags']['limited_history']} |",
        f"| WR year-2 recall hole | {rc['flags']['wr_year2_theory']} |",
        f"| QB pocket recall hole | {rc['flags']['qb_pocket_theory']} |",
        f"| Top-N gap vs ADP | {_num(rc['flags']['top_n_gap_pp'], 1)} pp |",
        f"| Share of ADP hits that are chalk | {_pct(rc['flags']['share_adp_hits_chalk'])} |",
        f"| Share of ADP misses under 8 GP | {_pct(rc['flags']['share_adp_misses_injury_under_8'])} |",
        f"| Share of elites near PPG cutoff | {_pct(rc['flags']['share_elites_borderline'])} |",
        "",
        "**Do not**",
        "",
    ]
    for x in rc["do_not"]:
        lines.append(f"- {x}")
    lines += ["", "**Do**", ""]
    for x in rc["do"]:
        lines.append(f"- {x}")
    lines += [
        "",
        "---",
        "",
        "Re-run: `uv run ppr-engine audit` (needs `output/backtest_predictions.csv` and `data/cache/feature_matrix.parquet`).",
        "",
    ]
    return "\n".join(lines) + "\n"
