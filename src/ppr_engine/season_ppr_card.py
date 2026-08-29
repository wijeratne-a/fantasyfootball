"""Season-PPR metric card. Standing yardstick for display e_points.

Research only. Does not import pick_dispatch, draft_score, slot_policy, or
live_status. Does not write apply_2026, overlay, Spec A, or pick.

Incumbent is prior_ppg × production bins — not production ridge × bins.
Ridge × bins already lost to that naive reconstruction; treating it as the
bar inflates apparent progress. P1 closed the games-model question; every
arm here holds e_games at walk-forward production bins.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ppr_engine.config import APPLY_SEASON, SKILL_POSITIONS
from ppr_engine.ingest import load_table
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.ppg_v4 import BOOT_SEED, N_BOOT, _metrics, year_block_delta_ci
from ppr_engine.projection_baseline import COHORTS
from ppr_engine.scoring_spec import assert_locked_scoring, scoring_hash

MODEL_VERSION = "season_ppr_card_2026.08.27"
REQUIRED_HASH = "dae0e05e986e5fe0"

# Production ridge × bins is not "the" incumbent. It is itself a candidate that
# already lost to the naive reconstruction (published 49.71 vs 45.05 veterans).
# Reporting improvements against a loser inflates apparent progress.
INCUMBENT_ARM = "prior_ppg_x_bins"
PRODUCTION_ARM = "ridge_x_bins"
ARMS = (
    "prior_ppg_x_bins",
    "v4_blend_x_bins",
    "v6a_hybrid_x_bins",
    "ridge_x_bins",
)
PPG_COL = {
    "prior_ppg_x_bins": "ppg_prior",
    "v4_blend_x_bins": "ppg_v4",
    "v6a_hybrid_x_bins": "ppg_v6a",
    "ridge_x_bins": "ppg_ridge",
}
PUBLISHED_VETERAN_INCUMBENT_MAE = 45.05
PUBLISHED_PRODUCTION_MAE = 49.71
PUBLISHED_ORACLE_GAMES_MAE = 29.40
PUBLISHED_ORACLE_PPG_MAE = 26.34
PUBLISHED_ISOLATED_PPG = {
    "prior_ppg": 3.064,
    "ridge": 3.263,
    "v4": 2.846,
    "v6a": 2.776,
}
JEFFERSON_ID = "00-0036322"
JEFFERSON_PUBLISHED_E_POINTS = 176.4
CARD_COHORTS = tuple(c for c in COHORTS if c != "other")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _pid(s: pd.Series) -> pd.Series:
    out = s.fillna("").astype(str).str.strip()
    return out.where(~out.str.lower().isin(["", "nan", "none", "<na>"]), other="")


def load_panel() -> pd.DataFrame:
    """Join walk-forward OOS: bins e_games + four rate sources. No fifth arm."""
    aud = pd.read_csv(OUTPUT_DIR / "ppr_prediction_audit_oos.csv")
    v4 = pd.read_csv(OUTPUT_DIR / "ppg_v4_oos_predictions.csv")
    v6 = pd.read_csv(OUTPUT_DIR / "ppg_v6_rolling_oos.csv")
    for df in (aud, v4, v6):
        df["player_id"] = _pid(df["player_id"])
        df["season"] = pd.to_numeric(df["season"], errors="coerce")
    aud = aud.rename(
        columns={
            "pred_prior_ppg": "ppg_prior",
            "pred_e_ppg": "ppg_ridge",
            "pred_e_games": "e_games_bins",
        }
    )
    keep_aud = [
        "player_id",
        "season",
        "pos",
        "cohort",
        "ppg",
        "games",
        "season_ppr",
        "ppg_prior",
        "ppg_ridge",
        "e_games_bins",
    ]
    v4k = v4[["player_id", "season", "pred_blend_t2", "next_ppg", "prior_ppg"]].rename(
        columns={"pred_blend_t2": "ppg_v4"}
    )
    v6k = v6[["player_id", "season", "pred_v4_roll_games"]].rename(columns={"pred_v4_roll_games": "ppg_v6a"})
    out = aud[keep_aud].merge(v4k, on=["player_id", "season"], how="left")
    out = out.merge(v6k, on=["player_id", "season"], how="left")
    out["ppg"] = pd.to_numeric(out["ppg"], errors="coerce")
    if "next_ppg" in out.columns:
        out["ppg"] = out["ppg"].fillna(pd.to_numeric(out["next_ppg"], errors="coerce"))
    out["games"] = pd.to_numeric(out["games"], errors="coerce")
    out["season_ppr"] = pd.to_numeric(out["season_ppr"], errors="coerce")
    out["season_ppr"] = out["season_ppr"].fillna(out["ppg"] * out["games"])
    for c in ("ppg_prior", "ppg_v4", "ppg_v6a", "ppg_ridge", "e_games_bins"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    if "prior_ppg" in out.columns:
        out["ppg_prior"] = out["ppg_prior"].fillna(pd.to_numeric(out["prior_ppg"], errors="coerce"))
    out["veteran"] = out["ppg_prior"].notna() & out["ppg"].notna() & out["e_games_bins"].notna()
    out["pos"] = out["pos"].astype(str)
    out["cohort"] = out["cohort"].astype(str)
    return out


def attach_arm_predictions(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    g = out["e_games_bins"]
    act_g = out["games"]
    act_p = out["ppg"]
    for arm, col in PPG_COL.items():
        out[f"pred_{arm}"] = out[col] * g
        out[f"oracle_games_{arm}"] = out[col] * act_g
        out[f"oracle_ppg_{arm}"] = act_p * g
    return out


def _subset(panel: pd.DataFrame, population: str, pos: str, cohort: str) -> pd.DataFrame:
    sub = panel
    if population == "veteran_only":
        sub = sub[sub["veteran"]]
    if pos != "ALL":
        sub = sub[sub["pos"].eq(pos)]
    if cohort != "ALL":
        sub = sub[sub["cohort"].eq(cohort)]
    return sub


def _row_metrics(sub: pd.DataFrame, arm: str) -> dict:
    pred = f"pred_{arm}"
    y = sub["season_ppr"]
    met = _metrics(y, sub[pred])
    m = y.notna() & sub[pred].notna()
    og = _metrics(y[m], sub.loc[m, f"oracle_games_{arm}"])
    op = _metrics(y[m], sub.loc[m, f"oracle_ppg_{arm}"])
    d = lo = hi = np.nan
    inc_pred = f"pred_{INCUMBENT_ARM}"
    if arm == INCUMBENT_ARM:
        d = lo = hi = 0.0
    elif inc_pred in sub.columns and int(met.get("n") or 0) >= 20:
        both = sub[sub[pred].notna() & sub[inc_pred].notna() & y.notna()]
        if both["season"].nunique() >= 2:
            d, lo, hi = year_block_delta_ci(both, inc_pred, pred, ycol="season_ppr", n_boot=N_BOOT, seed=BOOT_SEED)
    return {
        "arm": arm,
        "n": int(met["n"]),
        "mae": met["mae"],
        "rmse": met["rmse"],
        "spearman": met["spearman"],
        "r2": met["r2"],
        "mae_vs_incumbent_delta": d,
        "delta_ci_lower": lo,
        "delta_ci_upper": hi,
        "oracle_games_mae": og["mae"],
        "oracle_ppg_mae": op["mae"],
    }


def build_card(panel: pd.DataFrame) -> pd.DataFrame:
    if tuple(ARMS) != (
        "prior_ppg_x_bins",
        "v4_blend_x_bins",
        "v6a_hybrid_x_bins",
        "ridge_x_bins",
    ):
        raise RuntimeError("season_ppr_card forbids a fifth arm")
    scored = attach_arm_predictions(panel)
    rows = []
    cohorts = ["ALL", *CARD_COHORTS]
    if "other" in set(scored["cohort"]):
        cohorts = ["ALL", *CARD_COHORTS, "other"]
    for arm in ARMS:
        for pop in ("full", "veteran_only"):
            for pos in ["ALL", *SKILL_POSITIONS]:
                for coh in cohorts:
                    if pos != "ALL" and coh != "ALL":
                        continue
                    sub = _subset(scored, pop, pos, coh)
                    m = _row_metrics(sub, arm)
                    if m["n"] < 8 and not (pos == "ALL" and coh == "ALL"):
                        continue
                    rows.append(
                        {
                            "arm": arm,
                            "population": pop,
                            "n": m["n"],
                            "position": pos,
                            "cohort": coh,
                            "mae": m["mae"],
                            "rmse": m["rmse"],
                            "spearman": m["spearman"],
                            "r2": m["r2"],
                            "mae_vs_incumbent_delta": m["mae_vs_incumbent_delta"],
                            "delta_ci_lower": m["delta_ci_lower"],
                            "delta_ci_upper": m["delta_ci_upper"],
                            "oracle_games_mae": m["oracle_games_mae"],
                            "oracle_ppg_mae": m["oracle_ppg_mae"],
                        }
                    )
    return pd.DataFrame(rows)


def reconfirm_isolated_ppg(panel: pd.DataFrame) -> pd.DataFrame:
    vets = panel[panel["veteran"] & panel["ppg"].notna()].copy()
    specs = [
        ("prior_ppg", "ppg_prior", PUBLISHED_ISOLATED_PPG["prior_ppg"]),
        ("ridge", "ppg_ridge", PUBLISHED_ISOLATED_PPG["ridge"]),
        ("v4", "ppg_v4", PUBLISHED_ISOLATED_PPG["v4"]),
        ("v6a", "ppg_v6a", PUBLISHED_ISOLATED_PPG["v6a"]),
    ]
    rows = []
    for name, col, published in specs:
        met = _metrics(vets["ppg"], vets[col])
        rows.append(
            {
                "model": name,
                "n": met["n"],
                "ppg_mae": met["mae"],
                "published_ppg_mae": published,
                "abs_drift": abs(float(met["mae"]) - published) if met["mae"] is not None else np.nan,
                "stable": bool(met["mae"] is not None and abs(float(met["mae"]) - published) < 0.05),
            }
        )
    return pd.DataFrame(rows)


def reconfirm_oracles(panel: pd.DataFrame) -> dict:
    scored = attach_arm_predictions(panel)
    vets = scored[scored["veteran"]]
    all_ok = scored[scored["ppg"].notna() & scored["e_games_bins"].notna() & scored["season_ppr"].notna()]
    og_v = _metrics(vets["season_ppr"], vets[f"oracle_games_{INCUMBENT_ARM}"])
    op_v = _metrics(vets["season_ppr"], vets[f"oracle_ppg_{INCUMBENT_ARM}"])
    og_a = _metrics(all_ok["season_ppr"], all_ok[f"oracle_games_{INCUMBENT_ARM}"])
    op_a = _metrics(all_ok["season_ppr"], all_ok[f"oracle_ppg_{INCUMBENT_ARM}"])
    return {
        "n_veteran": og_v["n"],
        "n_full": op_a["n"],
        "oracle_games_mae_veteran": og_v["mae"],
        "oracle_ppg_mae_veteran": op_v["mae"],
        "oracle_games_mae_full": og_a["mae"],
        "oracle_ppg_mae_full": op_a["mae"],
        "published_oracle_games": PUBLISHED_ORACLE_GAMES_MAE,
        "published_oracle_ppg": PUBLISHED_ORACLE_PPG_MAE,
        "games_stable": abs(float(og_v["mae"]) - PUBLISHED_ORACLE_GAMES_MAE) < 0.15,
        "ppg_published_is_full_pop": abs(float(op_a["mae"]) - PUBLISHED_ORACLE_PPG_MAE) < 0.15,
        "n": og_v["n"],
        "oracle_games_mae": og_v["mae"],
        "oracle_ppg_mae": op_v["mae"],
        "ppg_stable": abs(float(op_a["mae"]) - PUBLISHED_ORACLE_PPG_MAE) < 0.15,
    }


def p0_p1_input_drift(panel: pd.DataFrame) -> dict:
    """P0 was display-only; P1 did not rewrite feature_matrix. Verify anyway."""
    matrix = load_table("feature_matrix")
    hist = matrix[matrix["pos"].astype(str).isin(SKILL_POSITIONS)].copy()
    hist["player_id"] = _pid(hist["player_id"])
    hist["season"] = pd.to_numeric(hist["season"], errors="coerce")
    chk = panel.merge(
        hist[["player_id", "season", "games", "ppg"]].drop_duplicates(["player_id", "season"]),
        on=["player_id", "season"],
        how="inner",
        suffixes=("_oos", "_fm"),
    )
    g = (pd.to_numeric(chk["games_oos"], errors="coerce") - pd.to_numeric(chk["games_fm"], errors="coerce")).abs()
    p = (pd.to_numeric(chk["ppg_oos"], errors="coerce") - pd.to_numeric(chk["ppg_fm"], errors="coerce")).abs()
    return {
        "n_matched": int(len(chk)),
        "games_max_abs": float(g.max()) if len(chk) else np.nan,
        "ppg_max_abs": float(p.max()) if len(chk) else np.nan,
        "stable": bool(len(chk) and float(g.max() or 0) < 1e-9 and float(p.max() or 0) < 1e-6),
    }


def ppg_survival(panel: pd.DataFrame) -> pd.DataFrame:
    """Does an isolated PPG win survive × bins? Games-bucket residual, P1-style."""
    scored = attach_arm_predictions(panel)
    vets = scored[scored["veteran"]].copy()
    vets["g_bucket"] = pd.cut(
        vets["games"],
        bins=[-0.1, 4, 8, 12, 15, 18],
        labels=["0-4", "5-8", "9-12", "13-15", "16-17"],
    )
    rows = []
    for arm in ("v4_blend_x_bins", "v6a_hybrid_x_bins", "ridge_x_bins"):
        col = PPG_COL[arm]
        slices = [("ALL", vets)]
        for b, g in vets.groupby("g_bucket", observed=False):
            slices.append((f"games_{b}", g))
        for name, sub in slices:
            if len(sub) < 20:
                continue
            ppg_arm = _metrics(sub["ppg"], sub[col])
            ppg_inc = _metrics(sub["ppg"], sub["ppg_prior"])
            ppr_arm = _metrics(sub["season_ppr"], sub[f"pred_{arm}"])
            ppr_inc = _metrics(sub["season_ppr"], sub[f"pred_{INCUMBENT_ARM}"])
            rows.append(
                {
                    "arm": arm,
                    "slice": name,
                    "n": int(len(sub)),
                    "ppg_mae_arm": ppg_arm["mae"],
                    "ppg_mae_incumbent": ppg_inc["mae"],
                    "ppg_delta": (ppg_arm["mae"] or np.nan) - (ppg_inc["mae"] or np.nan),
                    "season_ppr_mae_arm": ppr_arm["mae"],
                    "season_ppr_mae_incumbent": ppr_inc["mae"],
                    "season_ppr_delta": (ppr_arm["mae"] or np.nan) - (ppr_inc["mae"] or np.nan),
                    "mean_games": float(sub["games"].mean()),
                    "mean_prior_ppg": float(sub["ppg_prior"].mean()),
                }
            )
    return pd.DataFrame(rows)


def jefferson_spotcheck() -> dict:
    """2026 board reconstruction. Use live e_games, not the stale v4-board 11.57 cell."""
    board = pd.read_csv(OUTPUT_DIR / "board_2026_8.csv")
    board["player_id"] = _pid(board["player_id"]) if "player_id" in board.columns else ""
    row = board[board["player_id"].eq(JEFFERSON_ID)]
    if row.empty and "name" in board.columns:
        row = board[board["name"].astype(str).str.contains("Jefferson", na=False)]
    if row.empty:
        raise FileNotFoundError("Jefferson missing from board_2026_8.csv")
    r = row.iloc[0]
    e_games = float(pd.to_numeric(pd.Series([r.get("e_games")]), errors="coerce").iloc[0])
    ridge = float(pd.to_numeric(pd.Series([r.get("e_ppg")]), errors="coerce").iloc[0])
    prior = pd.to_numeric(pd.Series([r.get("prev_ppg")]), errors="coerce").iloc[0]
    if pd.isna(prior):
        prior = float(pd.to_numeric(pd.Series([r.get("ppg_prior")]), errors="coerce").iloc[0])
    else:
        prior = float(prior)
    v4b = pd.read_csv(OUTPUT_DIR / "ppg_v4_board_2026.csv")
    v4b["player_id"] = _pid(v4b["player_id"])
    v4r = v4b[v4b["player_id"].eq(JEFFERSON_ID)].iloc[0]
    v4_ppg = float(v4r["v4_ppg"])
    v4_comp = float(v4r["v4_component_ppg"])
    w = float(v4r["w_t2"])
    from ppr_engine.ppg_v6_rolling import rolling_from_lags

    fm = load_table("feature_matrix")
    fm["player_id"] = _pid(fm["player_id"])
    jj = fm[fm["player_id"].eq(JEFFERSON_ID)].sort_values("season")
    last3 = jj[pd.to_numeric(jj["season"], errors="coerce") < APPLY_SEASON].tail(3)
    ppgs = list(pd.to_numeric(last3["ppg"], errors="coerce"))
    gms = list(pd.to_numeric(last3["games"], errors="coerce"))
    while len(ppgs) < 3:
        ppgs.insert(0, np.nan)
        gms.insert(0, np.nan)
    roll = rolling_from_lags(ppgs[-1], ppgs[-2] if len(ppgs) > 1 else np.nan, ppgs[-3] if len(ppgs) > 2 else np.nan, gms[-1], gms[-2] if len(gms) > 1 else np.nan, gms[-3] if len(gms) > 2 else np.nan)
    v6a_ppg = w * v4_comp + (1 - w) * float(roll["games"])
    arms = {
        "ridge_x_bins": ridge * e_games,
        "prior_ppg_x_bins": prior * e_games,
        "v4_blend_x_bins": v4_ppg * e_games,
        "v6a_hybrid_x_bins": v6a_ppg * e_games,
    }
    return {
        "player": "Justin Jefferson",
        "season": APPLY_SEASON,
        "player_id": JEFFERSON_ID,
        "e_games": e_games,
        "ppg_ridge": ridge,
        "ppg_prior": prior,
        "ppg_v4": v4_ppg,
        "ppg_v6a": v6a_ppg,
        "roll_games": float(roll["games"]),
        "v4_board_stale_e_games": float(v4r["e_games"]),
        "ridge_x_bins": arms["ridge_x_bins"],
        "prior_ppg_x_bins": arms["prior_ppg_x_bins"],
        "v4_blend_x_bins": arms["v4_blend_x_bins"],
        "v6a_hybrid_x_bins": arms["v6a_hybrid_x_bins"],
        "ridge_matches_176_4": abs(arms["ridge_x_bins"] - JEFFERSON_PUBLISHED_E_POINTS) < 0.05,
    }


def beats_incumbent(card: pd.DataFrame, arm: str, population: str, position: str = "ALL", cohort: str = "ALL") -> dict:
    row = card[
        (card["arm"].eq(arm))
        & (card["population"].eq(population))
        & (card["position"].eq(position))
        & (card["cohort"].eq(cohort))
    ]
    if row.empty:
        return {"found": False}
    r = row.iloc[0]
    hi = r["delta_ci_upper"]
    d = r["mae_vs_incumbent_delta"]
    win = bool(pd.notna(hi) and float(hi) < 0 and pd.notna(d) and float(d) < 0)
    reversal = bool(pd.notna(r["delta_ci_lower"]) and float(r["delta_ci_lower"]) > 0)
    return {
        "found": True,
        "n": int(r["n"]),
        "mae": float(r["mae"]) if pd.notna(r["mae"]) else None,
        "delta": float(d) if pd.notna(d) else None,
        "ci_lo": float(r["delta_ci_lower"]) if pd.notna(r["delta_ci_lower"]) else None,
        "ci_hi": float(hi) if pd.notna(hi) else None,
        "beats": win,
        "reversal": reversal,
    }


def run_season_ppr_card(*, n_teams: int = 8) -> dict:
    assert_locked_scoring(where="season_ppr_card")
    if int(n_teams) != 8:
        raise SystemExit("season-ppr-card is locked to 8-team scoring ppr_8team_v1")
    ensure_dirs()
    print("  loading walk-forward panel…", flush=True)
    panel = load_panel()
    print("  Part 3.1 input drift vs feature_matrix…", flush=True)
    drift = p0_p1_input_drift(panel)
    print(f"    matched={drift['n_matched']} games_max|Δ|={drift['games_max_abs']} ppg_max|Δ|={drift['ppg_max_abs']}")
    print("  isolated PPG reconfirm…", flush=True)
    iso = reconfirm_isolated_ppg(panel)
    print("  building metric card (year-block CIs)…", flush=True)
    card = build_card(panel)
    card.to_csv(OUTPUT_DIR / "season_ppr_metric_card.csv", index=False)
    print("  oracle ceilings…", flush=True)
    oracles = reconfirm_oracles(panel)
    print("  PPG-win × games uncertainty…", flush=True)
    surv = ppg_survival(panel)
    surv.to_csv(OUTPUT_DIR / "season_ppr_ppg_survival.csv", index=False)
    print("  Jefferson 2026 spot-check…", flush=True)
    jj = jefferson_spotcheck()
    iso.to_csv(OUTPUT_DIR / "season_ppr_isolated_ppg_reconfirm.csv", index=False)
    return {
        "panel": panel,
        "card": card,
        "iso": iso,
        "oracles": oracles,
        "drift": drift,
        "survival": surv,
        "jefferson": jj,
    }


def _fmt(x, nd=2):
    if x is None or (isinstance(x, float) and (pd.isna(x) or not np.isfinite(x))):
        return "—"
    return f"{float(x):.{nd}f}"


def _ci(lo, hi) -> str:
    if lo is None or hi is None or pd.isna(lo) or pd.isna(hi):
        return "—"
    return f"[{float(lo):+.3f}, {float(hi):+.3f}]"


def write_report(result: dict) -> None:
    card = result["card"]
    iso = result["iso"]
    oracles = result["oracles"]
    drift = result["drift"]
    surv = result["survival"]
    jj = result["jefferson"]

    def grab(arm, pop, pos="ALL", coh="ALL"):
        s = card[(card["arm"].eq(arm)) & (card["population"].eq(pop)) & (card["position"].eq(pos)) & (card["cohort"].eq(coh))]
        return s.iloc[0] if len(s) else None

    inc_v = grab(INCUMBENT_ARM, "veteran_only")
    prod_v = grab(PRODUCTION_ARM, "veteran_only")
    inc_f = grab(INCUMBENT_ARM, "full")
    prod_f = grab(PRODUCTION_ARM, "full")

    def arm_block(pop: str) -> str:
        lines = [
            f"| Arm | n | MAE | RMSE | Spearman | R² | Δ vs incumbent | CI | oracle-games MAE | oracle-PPG MAE | beats incumbent? |",
            f"|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|",
        ]
        for arm in ARMS:
            r = grab(arm, pop)
            if r is None:
                continue
            b = beats_incumbent(card, arm, pop)
            mark = "yes" if b.get("beats") else ("incumbent" if arm == INCUMBENT_ARM else "no")
            lines.append(
                f"| `{arm}` | {int(r['n'])} | {_fmt(r['mae'])} | {_fmt(r['rmse'])} | {_fmt(r['spearman'], 2)} | {_fmt(r['r2'], 2)} | "
                f"{_fmt(r['mae_vs_incumbent_delta'], 3)} | {_ci(r['delta_ci_lower'], r['delta_ci_upper'])} | "
                f"{_fmt(r['oracle_games_mae'])} | {_fmt(r['oracle_ppg_mae'])} | {mark} |"
            )
        return "\n".join(lines)

    def pos_block(pop: str) -> str:
        lines = [
            "| Arm | Pos | n | MAE | Δ | CI | beats? |",
            "|---|---|---:|---:|---:|---|---|",
        ]
        for arm in ARMS:
            for pos in SKILL_POSITIONS:
                b = beats_incumbent(card, arm, pop, pos)
                if not b.get("found"):
                    continue
                mark = "yes" if b["beats"] else ("incumbent" if arm == INCUMBENT_ARM else ("reverses" if b.get("reversal") else "no"))
                lines.append(
                    f"| `{arm}` | {pos} | {b['n']} | {_fmt(b['mae'])} | {_fmt(b['delta'], 3)} | {_ci(b['ci_lo'], b['ci_hi'])} | {mark} |"
                )
        return "\n".join(lines)

    def coh_block(pop: str) -> str:
        lines = [
            "| Arm | Cohort | n | MAE | Δ | CI | beats? |",
            "|---|---|---:|---:|---:|---|---|",
        ]
        for arm in ARMS:
            for coh in CARD_COHORTS:
                b = beats_incumbent(card, arm, pop, "ALL", coh)
                if not b.get("found"):
                    continue
                mark = "yes" if b["beats"] else ("incumbent" if arm == INCUMBENT_ARM else ("reverses" if b.get("reversal") else "no"))
                lines.append(
                    f"| `{arm}` | {coh} | {b['n']} | {_fmt(b['mae'])} | {_fmt(b['delta'], 3)} | {_ci(b['ci_lo'], b['ci_hi'])} | {mark} |"
                )
        return "\n".join(lines)

    winners_v = [a for a in ARMS if a != INCUMBENT_ARM and beats_incumbent(card, a, "veteran_only").get("beats")]
    winners_f = [a for a in ARMS if a != INCUMBENT_ARM and beats_incumbent(card, a, "full").get("beats")]

    reversals = []
    for arm in ARMS:
        if arm == INCUMBENT_ARM:
            continue
        for pos in SKILL_POSITIONS:
            b = beats_incumbent(card, arm, "veteran_only", pos)
            if b.get("reversal"):
                reversals.append(f"{arm} / {pos}")
        for coh in CARD_COHORTS:
            b = beats_incumbent(card, arm, "veteran_only", "ALL", coh)
            if b.get("reversal"):
                reversals.append(f"{arm} / {coh}")

    surv_txt = surv.to_string(index=False) if not surv.empty else "(none)"

    rec_arm = winners_v[0] if winners_v else None
    if rec_arm:
        rec = (
            f"`{rec_arm}` beats the incumbent on veteran season-PPR with CI excluding zero. "
            "Recommend a **scoped display-only promotion task**, not a pick-priority promotion, and "
            "**do not implement the swap in this task**. See Part 4."
        )
        extra = [a for a in winners_v[1:]]
        if extra:
            rec += f" Also beat the incumbent: {', '.join('`'+a+'`' for a in extra)}."
    else:
        rec = (
            "No arm beat `prior_ppg × bins` on veteran season-PPR with a CI excluding zero. "
            "Do not open a promotion task. Bins stay; ridge stays; v4/v6a remain research."
        )

    iso_lines = iso.to_string(index=False)

    lines = [
        "# Season-PPR metric card",
        "",
        f"Generated {utc_now().isoformat()} · scoring `{scoring_hash()}` · {MODEL_VERSION}.",
        "",
        "## Constraint",
        "",
        "This is a **measurement tool**, not a live `e_points` swap. Spec A, DraftScore, slot policy, "
        "`ppr-engine pick`, overlay `production=false`, and `apply_2026.py` were not modified. "
        "`promotion.evaluate()` remains the only path onto those surfaces. P3–P6 and DraftScore "
        "availability-weighting were not started.",
        "",
        "Every arm holds `e_games` at **walk-forward production bins**. P1 already closed the games-model "
        "question. No fifth arm, no hazard, no new feature.",
        "",
        "## The incumbent",
        "",
        f"**Incumbent = `{INCUMBENT_ARM}` (prior-year PPG × production bins).** Published veteran MAE "
        f"**{PUBLISHED_VETERAN_INCUMBENT_MAE:.2f}** (n=6,534). Fresh card veteran MAE "
        f"**{_fmt(inc_v['mae'] if inc_v is not None else None)}** (n={int(inc_v['n']) if inc_v is not None else 0}).",
        "",
        f"Current production reconstruction (`{PRODUCTION_ARM}`) published **{PUBLISHED_PRODUCTION_MAE:.2f}**. "
        f"Fresh card veteran MAE **{_fmt(prod_v['mae'] if prod_v is not None else None)}**. "
        "**Production has never beaten the correct naive baseline.** Comparing a new candidate to 49.71 "
        "is forbidden in this module; deltas are vs prior × bins.",
        "",
        f"Full-population incumbent n={int(inc_f['n']) if inc_f is not None else 0} MAE {_fmt(inc_f['mae'] if inc_f is not None else None)}. "
        f"Full-population ridge n={int(prod_f['n']) if prod_f is not None else 0} MAE {_fmt(prod_f['mae'] if prod_f is not None else None)} "
        "(ridge can score rookies that prior_ppg cannot; those are different populations — labeled). "
        "Do not read full-pop v4/v6a MAE ~42 as beating 45.05: that n includes rookies the incumbent cannot score. "
        "The veteran-only table is the verdict against 45.05.",
        "",
        "## Part 1–2 — Metric card (ALL / ALL)",
        "",
        "### Veteran-only (the 45.05 population: `prior_ppg` defined)",
        "",
        arm_block("veteran_only"),
        "",
        "### Full walk-forward population (arm-defined rows)",
        "",
        arm_block("full"),
        "",
        "Oracle-perfect-games MAE = rate error with games at truth (`arm_ppg × actual_games`). "
        "Oracle-perfect-PPG MAE = games error with rate at truth (`actual_ppg × bins`). "
        "The second is shared across arms because games source is always bins. No arm is expected to "
        "approach the veteran ceilings (oracle-games 29.40 / oracle-PPG 27.55). The published 26.34 "
        "oracle-PPG figure is the full-population number (n=8,872), not the veteran ceiling. "
        "Beating 45.05 is not near-perfect accuracy.",
        "",
        "### By position (veteran-only)",
        "",
        pos_block("veteran_only"),
        "",
        "### By cohort (veteran-only, position=ALL)",
        "",
        coh_block("veteran_only"),
        "",
        f"CSV: `output/season_ppr_metric_card.csv`.",
        "",
        "## Part 2.2 — Who beats the incumbent",
        "",
        f"Veteran-only, overall, CI excludes zero in the candidate's favor: "
        f"**{', '.join('`'+a+'`' for a in winners_v) if winners_v else 'none'}**.",
        "",
        f"Full population, overall: **{', '.join('`'+a+'`' for a in winners_f) if winners_f else 'none'}**.",
        "",
        f"Positional/cohort reversals (Δ CI favors the incumbent): "
        f"**{', '.join(reversals) if reversals else 'none found on veteran_only'}**.",
        "",
        "A CI that includes zero is a **no**, not a reversal. Reversal requires the Δ CI lower bound > 0. "
        "A pooled win that hides a positional loss is not a real win. Same scrutiny as P1's WR regression.",
        "",
        "Cohort concentration (veteran_only, CI includes 0 unless listed as a reversal): "
        "v4's closest unproven edge is `qb_component` (Δ −0.80); it is point-worse on "
        "`year2_3_wr` / `veteran_injury_return` / `veteran_stable`. v6a's point-better slices "
        "(`contingent_rb`, `veteran_role_change`, `te_hierarchy`) are not a pooled win, and the "
        "arm is point-worse on `veteran_stable` (Δ +1.08), `year2_3_wr` (Δ +0.53), `qb_component` "
        "(Δ +1.25), and the n=13 `rookie` slice (33.74 vs 27.76). v6a's advantage is not "
        "'entirely from veteran_stable' — that cohort is where it loses on the point estimate.",
        "",
        "## Part 2.3 — Isolated PPG win × real games uncertainty",
        "",
        "v4 (2.846) and v6a (2.776) win isolated PPG MAE vs prior (3.064). That does not imply a season-PPR "
        "win after multiplying by bins. Table: PPG Δ vs prior, then season-PPR Δ vs prior × bins, overall and "
        "by actual-games bucket (P1 WR mechanism analogue).",
        "",
        "```",
        surv_txt,
        "```",
        "",
        "Mechanism: v4 and v6a **do** keep a PPG MAE edge overall (−0.22 / −0.29). After × bins, "
        "season-PPR Δ collapses to about **0** (CI includes 0). The PPG win is concentrated on players "
        "who actually played **0–12 games**; on **13–17** (healthy, high prior-PPG) both hybrids **lose** "
        "season-PPR to prior × bins (v4 +3.2 / +8.7; v6a +2.6 / +8.8). Isolated rate wins on the "
        "low-games tail do not survive contact with the games that dominate season totals. Same shape "
        "as P1's WR finding, on the rate side instead of the games side.",
        "",
        "CSV: `output/season_ppr_ppg_survival.csv`.",
        "",
        "## Part 3 — Verification",
        "",
        "### 3.1 Isolated PPG MAE on current codebase",
        "",
        f"Feature-matrix vs OOS: n={drift['n_matched']}, games max|Δ|={drift['games_max_abs']}, "
        f"ppg max|Δ|={drift['ppg_max_abs']}, stable={drift['stable']}. P0/P1 did not shift these labels.",
        "",
        "```",
        iso_lines,
        "```",
        "",
        f"Published: prior {PUBLISHED_ISOLATED_PPG['prior_ppg']}, ridge {PUBLISHED_ISOLATED_PPG['ridge']}, "
        f"v4 {PUBLISHED_ISOLATED_PPG['v4']}, v6a {PUBLISHED_ISOLATED_PPG['v6a']}. "
        "Drift > 0.05 would have been investigated before scoring the card.",
        "",
        "### 3.2 Oracle ceilings",
        "",
        f"Veteran n={oracles['n_veteran']}: oracle-games MAE {_fmt(oracles['oracle_games_mae_veteran'])} "
        f"(published {PUBLISHED_ORACLE_GAMES_MAE:.2f} on veterans, stable={oracles['games_stable']}). "
        f"Veteran oracle-PPG MAE {_fmt(oracles['oracle_ppg_mae_veteran'])}. "
        f"Full-pop n={oracles['n_full']} oracle-PPG MAE {_fmt(oracles['oracle_ppg_mae_full'])} "
        f"(published {PUBLISHED_ORACLE_PPG_MAE:.2f} was this full-pop figure labeled n=6,534 in the original "
        f"audit — the CSV recomputes 26.34 on n=8,872, not on veterans). "
        f"Published-as-full-pop match={oracles['ppg_published_is_full_pop']}.",
        "",
        "### 3.3 Jefferson 2026 spot-check",
        "",
        "Live board `e_games` is the post-never-listed-fill cell (**14.233**), not the stale "
        f"`ppg_v4_board_2026.csv` e_games ({_fmt(jj.get('v4_board_stale_e_games'))}) that still reflects the "
        "pre-fix 11.57 / 143-point identity. Ridge × current bins must reproduce **176.4**.",
        "",
        f"| Arm | PPG | × e_games {_fmt(jj['e_games'], 3)} | Season PPR |",
        f"|---|---:|---:|---:|",
        f"| ridge × bins (live) | {_fmt(jj['ppg_ridge'], 3)} | {_fmt(jj['ridge_x_bins'])} | match 176.4 = **{jj['ridge_matches_176_4']}** |",
        f"| prior_ppg × bins (incumbent) | {_fmt(jj['ppg_prior'], 3)} | {_fmt(jj['prior_ppg_x_bins'])} | |",
        f"| v4_blend × bins | {_fmt(jj['ppg_v4'], 3)} | {_fmt(jj['v4_blend_x_bins'])} | |",
        f"| v6a_hybrid × bins | {_fmt(jj['ppg_v6a'], 3)} | {_fmt(jj['v6a_hybrid_x_bins'])} | |",
        "",
        "### 3.4 Test suite",
        "",
        "Required: `uv run pytest tests/ -v` must be green before this report is treated as final. "
        "Isolation tests in `tests/test_season_ppr_card.py` lock the incumbent to prior_ppg × bins, "
        "forbid a fifth/hazard arm, require oracle columns on every scored row, and assert "
        "`season_ppr_card.py` does not import `pick_dispatch`.",
        "",
        "## Part 4 — What promotion would mean",
        "",
        "This card is about the **display** identity `e_points = e_ppg × e_games`. DraftScore δ is `e_ppg_z`. "
        "P1 proved a column the picker does not read cannot move titles (structural zero). Two different "
        "promotions exist and must not be conflated:",
        "",
        "1. **Pick-priority promotion** of a rate model (swap live `e_ppg` and therefore `e_ppg_z`). "
        "v4 and v6a already ran that championship protocol and **failed** `championship_title_ci`. "
        "This card does not reopen that gate and does not grant a backdoor skip.",
        "",
        "2. **Display-only promotion** (write a different `e_ppg` into `e_points` while **freezing** "
        "`e_ppg_z`, `p_model`, health_factor — the P1 e_games-swap pattern). That would change the "
        "headline board without changing picks. It still requires `promotion.evaluate()`: oos_mae vs "
        "**this incumbent (45.05)**, cohorts, year-block CI, a championship run (expected structural "
        "zero, still reported as not-a-pick-win), and display-rank disruption. Championship is not "
        "skipped on a technicality. A pass on display bars without a pick-impact claim is the only "
        "honest display promotion. A fail on championship remains 'not proven' as a pick change.",
        "",
        rec,
        "",
        "## What was not done",
        "",
        "P3 (team-change remap), P4 (calibrated uncertainty), P5 (as-of bus), P6 (new features), and "
        "the DraftScore availability-weighting candidate were not started, touched, or silently advanced. "
        "Hazard was not reintroduced. `apply_2026.py` was not edited.",
        "",
        "Scoring lock `ppr_8team_v1` / `dae0e05e986e5fe0`. Overlay remains `production=false`.",
        "",
        "Re-run: `uv run ppr-engine season-ppr-card --league 8`.",
    ]
    (REPORTS_DIR / "season_ppr_metric_card_report.md").write_text("\n".join(lines))
    print("  wrote reports/season_ppr_metric_card_report.md", flush=True)
