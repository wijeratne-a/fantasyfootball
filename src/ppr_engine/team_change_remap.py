"""P3 team-change role treatments. Research evaluation + display honest-minimum.

Does not import pick_dispatch. Does not write Spec A, DraftScore, slot policy,
overlay production, or live e_ppg. A winning remap is logged for promotion.evaluate(),
not applied here.

Incumbent is keep N-1 share (today's apply-time behavior). Production ridge × bins
is the prediction that *consumes* those shares — this is not a P2 season-PPR arm
swap. P2 closed; this test asks whether remapping the role inputs ridge already
uses beats leaving them alone, on the cohort built for role uncertainty.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ppr_engine.config import APPLY_SEASON, BACKTEST_SEASONS, MIN_GAMES, SHRINK_K, SKILL_POSITIONS
from ppr_engine.ingest import load_table
from ppr_engine.paths import OUTPUT_DIR, ensure_dirs
from ppr_engine.points import EP_FEATURES, fit_e_ppg, predict_e_ppg
from ppr_engine.ppg_v4 import BOOT_SEED, N_BOOT, shrink_series, year_block_delta_ci
from ppr_engine.projection_baseline import assign_cohort
from ppr_engine.scoring_spec import assert_locked_scoring, scoring_hash
from ppr_engine.trust_flags import TEAM_CHANGE_DOWNGRADE_REASON, norm_team

MODEL_VERSION = "team_change_remap_2026.08.27"
REQUIRED_HASH = "dae0e05e986e5fe0"
INCUMBENT = "keep_n1_share"
CANDIDATE_VACATED = "vacated_volume_shrink"
CANDIDATE_DEPTH = "depth_chart_2026"
CANDIDATE_HONEST = "widen_downgrade"
# Decision rule (stated before seeing results): a remap becomes a promotion
# candidate only if its team-changed-sub-slice Δ CI excludes zero in its favor.
# Otherwise — and regardless — ship the honest-minimum display downgrade (P0 class).
DECISION_RULE = (
    "If vacated_volume_shrink or depth_chart_2026 beats keep_n1_share on the "
    "team-changed sub-slice with year-block CI hi < 0: log as a promotion "
    "candidate (role → e_ppg → e_ppg_z; DraftScore consumes e_ppg_z; not a "
    "P1 structural zero). Do not implement the remap in this task. If neither "
    "beats the incumbent, or depth_chart_2026 is not buildable: the remap is "
    "not a candidate. Candidate 3 (widen/downgrade) ships either way."
)
ROLE_SHARE_COLS = {
    "WR": ("prev_target_share", "prev_air_yards_share"),
    "TE": ("prev_target_share",),
    "RB": ("prev_backfield_touch_share", "prev_inside5_carry_share"),
}
VACATED_MU_COL = {
    "WR": "vacated_target_share",
    "TE": "vacated_target_share",
    "RB": "vacated_touch_share",
}
# One season of observed departed volume counts as n=16 toward the new-team
# picture; unknown vacated → n=0 → shrink_series returns the N-1 prior.
KNOWABLE_N_WHEN_VACATED_KNOWN = 16.0
TEAM_CHANGE_REASON = TEAM_CHANGE_DOWNGRADE_REASON


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _pid(s: pd.Series) -> pd.Series:
    out = s.fillna("").astype(str).str.strip()
    return out.where(~out.str.lower().isin(["", "nan", "none", "<na>"]), other="")


def depth_chart_status(dc: pd.DataFrame | None = None) -> dict:
    """2026 depth charts are required to build candidate 2. Do not simulate from 2024."""
    if dc is None:
        try:
            dc = load_table("depth_charts")
        except (OSError, FileNotFoundError):
            dc = pd.DataFrame()
    if dc is None or dc.empty or "season" not in dc.columns:
        return {
            "buildable": False,
            "max_season": None,
            "reason": "no depth_charts cache",
        }
    mx = int(pd.to_numeric(dc["season"], errors="coerce").max())
    buildable = mx >= int(APPLY_SEASON)
    return {
        "buildable": bool(buildable),
        "max_season": mx,
        "n_rows": int(len(dc)),
        "reason": (
            "2026 depth chart present"
            if buildable
            else f"max season {mx}; 2026 chart not in feed. Not buildable. Will not simulate from stale {mx} data."
        ),
    }


def flag_historical_team_change(matrix: pd.DataFrame) -> pd.DataFrame:
    """player team in season t vs t-1, alias-collapsed. First observed season is not a move."""
    out = matrix.copy()
    out["player_id"] = _pid(out["player_id"])
    out["season"] = pd.to_numeric(out["season"], errors="coerce")
    out["_team_n"] = out["team"].map(norm_team) if "team" in out.columns else ""
    out = out.sort_values(["player_id", "season"])
    prev = out.groupby("player_id", sort=False)["_team_n"].shift(1)
    out["n1_team_hist"] = prev.fillna("")
    out["team_change"] = (
        out["_team_n"].ne("")
        & out["n1_team_hist"].ne("")
        & out["_team_n"].ne(out["n1_team_hist"])
    )
    out = out.drop(columns=["_team_n"])
    return out


def remap_vacated_shrink(hold: pd.DataFrame, *, k: float = SHRINK_K) -> pd.DataFrame:
    """Prediction-time only: blend N-1 role share toward new-team vacated share.

    shrink_series(rate=vacated, n=knowable_new_team, mu=N-1, k): high n pulls
    toward vacated; n=0 / vacated missing returns the N-1 prior (incumbent).
    """
    out = hold.copy()
    mover = out["team_change"].fillna(False).astype(bool)
    if not mover.any():
        return out
    k = float(k)
    for pos, cols in ROLE_SHARE_COLS.items():
        pos_m = mover & out["pos"].astype(str).eq(pos)
        if not pos_m.any():
            continue
        mu_col = VACATED_MU_COL[pos]
        vacated = pd.to_numeric(out.get(mu_col), errors="coerce")
        known = vacated.notna() & pos_m
        n = pd.Series(0.0, index=out.index)
        n.loc[known] = KNOWABLE_N_WHEN_VACATED_KNOWN
        for col in cols:
            if col not in out.columns:
                continue
            n1 = pd.to_numeric(out[col], errors="coerce")
            blended = shrink_series(vacated, n, n1, k, fill_missing=True)
            out.loc[pos_m, col] = blended.loc[pos_m]
    return out


def _oos_join(matrix: pd.DataFrame) -> pd.DataFrame:
    oos = pd.read_csv(OUTPUT_DIR / "ppr_prediction_audit_oos.csv")
    oos["player_id"] = _pid(oos["player_id"])
    oos["season"] = pd.to_numeric(oos["season"], errors="coerce")
    keep = [
        "player_id",
        "season",
        "cohort",
        "ppg",
        "games",
        "season_ppr",
        "pred_e_ppg",
        "pred_e_games",
        "pred_prod_points",
        "pred_prior_x_egames",
    ]
    return matrix.merge(oos[keep], on=["player_id", "season"], how="inner", suffixes=("", "_oos"))


def walkforward_remap_oos(matrix: pd.DataFrame) -> pd.DataFrame:
    """Fit ridge on season < year (original features); predict incumbent vs remapped hold."""
    hist = matrix[matrix["pos"].astype(str).isin(SKILL_POSITIONS)].copy()
    hist["season"] = pd.to_numeric(hist["season"], errors="coerce")
    hist["ppg"] = pd.to_numeric(hist["ppg"], errors="coerce")
    hist["games"] = pd.to_numeric(hist["games"], errors="coerce")
    if "cohort" not in hist.columns:
        hist["cohort"] = assign_cohort(hist)
    years = [y for y in BACKTEST_SEASONS if y in set(hist["season"].dropna().astype(int))]
    games_all = pd.to_numeric(hist.get("games"), errors="coerce")
    parts = []
    for year in years:
        hold = hist[hist["season"] == year].copy()
        train = hist[hist["season"] < year]
        if hold.empty or train.empty:
            continue
        train_fit = train[games_all.reindex(train.index).ge(MIN_GAMES).fillna(False)]
        if train_fit.empty:
            train_fit = train
        models = fit_e_ppg(train_fit)
        hold["pred_incumbent_ppg"] = predict_e_ppg(hold, models)
        remapped = remap_vacated_shrink(hold)
        hold["pred_vacated_ppg"] = predict_e_ppg(remapped, models)
        parts.append(hold)
    if not parts:
        return hist.iloc[0:0].copy()
    return pd.concat(parts, ignore_index=True)


def _slice_mae(df: pd.DataFrame, pred_col: str, ycol: str = "season_ppr") -> tuple[int, float]:
    m = df[pred_col].notna() & df[ycol].notna()
    n = int(m.sum())
    if n < 1:
        return 0, float("nan")
    return n, float((df.loc[m, pred_col] - df.loc[m, ycol]).abs().mean())


def _eval_row(
    oos: pd.DataFrame,
    *,
    candidate: str,
    pred_col: str,
    inc_col: str,
    cohort: str,
    sub_slice: str,
    mask: pd.Series,
) -> dict:
    sub = oos.loc[mask].copy()
    n, mae = _slice_mae(sub, pred_col)
    _, mae_inc = _slice_mae(sub, inc_col)
    if candidate == INCUMBENT:
        delta, lo, hi = 0.0, 0.0, 0.0
        beats = "no"
    else:
        mean_d, lo, hi = year_block_delta_ci(
            sub, inc_col, pred_col, ycol="season_ppr", n_boot=N_BOOT, seed=BOOT_SEED
        )
        delta = float(mae - mae_inc) if np.isfinite(mae) and np.isfinite(mae_inc) else mean_d
        beats = "yes" if (pd.notna(hi) and float(hi) < 0) else "no"
    return {
        "candidate": candidate,
        "cohort": cohort,
        "sub_slice": sub_slice,
        "n": n,
        "mae": mae,
        "mae_delta_vs_incumbent": delta if candidate != INCUMBENT else 0.0,
        "ci_lower": lo,
        "ci_upper": hi,
        "beats_incumbent": beats,
    }


def evaluate_candidates(oos: pd.DataFrame, depth_status: dict) -> pd.DataFrame:
    """Incumbent vs vacated shrink vs (optional) depth chart. Honest-minimum is not an MAE arm."""
    oos = oos.copy()
    oos["season_ppr"] = pd.to_numeric(oos["season_ppr"], errors="coerce")
    if "pred_e_games" not in oos.columns:
        raise RuntimeError("OOS missing pred_e_games; run the points audit first")
    eg = pd.to_numeric(oos["pred_e_games"], errors="coerce")
    oos["pred_keep_n1_points"] = pd.to_numeric(oos["pred_incumbent_ppg"], errors="coerce") * eg
    oos["pred_vacated_points"] = pd.to_numeric(oos["pred_vacated_ppg"], errors="coerce") * eg
    vrc = oos["cohort"].astype(str).eq("veteran_role_change")
    movers = oos["team_change"].fillna(False).astype(bool)
    rows = []
    for cand, col in (
        (INCUMBENT, "pred_keep_n1_points"),
        (CANDIDATE_VACATED, "pred_vacated_points"),
    ):
        rows.append(
            _eval_row(
                oos,
                candidate=cand,
                pred_col=col,
                inc_col="pred_keep_n1_points",
                cohort="veteran_role_change",
                sub_slice="all",
                mask=vrc,
            )
        )
        rows.append(
            _eval_row(
                oos,
                candidate=cand,
                pred_col=col,
                inc_col="pred_keep_n1_points",
                cohort="veteran_role_change",
                sub_slice="team_change",
                mask=vrc & movers,
            )
        )
        rows.append(
            _eval_row(
                oos,
                candidate=cand,
                pred_col=col,
                inc_col="pred_keep_n1_points",
                cohort="ALL",
                sub_slice="team_change",
                mask=movers,
            )
        )
    depth_row_base = {
        "candidate": CANDIDATE_DEPTH,
        "n": 0,
        "mae": np.nan,
        "mae_delta_vs_incumbent": np.nan,
        "ci_lower": np.nan,
        "ci_upper": np.nan,
        "beats_incumbent": "no",
        "not_buildable": True,
        "not_buildable_reason": depth_status.get("reason"),
    }
    for cohort, sub_slice in (
        ("veteran_role_change", "all"),
        ("veteran_role_change", "team_change"),
        ("ALL", "team_change"),
    ):
        rows.append({**depth_row_base, "cohort": cohort, "sub_slice": sub_slice})
    return pd.DataFrame(rows)


def decide(card: pd.DataFrame) -> dict:
    """Apply the pre-registered rule to the team-changed veteran_role_change slice."""
    hit = card[
        card["sub_slice"].eq("team_change")
        & card["cohort"].eq("veteran_role_change")
        & card["candidate"].isin([CANDIDATE_VACATED, CANDIDATE_DEPTH])
    ]
    winners = hit[hit["beats_incumbent"].eq("yes")]
    names = winners["candidate"].tolist()
    return {
        "winners": names,
        "remap_is_promotion_candidate": bool(names),
        "ship_honest_minimum": True,
        "implement_remap_in_this_task": False,
        "decision_rule": DECISION_RULE,
    }


def run_team_change_remap() -> dict:
    assert_locked_scoring()
    if scoring_hash() != REQUIRED_HASH:
        raise SystemExit(f"scoring hash {scoring_hash()} != {REQUIRED_HASH}")
    ensure_dirs()
    print("  depth-chart freshness…", flush=True)
    depth = depth_chart_status()
    print(f"    {depth['reason']}", flush=True)
    print("  load feature_matrix + flag historical team_change…", flush=True)
    matrix = load_table("feature_matrix")
    matrix = flag_historical_team_change(matrix)
    matrix["cohort"] = assign_cohort(matrix)
    print("  join production OOS e_games…", flush=True)
    matrix = _oos_join(matrix)
    print("  walk-forward ridge: keep-N-1 vs vacated shrink…", flush=True)
    oos = walkforward_remap_oos(matrix)
    card = evaluate_candidates(oos, depth)
    card.to_csv(OUTPUT_DIR / "team_change_remap_evaluation.csv", index=False)
    decision = decide(card)
    payload = {
        "generated_utc": utc_now().isoformat(),
        "scoring_hash": scoring_hash(),
        "model_version": MODEL_VERSION,
        "incumbent": INCUMBENT,
        "depth_chart": depth,
        "decision": decision,
        "card": card,
        "n_oos": int(len(oos)),
        "n_team_change": int(oos["team_change"].fillna(False).astype(bool).sum()),
        "n_vrc": int(oos["cohort"].astype(str).eq("veteran_role_change").sum()),
    }
    print(f"  wrote output/team_change_remap_evaluation.csv ({len(card)} rows)", flush=True)
    print(
        f"  remap promotion candidate={decision['remap_is_promotion_candidate']} "
        f"winners={decision['winners'] or 'none'}",
        flush=True,
    )
    return payload
