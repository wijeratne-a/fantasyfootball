"""PPG v6a: 3-year rolling PPG as Stage 1 anchor. Research-only.

Does not treat ADP/ECR as projections. Ensemble-of-public-projections is a
separate candidate and is blocked here if historical point forecasts are absent.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ppr_engine.config import BACKTEST_SEASONS, LEAGUE_TEAMS, SKILL_POSITIONS
from ppr_engine.ingest import load_table
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.ppg_v4 import _metrics, _n, year_block_delta_ci
from ppr_engine.scoring_spec import scoring_hash

MODEL_VERSION = "ppg_v6a_rolling3_2026.08.25_research"
REQUIRED_HASH = "dae0e05e986e5fe0"
# FantasyPros draft-accuracy cutoffs (12-team FAQ). 8-team league uses a tighter set too.
FP_CUTOFF = {"QB": 18, "RB": 72, "WR": 36, "TE": 12}
EIGHT_TEAM_CUTOFF = {"QB": 8, "RB": 24, "WR": 24, "TE": 8}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _pid(s: pd.Series) -> pd.Series:
    out = s.fillna("").astype(str).str.strip()
    return out.where(~out.str.lower().isin(["", "nan", "none", "<na>"]), other="")


def _ci_label(lo: float, hi: float) -> str:
    if not np.isfinite(lo) or not np.isfinite(hi):
        return "not proven"
    if lo <= 0 <= hi:
        return "not proven"
    return "excludes_zero"


def rolling_from_lags(p1, p2, p3, g1, g2, g3) -> dict[str, float]:
    """Pure helper for tests. Lags are t-1, t-2, t-3."""
    pts = np.array([p1, p2, p3], dtype=float)
    gms = np.array([g1, g2, g3], dtype=float)
    ok = np.isfinite(pts)
    n = int(ok.sum())
    if n == 0:
        return {"n": 0, "equal": np.nan, "games": np.nan, "recency": np.nan}
    equal = float(np.nanmean(pts))
    g_ok = np.where(ok, np.where(np.isfinite(gms), np.clip(gms, 0, None), 0.0), 0.0)
    if g_ok.sum() > 0:
        games = float(np.nansum(pts * g_ok) / g_ok.sum())
    else:
        games = equal
    rw = np.array([0.5, 0.3, 0.2], dtype=float)
    w = np.where(ok, rw, 0.0)
    recency = float(np.nansum(pts * w) / w.sum()) if w.sum() > 0 else np.nan
    return {"n": n, "equal": equal, "games": games, "recency": recency}


def attach_rolling_ppg(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["player_id"] = _pid(out["player_id"])
    out["season"] = pd.to_numeric(out["season"], errors="coerce")
    out = out.sort_values(["player_id", "season"])
    g = out.groupby("player_id", sort=False)
    out["lag1_ppg"] = g["ppg"].shift(1)
    out["lag2_ppg"] = g["ppg"].shift(2)
    out["lag3_ppg"] = g["ppg"].shift(3)
    out["lag1_games"] = g["games"].shift(1)
    out["lag2_games"] = g["games"].shift(2)
    out["lag3_games"] = g["games"].shift(3)
    pcols = ["lag1_ppg", "lag2_ppg", "lag3_ppg"]
    gcols = ["lag1_games", "lag2_games", "lag3_games"]
    p = out[pcols]
    n = out[gcols]
    out["n_hist_seasons"] = p.notna().sum(axis=1)
    out["roll_equal"] = p.mean(axis=1)
    pg = p.to_numpy(dtype=float)
    ng = n.to_numpy(dtype=float)
    finite = np.isfinite(pg)
    g_use = np.where(finite, np.where(np.isfinite(ng), np.clip(ng, 0, None), 0.0), 0.0)
    wsum = np.nansum(np.where(finite, pg * g_use, 0.0), axis=1)
    wden = g_use.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["roll_games"] = np.where(wden > 0, wsum / wden, np.nan)
    out["roll_games"] = pd.Series(out["roll_games"], index=out.index).where(out["n_hist_seasons"].gt(0))
    rw = np.array([0.5, 0.3, 0.2])
    w = finite.astype(float) * rw
    wden_r = w.sum(axis=1)
    rsum = np.nansum(np.where(finite, pg * rw, 0.0), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["roll_recency"] = np.where(wden_r > 0, rsum / wden_r, np.nan)
    # Prior-season positional rank (FantasyPros-style relevance cutoff uses last year).
    out["prior_pos_rank"] = out.groupby(["season", "pos"])["lag1_ppg"].rank(ascending=False, method="min")
    return out


def _row(model: str, pos: str, cohort: str, sub: pd.DataFrame, pred: str, vs: str | None) -> dict:
    met = _metrics(sub["next_ppg"], sub[pred])
    d = lo = hi = np.nan
    lab = ""
    if vs and vs in sub.columns:
        d, lo, hi = year_block_delta_ci(sub, vs, pred, ycol="next_ppg")
        lab = _ci_label(lo, hi)
    return {
        "model_name": model,
        "position": pos,
        "cohort": cohort,
        "n": met["n"],
        "ppg_mae": met["mae"],
        "ppg_rmse": met["rmse"],
        "ppg_spearman": met["spearman"],
        "ppg_r2": met["r2"],
        "delta_vs_ref": d,
        "ci_low": lo,
        "ci_high": hi,
        "ci_vs_ref": lab,
        "ref": vs or "",
    }


def comparison_tables(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    specs = [
        ("prior_1y", "prior_ppg", None),
        ("roll_equal", "roll_equal", "prior_ppg"),
        ("roll_games", "roll_games", "prior_ppg"),
        ("roll_recency", "roll_recency", "prior_ppg"),
        ("ppg_v4_blend", "pred_blend_t2", "prior_ppg"),
        ("v4_blend_with_roll_equal", "pred_v4_roll_equal", "pred_blend_t2"),
        ("v4_blend_with_roll_games", "pred_v4_roll_games", "pred_blend_t2"),
        ("v4_blend_with_roll_recency", "pred_v4_roll_recency", "pred_blend_t2"),
        ("production_e_ppg", "pred_prod_e_ppg", "prior_ppg"),
    ]
    slices: list[tuple[str, pd.DataFrame]] = [("veteran_all", m[m["prior_ppg"].notna() & m["next_ppg"].notna()])]
    has3 = m["n_hist_seasons"].ge(3) & m["prior_ppg"].notna() & m["next_ppg"].notna()
    slices.append(("has_3_prior_seasons", m[has3]))
    for coh in ("veteran_stable", "veteran_injury_return", "veteran_role_change"):
        slices.append((coh, m[m["cohort"].eq(coh) & m["prior_ppg"].notna() & m["next_ppg"].notna()]))
    for pos, cap in FP_CUTOFF.items():
        sub = m[m["pos"].eq(pos) & m["prior_pos_rank"].le(cap) & m["prior_ppg"].notna() & m["next_ppg"].notna()]
        slices.append((f"fp_cutoff_{pos}{cap}", sub))
    for pos, cap in EIGHT_TEAM_CUTOFF.items():
        sub = m[m["pos"].eq(pos) & m["prior_pos_rank"].le(cap) & m["prior_ppg"].notna() & m["next_ppg"].notna()]
        slices.append((f"eight_team_cutoff_{pos}{cap}", sub))

    for cohort, base in slices:
        if base.empty:
            continue
        for pos in ["ALL", *SKILL_POSITIONS]:
            sub = base if pos == "ALL" else base[base["pos"].eq(pos)]
            if sub.empty:
                continue
            for name, col, vs in specs:
                if col not in sub.columns:
                    continue
                rows.append(_row(name, pos, cohort, sub, col, vs))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUTPUT_DIR / "ppg_v6_rolling_model_comparison.csv", index=False)
    return tab


def write_ensemble_gap() -> Path:
    lines = [
        "# Ensemble-of-public-projections — data gap",
        "",
        f"Generated {utc_now().isoformat()} for `{MODEL_VERSION}`.",
        "",
        "Josh Clemm's method weights **point projections** from CBS, ESPN, FantasySharks, NumberFire, NFL.com, etc. by rolling MAE.",
        "This cache has **no historical player-season point projections from those sources.**",
        "",
        "What exists and is **not** a substitute:",
        "- FFC ADP snapshots — average pick slot (crowd behavior), not projected PPG.",
        "- nflverse/DynastyProcess `load_ff_rankings` (`db_fpecr`) — FantasyPros expert consensus **ranks**, not point forecasts.",
        "- Walter Football / single-expert lists — judgment, no published methodology to reverse-engineer.",
        "",
        "Blocked experiment: recency-and-context-weighted blend of 3–5 public **point** projection sets, walk-forward 2011–2025, same MAE + championship gates as v4/v5.",
        "Unblock by ingesting dated preseason point-projection snapshots (player, season, source, projected PPR PPG or counting stats) for multiple sources across the backtest window. Do not fill that table with ADP or ECR.",
        "",
        "PFF-style next item (also not this run): split efficiency into player-controlled vs context-controlled (YBC ~ OL × opponent run-D; YAC ~ player). `ol_upgrade_proxy` in V3 residuals is not that split. Needs actual OL/DL or equivalent grades plus opponent, which this cache does not have as PFF grades.",
    ]
    path = OUTPUT_DIR / "ppg_v6_ensemble_data_gap.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def _fmt(x, nd=3) -> str:
    try:
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return "n/a"
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "n/a"


def write_report(cmp: pd.DataFrame, champ: pd.DataFrame | None, champ_slots: pd.DataFrame | None) -> Path:
    def pick(model, pos="ALL", cohort="veteran_all"):
        s = cmp[(cmp["model_name"].eq(model)) & (cmp["position"].eq(pos)) & (cmp["cohort"].eq(cohort))]
        return None if s.empty else s.iloc[0]

    p1 = pick("prior_1y")
    eq = pick("roll_equal")
    gw = pick("roll_games")
    rc = pick("roll_recency")
    v4 = pick("ppg_v4_blend")
    v4e = pick("v4_blend_with_roll_equal")
    v4g = pick("v4_blend_with_roll_games")
    v4r = pick("v4_blend_with_roll_recency")

    def best_isolated():
        cands = [(r["ppg_mae"], r["model_name"]) for r in (p1, eq, gw, rc) if r is not None and pd.notna(r["ppg_mae"])]
        cands.sort()
        return cands[0][1] if cands else "n/a"

    winner = best_isolated()
    mae_beats_1y = False
    for r in (eq, gw, rc):
        if r is not None and str(r.get("ci_vs_ref")) == "excludes_zero" and float(r.get("delta_vs_ref") or 1) < 0:
            mae_beats_1y = True
            break
    beats_v4 = False
    for r in (v4e, v4g, v4r):
        if r is not None and str(r.get("ci_vs_ref")) == "excludes_zero" and float(r.get("delta_vs_ref") or 1) < 0:
            beats_v4 = True
            break

    title_ok = False
    if champ is not None and not champ.empty:
        roll = champ[champ["variant"].eq("roll3")]
        if not roll.empty:
            lo = roll.iloc[0].get("delta_vs_production_lo")
            title_ok = pd.notna(lo) and float(lo) > 0
    if not mae_beats_1y:
        ship = "reject"
    elif title_ok and beats_v4:
        ship = "research-board-only"
    elif title_ok:
        ship = "research-only"
    else:
        ship = "mae_pass_keep_production"

    lines = [
        "# PPG v6a — 3-year rolling PPG anchor + ensemble gap",
        "",
        f"Research-only `{MODEL_VERSION}`. Scoring hash `{REQUIRED_HASH}`.",
        "Production Spec A, DraftScore, slot policy, overlay gate, and `ppr-engine pick` were **not** modified.",
        "",
        "## 0. What is not a projection method",
        "",
        "**ADP is not a projection.** It is the average pick position across mock/real drafts (crowd behavior). Walter Football and similar expert lists are one person's ranking, not a statistical model. There is nothing there to reverse-engineer.",
        "Real closed-source competition is systems that output **points**: PFF (game script → volume → matchup-split efficiency → distribution), FantasyPros consensus *grading* (3-year rolling production as the accuracy yardstick), independent ML builders.",
        "Open method not tried before this thread: recency-and-context-weighted ensemble of **public point projections**. That experiment is **blocked** on data — see `output/ppg_v6_ensemble_data_gap.md`. This run does **not** substitute ADP or ECR.",
        "",
        "## 1. Isolated PPG MAE (same veteran population as v4)",
        "",
        "Target = next-season PPG when active. `prior_1y` is last season only (v4's Stage 4 anchor). Rolling uses up to three prior seasons, skip-missing. Δ = MAE(model) − MAE(ref); negative means the model is better. CI including 0 = **not proven**.",
        "",
        "| Model | ALL MAE | n | Δ vs 1y prior | CI |",
        "|---|---:|---:|---:|---|",
    ]
    for r in (p1, eq, gw, rc, v4):
        if r is None:
            continue
        ref = r.get("ref")
        missing_ref = ref is None or (isinstance(ref, float) and not np.isfinite(ref)) or str(ref).strip() in ("", "nan")
        if missing_ref:
            lines.append(f"| {r['model_name']} | {_fmt(r['ppg_mae'])} | {int(r['n'])} | — | — |")
        else:
            lines.append(
                f"| {r['model_name']} | {_fmt(r['ppg_mae'])} | {int(r['n'])} | {_fmt(r['delta_vs_ref'])} "
                f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}] {r.get('ci_vs_ref','')} |"
            )
    lines.append("")
    lines.append(f"Best isolated anchor on ALL veterans: **{winner}**.")
    if not mae_beats_1y:
        lines.append("No 3-year variant beats 1-year prior with a year-block CI excluding 0. That is the FantasyPros-style test, and it did not clear.")
    else:
        lines.append(
            "Isolated 3-year rolling **beats 1-year prior** (CI excludes 0). Isolated rolling still **loses to the v4 blend** on ALL MAE — "
            "replacing the prior *term inside* the frozen-w v4 blend is the Stage 1 swap that goes to championship."
        )
    lines += [
        "",
        "### Cohorts the 3-year average is supposed to help",
        "",
        "| Cohort | prior_1y MAE | roll_equal | roll_games | roll_recency | n (equal) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for coh in ("veteran_stable", "veteran_injury_return", "has_3_prior_seasons", "veteran_all"):
        a = pick("prior_1y", "ALL", coh)
        b = pick("roll_equal", "ALL", coh)
        c = pick("roll_games", "ALL", coh)
        d = pick("roll_recency", "ALL", coh)
        if a is None:
            continue
        lines.append(
            f"| {coh} | {_fmt(a['ppg_mae'])} | {_fmt(b['ppg_mae'] if b is not None else None)} "
            f"| {_fmt(c['ppg_mae'] if c is not None else None)} | {_fmt(d['ppg_mae'] if d is not None else None)} | {int(b['n']) if b is not None else 0} |"
        )
    lines.append("")
    te_st = pick("roll_equal", "TE", "veteran_stable")
    if te_st is not None and str(te_st.get("ci_vs_ref")) == "excludes_zero" and float(te_st.get("delta_vs_ref") or 0) > 0:
        lines.append(
            f"Caveat: equal-weight 3-year is **proven worse** than 1-year on veteran_stable TE "
            f"(Δ {_fmt(te_st['delta_vs_ref'])}, n={int(te_st['n'])}). Recency is the isolated default for a reason."
        )
        lines.append("")
    inj = pick("roll_recency", "ALL", "veteran_injury_return")
    inj_prior = pick("prior_1y", "ALL", "veteran_injury_return")
    if inj is not None and str(inj.get("ci_vs_ref")) == "not proven":
        lines.append(
            f"Injury-return isolated rolling looks better (recency MAE {_fmt(inj['ppg_mae'])} vs prior "
            f"{_fmt(inj_prior['ppg_mae']) if inj_prior is not None else 'n/a'}) "
            f"but the year-block CI includes 0 (n={int(inj['n'])}). The hybrid vs v4 on that slice is reported below."
        )
        lines.append("")
    lines += [
        "",
        "FantasyPros draft-relevant cutoffs (top-18 QB / top-72 RB / top-36 WR / top-12 TE on **prior-season PPG rank**). Δ is recency-weighted 3-year vs 1-year prior:",
        "",
        "| Slice | prior_1y | roll_recency | Δ vs 1y | CI |",
        "|---|---:|---:|---:|---|",
    ]
    for key in [f"fp_cutoff_{p}{c}" for p, c in FP_CUTOFF.items()]:
        a = pick("prior_1y", "ALL", key)
        b = pick("roll_recency", "ALL", key)
        if a is None or b is None:
            continue
        lines.append(
            f"| {key} | {_fmt(a['ppg_mae'])} | {_fmt(b['ppg_mae'])} | {_fmt(b['delta_vs_ref'])} "
            f"[{_fmt(b['ci_low'])}, {_fmt(b['ci_high'])}] {b.get('ci_vs_ref','')} |"
        )
    lines += [
        "",
        "8-team draft-relevant cutoffs (top-8 QB / top-24 RB / top-24 WR / top-8 TE):",
        "",
        "| Slice | prior_1y | roll_recency | Δ vs 1y | CI |",
        "|---|---:|---:|---:|---|",
    ]
    for key in [f"eight_team_cutoff_{p}{c}" for p, c in EIGHT_TEAM_CUTOFF.items()]:
        a = pick("prior_1y", "ALL", key)
        b = pick("roll_recency", "ALL", key)
        if a is None or b is None:
            continue
        lines.append(
            f"| {key} | {_fmt(a['ppg_mae'])} | {_fmt(b['ppg_mae'])} | {_fmt(b['delta_vs_ref'])} "
            f"[{_fmt(b['ci_low'])}, {_fmt(b['ci_high'])}] {b.get('ci_vs_ref','')} |"
        )
    lines += [
        "",
        "### v4 component + rolling anchor (frozen v4 `w`, only the prior term changes)",
        "",
        f"v4 blend ALL MAE = {_fmt(v4['ppg_mae']) if v4 is not None else 'n/a'} (reference). Championship arm = lowest hybrid MAE (`v4_blend_with_roll_games`).",
        "",
        "| Model | ALL MAE | Δ vs v4 blend | CI |",
        "|---|---:|---:|---|",
    ]
    for r in (v4e, v4g, v4r):
        if r is None:
            continue
        lines.append(
            f"| {r['model_name']} | {_fmt(r['ppg_mae'])} | {_fmt(r['delta_vs_ref'])} "
            f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}] {r.get('ci_vs_ref','')} |"
        )
    lines += [
        "",
        "## 2. Championship Monte Carlo",
        "",
        "Same protocol as v4/v5: 8-team snake, 400 draws, seed 2026, e_ppg swap only. Variants: production, v4 blend, **v4 frozen-w blend with the prior term replaced by games-weighted 3-year rolling**. Isolated rolling-only is reported above; it is not the championship arm because it still loses isolated MAE to v4. Opponent robustness was not re-run this pass. **PPG-MAE CI is not a title result.**",
        "",
    ]
    if champ is None or champ.empty:
        lines.append("Championship table missing — report incomplete.")
    else:
        lines.append("| Variant | P(title) | Δ vs production | Δ vs v4 | slot-1 P(title) |")
        lines.append("|---|---:|---|---|---:|")
        slot1 = {}
        if champ_slots is not None and not champ_slots.empty:
            s1 = champ_slots[pd.to_numeric(champ_slots["slot"], errors="coerce").eq(1)]
            slot1 = {str(r["variant"]): r.get("p_title") for _, r in s1.iterrows()}
        for _, r in champ.iterrows():
            dprod = (
                f"{_fmt(r.get('delta_vs_production'), 4)} [{_fmt(r.get('delta_vs_production_lo'), 4)}, {_fmt(r.get('delta_vs_production_hi'), 4)}]"
                if pd.notna(r.get("delta_vs_production"))
                else "n/a"
            )
            dv4 = (
                f"{_fmt(r.get('delta_vs_v4'), 4)} [{_fmt(r.get('delta_vs_v4_lo'), 4)}, {_fmt(r.get('delta_vs_v4_hi'), 4)}]"
                if pd.notna(r.get("delta_vs_v4"))
                else "n/a"
            )
            lines.append(
                f"| {r['variant']} | {_fmt(r.get('p_title'), 4)} | {dprod} | {dv4} | {_fmt(slot1.get(str(r['variant'])), 4)} |"
            )
        lines.append("")
        roll = champ[champ["variant"].eq("roll3")]
        if not roll.empty:
            lo_p = roll.iloc[0].get("delta_vs_production_lo")
            hi_p = roll.iloc[0].get("delta_vs_production_hi")
            if not (pd.notna(lo_p) and float(lo_p) > 0):
                lines.append("Championship Δ vs production CI **includes 0 or is not strictly positive** — not proven as a title improvement.")
            lo_v = roll.iloc[0].get("delta_vs_v4_lo")
            if pd.notna(lo_v) and pd.notna(roll.iloc[0].get("delta_vs_v4_hi")):
                if float(lo_v) <= 0 <= float(roll.iloc[0].get("delta_vs_v4_hi")):
                    lines.append("Championship Δ vs v4 CI **includes 0**.")
    lines += [
        "",
        "## 3. Ensemble of public projections",
        "",
        "**Not run.** No historical CBS/ESPN/NumberFire/etc. point-projection snapshots in cache. See `output/ppg_v6_ensemble_data_gap.md`.",
        "",
        "## 4. PFF-style player vs context efficiency",
        "",
        "Not run in this pass. PFF models YBC from team run-blocking × opponent run-D, and YAC mostly as player skill, then builds an outcome distribution (PFF+ grades, expected snaps, SOS, teammate quality). That is a smarter *split* of efficiency, not more play-level fields. This repo has `ol_upgrade_proxy` only — not PFF OL/DL grades. Do not fake the split.",
        "",
        f"## 5. Verdict: `{ship}`",
        "",
        "Ship requires beating 1-year prior on isolated PPG MAE (CI excludes 0) **and** championship Δ vs production CI entirely above 0. "
        "Isolated rolling beating prior without the hybrid beating v4 would still be a lateral move. "
        "A proven MAE win that fails the title CI keeps production e_ppg.",
        "",
        "To unblock the ensemble: ingest dated preseason **point** projections from ≥3 sources across 2011–2025, then weight by rolling MAE (softmax over negative error, recency boost, floor so no source zeros out). Context buckets (dome/weather, spread/total) are a later split, not a prerequisite for the first MAE/championship gate.",
    ]
    path = REPORTS_DIR / "ppg_v6_rolling_anchor.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def _summarize_roll(rows: dict[str, list[dict]], rng: np.random.Generator, n_teams: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    from ppr_engine.championship_audit import _sum_mc
    from ppr_engine.config import profile_for_slot
    from ppr_engine.projection_championship import _delta, _pct_names_diff, _slot_delta

    variants = ("production", "v4", "roll3")
    adp = rows["adp"]
    summary = []
    slots = []
    for name in variants:
        eng = rows[name]
        s = _sum_mc(eng)
        d_adp, lo_adp, hi_adp = _delta(eng, adp, rng)
        d_prod = lo_prod = hi_prod = None
        d_v4 = lo_v4 = hi_v4 = None
        if name != "production":
            d_prod, lo_prod, hi_prod = _delta(eng, rows["production"], rng)
        if name == "roll3":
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
            ds, _, _ = _slot_delta(eng, adp, slot, rng)
            dp = lp = hp = None
            dv = lv = hv = None
            if name != "production":
                dp, lp, hp = _slot_delta(eng, rows["production"], slot, rng)
            if name == "roll3":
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


def run_championship(oos: pd.DataFrame, pred_col: str, n_teams: int, n_draws: int | None, skip_opponents: bool):
    from ppr_engine.config import CHAMPIONSHIP_SEED, MC_DRAWS, MC_DRAWS_FAST, PLAYOFF_FORMAT_NAME
    from ppr_engine.draft_backtest import _year_boards
    from ppr_engine.ingest import load_table
    from ppr_engine.league import normalize_league
    from ppr_engine.lineup_ev import team_bye_table
    from ppr_engine.market import eligible_history
    from ppr_engine.ppg_v4_sim import _run_adp_greedy, _run_opponents
    from ppr_engine.ppg_v5_sim import _map_pred, v5_variant_boards
    from ppr_engine.projection_championship import frozen_cols_changed, swap_e_ppg
    from ppr_engine import ppg_v4_sim as v4sim
    from ppr_engine.championship import get_playoff_format

    n_teams = normalize_league(n_teams)
    n_draws = MC_DRAWS if n_draws is None else int(n_draws)
    matrix = load_table("feature_matrix")
    preds = pd.read_csv(OUTPUT_DIR / "backtest_predictions.csv")
    elig = eligible_history(matrix)
    try:
        byes = team_bye_table(load_table("schedules"))
    except FileNotFoundError:
        byes = pd.DataFrame()
    print("  building year boards…", flush=True)
    prod = _year_boards(matrix, preds, elig, byes)
    boards = v5_variant_boards(prod, elig, oos)
    # Replace v5 arm with rolling-3
    mp = _map_pred(oos, pred_col)
    boards["roll3"] = {}
    for year, board in prod.items():
        series = pd.Series([mp.get((int(year), str(pid))) for pid in board["player_id"].astype(str)], index=board.index, dtype=float)
        swapped = swap_e_ppg(board, series)
        broken = frozen_cols_changed(board, swapped)
        if broken:
            raise RuntimeError(f"roll3 swap mutated frozen cols {broken} in {year}")
        boards["roll3"][year] = swapped
    del boards["v5"]
    variants = ("production", "v4", "roll3")
    old = v4sim.VARIANTS
    v4sim.VARIANTS = variants
    try:
        from ppr_engine import ppg_v5_sim as v5sim

        old5 = v5sim.VARIANTS
        v5sim.VARIANTS = variants
        print(
            f"  championship MC: {n_teams} slots × {len(prod)} years × {n_draws} draws, variants {variants}",
            flush=True,
        )
        main_rows = _run_adp_greedy(boards, elig, n_teams=n_teams, n_draws=n_draws, seed=CHAMPIONSHIP_SEED)
        opp_rows = []
        if not skip_opponents:
            print("  opponent robustness…", flush=True)
            opp_rows = _run_opponents(boards, elig, n_teams=n_teams, n_draws=MC_DRAWS_FAST, seed=CHAMPIONSHIP_SEED + 11)
        rng = np.random.default_rng(CHAMPIONSHIP_SEED)
        summary, slots = _summarize_roll(main_rows, rng, n_teams)
        v5sim.VARIANTS = old5
    finally:
        v4sim.VARIANTS = old
    # rename leftover v5 column references — _summarize uses VARIANTS so roll3 should appear
    summary.to_csv(OUTPUT_DIR / "ppg_v6_championship_summary.csv", index=False)
    slots.to_csv(OUTPUT_DIR / "ppg_v6_championship_by_slot.csv", index=False)
    if opp_rows:
        pd.DataFrame(opp_rows).to_csv(OUTPUT_DIR / "ppg_v6_championship_opponents.csv", index=False)
    _ = get_playoff_format(PLAYOFF_FORMAT_NAME, n_teams)
    return summary, slots


def run_ppg_v6_rolling(*, n_teams: int = LEAGUE_TEAMS, n_draws: int | None = None, skip_opponents: bool = False) -> dict:
    ensure_dirs()
    h = scoring_hash()
    if h != REQUIRED_HASH:
        raise SystemExit(f"scoring hash {h} != {REQUIRED_HASH}")
    print(f"  scoring hash {h} OK", flush=True)
    write_ensemble_gap()
    v4_path = OUTPUT_DIR / "ppg_v4_oos_predictions.csv"
    if not v4_path.exists():
        raise SystemExit("missing ppg_v4_oos_predictions.csv")
    v4 = pd.read_csv(v4_path)
    v4["player_id"] = _pid(v4["player_id"])
    v4["season"] = pd.to_numeric(v4["season"], errors="coerce")
    print("  attaching 3-year rolling PPG on feature_matrix…", flush=True)
    fm = load_table("feature_matrix")
    fm = fm[fm["pos"].isin(SKILL_POSITIONS)].copy()
    fm["player_id"] = _pid(fm["player_id"])
    fm = attach_rolling_ppg(fm)
    keep = [
        "season",
        "player_id",
        "lag1_ppg",
        "lag2_ppg",
        "lag3_ppg",
        "n_hist_seasons",
        "roll_equal",
        "roll_games",
        "roll_recency",
        "prior_pos_rank",
    ]
    keep = [c for c in keep if c in fm.columns]
    m = v4.merge(fm[keep], on=["season", "player_id"], how="left")
    # Frozen v4 blend weight, swap the prior term only.
    w = pd.to_numeric(m.get("w_t2"), errors="coerce")
    if w.isna().all() and "w_t2" in v4.columns:
        w = pd.to_numeric(v4["w_t2"], errors="coerce")
        m["w_t2"] = w
    w = pd.to_numeric(m["w_t2"], errors="coerce")
    comp = pd.to_numeric(m["pred_comp_t2"], errors="coerce")
    m["pred_v4_roll_equal"] = w * comp + (1 - w) * m["roll_equal"]
    m["pred_v4_roll_games"] = w * comp + (1 - w) * m["roll_games"]
    m["pred_v4_roll_recency"] = w * comp + (1 - w) * m["roll_recency"]
    rook = m["prior_ppg"].isna()
    m.loc[rook, "pred_v4_roll_equal"] = comp[rook]
    m.loc[rook, "pred_v4_roll_games"] = comp[rook]
    m.loc[rook, "pred_v4_roll_recency"] = comp[rook]
    print("  MAE tables…", flush=True)
    cmp = comparison_tables(m)
    # Championship arm = Stage 1 swap: frozen v4 w, rolling replaces the 1y prior term.
    hyb = cmp[
        (cmp["cohort"].eq("veteran_all"))
        & (cmp["position"].eq("ALL"))
        & (cmp["model_name"].isin(["v4_blend_with_roll_equal", "v4_blend_with_roll_games", "v4_blend_with_roll_recency"]))
    ]
    champ_col = "pred_v4_roll_games"
    champ_name = "v4_blend_with_roll_games"
    if not hyb.empty:
        champ_name = str(hyb.sort_values("ppg_mae").iloc[0]["model_name"])
        champ_col = {
            "v4_blend_with_roll_equal": "pred_v4_roll_equal",
            "v4_blend_with_roll_games": "pred_v4_roll_games",
            "v4_blend_with_roll_recency": "pred_v4_roll_recency",
        }[champ_name]
    print(f"  championship arm = {champ_name} ({champ_col})", flush=True)
    m["pred_roll3"] = m[champ_col]
    keep_oos = [
        c
        for c in [
            "season",
            "player_id",
            "pos",
            "cohort",
            "next_ppg",
            "prior_ppg",
            "roll_equal",
            "roll_games",
            "roll_recency",
            "n_hist_seasons",
            "pred_blend_t2",
            "pred_comp_t2",
            "pred_v4_roll_equal",
            "pred_v4_roll_games",
            "pred_v4_roll_recency",
            "pred_prod_e_ppg",
            "pred_roll3",
            "w_t2",
        ]
        if c in m.columns
    ]
    m[keep_oos].to_csv(OUTPUT_DIR / "ppg_v6_rolling_oos.csv", index=False)
    # _map_pred looks for pred_blend_v5 / pred_blend_t2 — feed a frame with those names
    oos_swap = m.copy()
    oos_swap["pred_blend_t2"] = m["pred_blend_t2"]
    oos_swap["pred_blend_v5"] = m["pred_roll3"]  # reused by v5_variant_boards as the third arm, then we overwrite
    print("  championship gate (same session)…", flush=True)
    summary, slots = run_championship(oos_swap, "pred_roll3", n_teams, n_draws, skip_opponents)
    path = write_report(cmp, summary, slots)
    print(f"  wrote {path}", flush=True)
    return {"scoring_hash": h, "champ_col": champ_col, "report": str(path)}
