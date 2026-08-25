"""H2H regular season + configurable playoffs, with optional Monte Carlo weeks."""

from __future__ import annotations

from typing import Any

import numpy as np

from ppr_engine.config import (
    DST_K_MU,
    DST_K_SIGMA,
    LINEUP_WEEKS,
    MIN_GAMES,
    PLAYOFF_FORMAT_NAME,
    PLAYOFF_FORMATS,
    ROSTER,
    WEEKLY_SIGMA,
)

REG_SEASON_WEEKS = 14
PLAYOFF_WEEKS = (15, 16, 17)


def get_playoff_format(name: str | None = None, n_teams: int = 8) -> dict[str, Any]:
    """Return a playoff-format dict, scaling `teams` to n_teams//2 when needed."""
    key = name or PLAYOFF_FORMAT_NAME
    raw = PLAYOFF_FORMATS.get(key) or PLAYOFF_FORMATS[PLAYOFF_FORMAT_NAME]
    fmt = dict(raw)
    n_po = int(fmt.get("teams") or max(1, n_teams // 2))
    if n_teams < 8:
        n_po = min(n_po, max(1, n_teams // 2))
    fmt["teams"] = min(max(2, n_po), n_teams)
    return fmt


def _realized_players(picks: list[dict]) -> list[dict]:
    """Same <8 GP × 0.5 haircut as lineup_ev.realized_starter_ev."""
    players = []
    for p in picks:
        games = p.get("games") or 0.0
        ppg = p.get("ppg") or 0.0
        try:
            games = float(games)
        except (TypeError, ValueError):
            games = 0.0
        try:
            ppg = float(ppg) if ppg is not None else 0.0
        except (TypeError, ValueError):
            ppg = 0.0
        if games < MIN_GAMES:
            exp = ppg * 0.5 if ppg else 0.0
        else:
            exp = ppg
        players.append(
            {
                "pos": p.get("pos"),
                "bye": p.get("bye"),
                "exp_ppg": exp,
                "ppg": ppg,
                "games": games,
                "p_plays": p.get("p_plays"),
                "team": p.get("team"),
            }
        )
    return players


def _bye_week(p: dict) -> int | None:
    b = p.get("bye")
    if b is None or (isinstance(b, float) and not np.isfinite(b)):
        return None
    try:
        v = int(float(b))
    except (TypeError, ValueError):
        return None
    return v if 1 <= v <= 18 else None


def weekly_scores(
    rosters: dict[int, list[dict]],
    n_weeks: int = LINEUP_WEEKS,
) -> tuple[np.ndarray, list[int]]:
    """Deterministic starter points per team-week. Returns ((n_teams, n_weeks), slot order)."""
    from ppr_engine.lineup_ev import best_lineup_points

    slots = sorted(int(s) for s in rosters)
    weeks = max(1, int(n_weeks))
    out = np.zeros((len(slots), weeks), dtype=float)
    for i, slot in enumerate(slots):
        players = _realized_players(rosters.get(slot) or [])
        for w in range(1, weeks + 1):
            out[i, w - 1] = best_lineup_points(players, w)
    return out, slots


def h2h_schedule(n_teams: int, n_weeks: int = REG_SEASON_WEEKS) -> list[list[tuple[int, int]]]:
    """Circle-method round-robin, doubled, then truncated/cycled to n_weeks.

    8-team: each of 7 opponents twice over 14 weeks. Indices are 0..n-1.
    """
    n = int(n_teams)
    weeks = int(n_weeks)
    if n < 2 or weeks < 1:
        return [[] for _ in range(max(0, weeks))]
    teams = list(range(n))
    if n % 2 == 1:
        teams.append(-1)
    m = len(teams)
    arr = teams[:]
    single: list[list[tuple[int, int]]] = []
    for _ in range(m - 1):
        pairs = []
        for i in range(m // 2):
            a, b = arr[i], arr[m - 1 - i]
            if a != -1 and b != -1:
                pairs.append((int(a), int(b)))
        single.append(pairs)
        arr = [arr[0]] + [arr[-1]] + arr[1:-1]
    double = single + [[(b, a) for a, b in rnd] for rnd in single]
    return [double[w % len(double)] for w in range(weeks)]


def regular_season(
    scores: np.ndarray,
    schedule: list[list[tuple[int, int]]],
    n_reg_weeks: int = REG_SEASON_WEEKS,
) -> tuple[np.ndarray, np.ndarray]:
    """Wins (ties = 0.5) and points-for over the regular-season weeks.

    scores may be (n_teams, n_weeks) or (n_draws, n_teams, n_weeks).
    """
    if scores.ndim == 2:
        n = int(scores.shape[0])
        n_reg = min(int(n_reg_weeks), int(scores.shape[1]), len(schedule))
        wins = np.zeros(n, dtype=float)
        pf = scores[:, :n_reg].sum(axis=1) if n_reg else np.zeros(n, dtype=float)
        for w in range(n_reg):
            for a, b in schedule[w]:
                sa, sb = float(scores[a, w]), float(scores[b, w])
                if sa > sb:
                    wins[a] += 1.0
                elif sb > sa:
                    wins[b] += 1.0
                else:
                    wins[a] += 0.5
                    wins[b] += 0.5
        return wins, pf
    n_draws, n, _w = scores.shape
    n_reg = min(int(n_reg_weeks), int(scores.shape[2]), len(schedule))
    wins = np.zeros((n_draws, n), dtype=float)
    pf = scores[:, :, :n_reg].sum(axis=2) if n_reg else np.zeros((n_draws, n), dtype=float)
    for w in range(n_reg):
        for a, b in schedule[w]:
            sa = scores[:, a, w]
            sb = scores[:, b, w]
            gt = sa > sb
            lt = sb > sa
            eq = ~(gt | lt)
            wins[:, a] += gt.astype(float) + 0.5 * eq.astype(float)
            wins[:, b] += lt.astype(float) + 0.5 * eq.astype(float)
    return wins, pf


def _week_cols(weeks: tuple[int, ...] | list[int], n_weeks: int) -> list[int]:
    return [int(w) - 1 for w in weeks if 1 <= int(w) <= n_weeks]


def playoff_outcome(
    scores: np.ndarray,
    wins: np.ndarray,
    pf: np.ndarray,
    n_playoff: int | None = None,
    playoff_weeks: tuple[int, ...] = PLAYOFF_WEEKS,
    playoff_format: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic playoff result. Champ rule comes from playoff_format.mode."""
    n = int(scores.shape[0])
    fmt = playoff_format or {
        "teams": n_playoff if n_playoff is not None else max(1, n // 2),
        "semifinal_weeks": (),
        "championship_weeks": playoff_weeks,
        "mode": "aggregate",
        "tie_breaker": "points_for",
    }
    n_po = int(fmt.get("teams") or (n_playoff if n_playoff is not None else max(1, n // 2)))
    n_po = min(max(1, n_po), n)
    made, won, semi, po_pf, _top2 = _playoff_one(
        scores, wins, pf, n_po, fmt, n_weeks=int(scores.shape[1])
    )
    return made, won, po_pf


def _playoff_one(
    scores: np.ndarray,
    wins: np.ndarray,
    pf: np.ndarray,
    n_po: int,
    fmt: dict,
    n_weeks: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-season playoff. Returns made, won, made_semifinal, po_pf, top2_scoring."""
    n = int(scores.shape[0])
    sf_cols = _week_cols(fmt.get("semifinal_weeks") or (), n_weeks)
    ch_cols = _week_cols(fmt.get("championship_weeks") or PLAYOFF_WEEKS, n_weeks)
    all_po = sorted(set(sf_cols + ch_cols))
    po_pf = scores[:, all_po].sum(axis=1) if all_po else np.zeros(n, dtype=float)
    order = sorted(range(n), key=lambda i: (float(wins[i]), float(pf[i]), -i), reverse=True)
    qualifiers = order[:n_po]
    made = np.zeros(n, dtype=bool)
    won = np.zeros(n, dtype=bool)
    semi = np.zeros(n, dtype=bool)
    made[list(qualifiers)] = True
    mode = str(fmt.get("mode") or "aggregate")
    if mode == "bracket" and n_po >= 4 and sf_cols and ch_cols:
        s1, s2, s3, s4 = qualifiers[0], qualifiers[1], qualifiers[2], qualifiers[3]
        sf_pts = scores[:, sf_cols].sum(axis=1)
        ch_pts = scores[:, ch_cols].sum(axis=1)
        # Higher seed wins ties.
        f1 = s1 if float(sf_pts[s1]) >= float(sf_pts[s4]) else s4
        f2 = s2 if float(sf_pts[s2]) >= float(sf_pts[s3]) else s3
        semi[[s1, s2, s3, s4]] = True
        champ = f1 if float(ch_pts[f1]) > float(ch_pts[f2]) else (
            f2 if float(ch_pts[f2]) > float(ch_pts[f1]) else (f1 if pf[f1] >= pf[f2] else f2)
        )
        won[champ] = True
    else:
        semi[list(qualifiers)] = True
        champ = max(qualifiers, key=lambda i: (float(po_pf[i]), float(pf[i]), -i))
        won[champ] = True
    top2 = np.zeros(n, dtype=bool)
    if all_po:
        rank = sorted(range(n), key=lambda i: (float(po_pf[i]), float(pf[i]), -i), reverse=True)
        top2[rank[0]] = True
        if n > 1:
            top2[rank[1]] = True
    return made, won, semi, po_pf, top2


def _playoff_batch(
    scores: np.ndarray,
    wins: np.ndarray,
    pf: np.ndarray,
    fmt: dict,
) -> dict[str, np.ndarray]:
    """Vectorized-enough playoffs over draws. scores: (D, T, W)."""
    d, n, n_weeks = scores.shape
    n_po = min(max(2, int(fmt.get("teams") or n // 2)), n)
    sf_cols = _week_cols(fmt.get("semifinal_weeks") or (), n_weeks)
    ch_cols = _week_cols(fmt.get("championship_weeks") or PLAYOFF_WEEKS, n_weeks)
    all_po = sorted(set(sf_cols + ch_cols))
    po_pf = scores[:, :, all_po].sum(axis=2) if all_po else np.zeros((d, n), dtype=float)
    key = wins * 1e7 + pf
    order = np.argsort(-key, axis=1)
    made = np.zeros((d, n), dtype=bool)
    rng_idx = np.arange(d)
    for k in range(n_po):
        made[rng_idx, order[:, k]] = True
    won = np.zeros((d, n), dtype=bool)
    semi = np.zeros((d, n), dtype=bool)
    mode = str(fmt.get("mode") or "aggregate")
    if mode == "bracket" and n_po >= 4 and sf_cols and ch_cols:
        s1, s2, s3, s4 = order[:, 0], order[:, 1], order[:, 2], order[:, 3]
        sf_pts = scores[:, :, sf_cols].sum(axis=2)
        ch_pts = scores[:, :, ch_cols].sum(axis=2)
        p1 = sf_pts[rng_idx, s1]
        p4 = sf_pts[rng_idx, s4]
        p2 = sf_pts[rng_idx, s2]
        p3 = sf_pts[rng_idx, s3]
        f1 = np.where(p1 >= p4, s1, s4)
        f2 = np.where(p2 >= p3, s2, s3)
        for seeds in (s1, s2, s3, s4):
            semi[rng_idx, seeds] = True
        c1 = ch_pts[rng_idx, f1]
        c2 = ch_pts[rng_idx, f2]
        pf1 = pf[rng_idx, f1]
        pf2 = pf[rng_idx, f2]
        champ = np.where(
            c1 > c2, f1, np.where(c2 > c1, f2, np.where(pf1 >= pf2, f1, f2))
        )
        won[rng_idx, champ] = True
    else:
        semi = made.copy()
        masked = np.where(made, po_pf, -1e18)
        champ = masked.argmax(axis=1)
        won[rng_idx, champ] = True
    top2 = np.zeros((d, n), dtype=bool)
    po_order = np.argsort(-po_pf, axis=1)
    top2[rng_idx, po_order[:, 0]] = True
    if n > 1:
        top2[rng_idx, po_order[:, 1]] = True
    # Standing: 1 = first. lexsort wins then pf.
    stand = np.empty((d, n), dtype=float)
    stand[rng_idx[:, None], order] = np.arange(1, n + 1)[None, :]
    return {
        "made": made,
        "won": won,
        "semi": semi,
        "po_pf": po_pf,
        "top2": top2,
        "stand": stand,
        "rs_win_pct": wins / float(REG_SEASON_WEEKS),
    }


def _lineup_from_pts(pts: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Best 1QB/2RB/2WR/1TE/2FLEX. pts (D, W, P), pos codes 0-3. Returns (D, W)."""
    neg = -1e9
    qb = np.where(pos[None, None, :] == 0, pts, neg)
    rb = np.where(pos[None, None, :] == 1, pts, neg)
    wr = np.where(pos[None, None, :] == 2, pts, neg)
    te = np.where(pos[None, None, :] == 3, pts, neg)
    qb_s = np.sort(qb, axis=-1)[..., ::-1]
    rb_s = np.sort(rb, axis=-1)[..., ::-1]
    wr_s = np.sort(wr, axis=-1)[..., ::-1]
    te_s = np.sort(te, axis=-1)[..., ::-1]
    total = np.maximum(qb_s[..., 0], 0.0)
    n_rb = int(ROSTER["RB"])
    n_wr = int(ROSTER["WR"])
    total = total + np.maximum(rb_s[..., :n_rb], 0.0).sum(axis=-1)
    total = total + np.maximum(wr_s[..., :n_wr], 0.0).sum(axis=-1)
    total = total + np.maximum(te_s[..., 0], 0.0)
    # Remaining FLEX: drop the used starters by zeroing top-k in a copy of rank scores.
    used = np.zeros_like(pts, dtype=bool)
    qb_idx = np.argmax(qb, axis=-1)
    _mark(used, qb_idx, pos, 0)
    _mark_topk(used, rb, pos, 1, n_rb)
    _mark_topk(used, wr, pos, 2, n_wr)
    te_idx = np.argmax(te, axis=-1)
    _mark(used, te_idx, pos, 3)
    flex_pts = np.where((pos[None, None, :] >= 1) & ~used, pts, neg)
    flex_s = np.sort(flex_pts, axis=-1)[..., ::-1]
    total = total + np.maximum(flex_s[..., : int(ROSTER["FLEX"])], 0.0).sum(axis=-1)
    return total


def _mark(used: np.ndarray, idx: np.ndarray, pos: np.ndarray, code: int) -> None:
    d, w = idx.shape
    ii = np.arange(d)[:, None]
    ww = np.arange(w)[None, :]
    valid = pos[idx] == code
    used[ii, ww, idx] = used[ii, ww, idx] | valid


def _mark_topk(used: np.ndarray, scored: np.ndarray, pos: np.ndarray, code: int, k: int) -> None:
    order = np.argsort(-scored, axis=-1)
    d, w, _p = scored.shape
    ii = np.arange(d)[:, None]
    ww = np.arange(w)[None, :]
    for j in range(k):
        idx = order[..., j]
        valid = pos[idx] == code
        used[ii, ww, idx] = used[ii, ww, idx] | valid


def _pos_code(pos: str) -> int:
    return {"QB": 0, "RB": 1, "WR": 2, "TE": 3}.get(str(pos), -1)


def _player_draw_params(p: dict, n_weeks: int) -> tuple[float, float, float, int, int]:
    games = p.get("games") or 0.0
    ppg = p.get("ppg") or 0.0
    try:
        games = float(games)
    except (TypeError, ValueError):
        games = 0.0
    try:
        ppg = float(ppg) if ppg is not None else 0.0
    except (TypeError, ValueError):
        ppg = 0.0
    mu = (ppg * 0.5 if ppg else 0.0) if games < MIN_GAMES else ppg
    pos = str(p.get("pos") or "")
    base = float(WEEKLY_SIGMA.get(pos, 6.0))
    sigma = 0.55 * base + 0.45 * max(base, 0.35 * abs(mu))
    if games > 0:
        p_play = float(np.clip(games / float(n_weeks), 0.05, 0.95))
    else:
        raw = p.get("p_plays")
        try:
            p_play = float(raw) if raw is not None else 0.50
        except (TypeError, ValueError):
            p_play = 0.50
        p_play = float(np.clip(p_play, 0.05, 0.90))
    bye = _bye_week(p) or 0
    return mu, sigma, p_play, _pos_code(pos), bye


def sample_weekly_scores(
    rosters: dict[int, list[dict]],
    rng: np.random.Generator,
    n_draws: int,
    n_weeks: int = LINEUP_WEEKS,
    include_dst_k: bool = False,
) -> tuple[np.ndarray, list[int]]:
    """Monte Carlo starter points. X = I * max(0, mu + eps). Returns (D, T, W)."""
    slots = sorted(int(s) for s in rosters)
    d = max(1, int(n_draws))
    wks = max(1, int(n_weeks))
    out = np.zeros((d, len(slots), wks), dtype=float)
    pos_lookup = np.array([0, 1, 2, 3], dtype=int)
    _ = pos_lookup
    for ti, slot in enumerate(slots):
        raw = _realized_players(rosters.get(slot) or [])
        if not raw:
            continue
        params = [_player_draw_params(p, wks) for p in raw]
        mu = np.array([x[0] for x in params], dtype=float)
        sigma = np.array([x[1] for x in params], dtype=float)
        p_play = np.array([x[2] for x in params], dtype=float)
        pos = np.array([x[3] for x in params], dtype=int)
        bye = np.array([x[4] for x in params], dtype=int)
        p_n = len(mu)
        z = rng.standard_normal((d, wks, p_n))
        played = rng.random((d, wks, p_n)) < p_play[None, None, :]
        bye_m = np.zeros((wks, p_n), dtype=bool)
        for j, b in enumerate(bye):
            if 1 <= b <= wks:
                bye_m[b - 1, j] = True
        played = played & ~bye_m[None, :, :]
        pts = np.maximum(0.0, mu[None, None, :] + sigma[None, None, :] * z)
        pts = np.where(played & (pos[None, None, :] >= 0), pts, 0.0)
        skill = _lineup_from_pts(pts, pos)
        if include_dst_k:
            dst = rng.normal(DST_K_MU, DST_K_SIGMA, size=(d, wks))
            skill = skill + np.maximum(0.0, dst)
        out[:, ti, :] = skill
    return out, slots


def evaluate_league(
    rosters: dict[int, list[dict]],
    *,
    n_reg_weeks: int = REG_SEASON_WEEKS,
    n_weeks: int = LINEUP_WEEKS,
    playoff_format: dict | str | None = None,
) -> dict[int, dict[str, Any]]:
    """Per-slot championship outcomes for a completed snake (deterministic PPG)."""
    scores, slots = weekly_scores(rosters, n_weeks)
    n = len(slots)
    fmt = (
        get_playoff_format(playoff_format, n)
        if isinstance(playoff_format, str) or playoff_format is None
        else playoff_format
    )
    schedule = h2h_schedule(n, n_reg_weeks)
    wins, pf = regular_season(scores, schedule, n_reg_weeks)
    made, won, semi, playoff_pf, top2 = _playoff_one(
        scores, wins, pf, int(fmt.get("teams") or max(1, n // 2)), fmt, n_weeks=int(scores.shape[1])
    )
    out: dict[int, dict[str, Any]] = {}
    denom = float(n_reg_weeks) if n_reg_weeks else 1.0
    for i, slot in enumerate(slots):
        out[slot] = {
            "rs_win_pct": float(wins[i] / denom),
            "made_playoffs": bool(made[i]),
            "made_semifinal": bool(semi[i]),
            "won_title": bool(won[i]),
            "playoff_pf": float(playoff_pf[i]),
            "top2_playoff_scoring": bool(top2[i]),
            "playoff_format": fmt.get("name"),
        }
    return out


def evaluate_slot(rosters: dict[int, list[dict]], slot: int, **kwargs) -> dict[str, Any]:
    """Championship metrics for one snake slot (deterministic)."""
    all_out = evaluate_league(rosters, **kwargs)
    slot = int(slot)
    if slot in all_out:
        return all_out[slot]
    return {
        "rs_win_pct": 0.0,
        "made_playoffs": False,
        "made_semifinal": False,
        "won_title": False,
        "playoff_pf": 0.0,
        "top2_playoff_scoring": False,
    }


def summarize_mc(batch: dict[str, np.ndarray], slots: list[int]) -> dict[int, dict[str, Any]]:
    """Convert draw-level arrays into per-slot probabilities and percentiles."""
    made = batch["made"]
    won = batch["won"]
    semi = batch["semi"]
    rs = batch["rs_win_pct"]
    stand = batch["stand"]
    top2 = batch["top2"]
    d = made.shape[0]
    out: dict[int, dict[str, Any]] = {}
    for i, slot in enumerate(slots):
        p_po = float(made[:, i].mean())
        p_title = float(won[:, i].mean())
        p_semi = float(semi[:, i].mean())
        cond = (p_title / p_po) if p_po > 1e-12 else 0.0
        out[slot] = {
            "p_title": p_title,
            "p_playoff": p_po,
            "p_semifinal": p_semi,
            "p_title_given_playoff": cond,
            "rs_win_pct": float(rs[:, i].mean()),
            "median_standing": float(np.median(stand[:, i])),
            "stand_p10": float(np.percentile(stand[:, i], 10)),
            "stand_p50": float(np.percentile(stand[:, i], 50)),
            "stand_p90": float(np.percentile(stand[:, i], 90)),
            "p_top2_playoff_scoring": float(top2[:, i].mean()),
            "n_draws": int(d),
            "won_title": bool(p_title >= 0.5),
            "made_playoffs": bool(p_po >= 0.5),
            "playoff_pf": 0.0,
        }
    return out


def evaluate_league_mc(
    rosters: dict[int, list[dict]],
    *,
    n_draws: int = 400,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    n_reg_weeks: int = REG_SEASON_WEEKS,
    n_weeks: int = LINEUP_WEEKS,
    playoff_format: dict | str | None = None,
    include_dst_k: bool = False,
) -> dict[int, dict[str, Any]]:
    """Monte Carlo championship probabilities for every slot in a finished snake."""
    gen = rng if rng is not None else np.random.default_rng(seed)
    scores, slots = sample_weekly_scores(
        rosters, gen, n_draws=n_draws, n_weeks=n_weeks, include_dst_k=include_dst_k
    )
    n = len(slots)
    fmt = (
        get_playoff_format(playoff_format, n)
        if isinstance(playoff_format, str) or playoff_format is None
        else playoff_format
    )
    schedule = h2h_schedule(n, n_reg_weeks)
    wins, pf = regular_season(scores, schedule, n_reg_weeks)
    batch = _playoff_batch(scores, wins, pf, fmt)
    out = summarize_mc(batch, slots)
    for slot, row in out.items():
        row["playoff_format"] = fmt.get("name")
        row["include_dst_k"] = include_dst_k
    return out


def evaluate_slot_mc(rosters: dict[int, list[dict]], slot: int, **kwargs) -> dict[str, Any]:
    all_out = evaluate_league_mc(rosters, **kwargs)
    slot = int(slot)
    if slot in all_out:
        return all_out[slot]
    return {
        "p_title": 0.0,
        "p_playoff": 0.0,
        "p_semifinal": 0.0,
        "p_title_given_playoff": 0.0,
        "rs_win_pct": 0.0,
        "median_standing": 8.0,
        "stand_p10": 8.0,
        "stand_p50": 8.0,
        "stand_p90": 8.0,
        "p_top2_playoff_scoring": 0.0,
        "n_draws": 0,
        "won_title": False,
        "made_playoffs": False,
        "playoff_pf": 0.0,
    }


def wilson_interval(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval. k may be a fractional count (mean p × n)."""
    if n <= 0:
        return (0.0, 0.0)
    p = float(np.clip(k / n, 0.0, 1.0))
    z2 = z * z
    den = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / den
    marg = z * np.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / den
    return (float(max(0.0, center - marg)), float(min(1.0, center + marg)))


def bootstrap_mean_diff(
    a: np.ndarray,
    b: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 1000,
) -> tuple[float, float, float]:
    """Year-block bootstrap of mean(a) - mean(b). Returns (point, lo, hi)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = min(len(a), len(b))
    if n == 0:
        return (0.0, 0.0, 0.0)
    a, b = a[:n], b[:n]
    point = float(a.mean() - b.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return point, float(lo), float(hi)
