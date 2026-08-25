"""Experiment manifest for every title-rate artifact. Compare only when keys match."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ppr_engine.config import (
    BACKTEST_SEASONS,
    CHAMPIONSHIP_SEED,
    DRAFT_ROUNDS,
    LEAGUE_TEAMS,
    MC_DRAWS,
    PLAYOFF_FORMAT_NAME,
    REACH_EARLY_ADP_SLACK,
    REACH_LATE_ADP_SLACK,
    REACH_MID_ADP_SLACK,
    REACH_MIN_P_MODEL,
    REACH_MISPRICING,
)

COMPARE_KEYS = (
    "league_size",
    "slots_evaluated",
    "seasons",
    "opponent_population",
    "draft_picker",
    "candidate_window_config",
    "playoff_format",
    "weekly_outcome_mode",
    "mc_draws",
    "random_seed",
    "replacement_ppg_source",
    "metric_definition",
)


def window_config() -> str:
    return (
        f"r1-3:+{REACH_EARLY_ADP_SLACK}; "
        f"r4-7:+{REACH_MID_ADP_SLACK} mis>={REACH_MISPRICING} p>={REACH_MIN_P_MODEL}; "
        f"r8:+{REACH_LATE_ADP_SLACK}; turn late slack from SLOT_PROFILES"
    )


def make_manifest(
    *,
    artifact: str,
    league_size: int = LEAGUE_TEAMS,
    slots_evaluated: list[int] | None = None,
    target_slot: int | None = None,
    seasons: list[int] | None = None,
    opponent_population: str = "adp_greedy",
    draft_picker: str = "engine_shipped",
    candidate_window_config: str | None = None,
    playoff_format: str = PLAYOFF_FORMAT_NAME,
    weekly_outcome_mode: str = "realized",
    mc_draws: int | None = None,
    random_seed: int | None = None,
    replacement_ppg_source: str = "leave_one_year_hist",
    metric_definition: str = "title_rate",
    tested_variable: str | None = None,
    production: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    slots = list(slots_evaluated or list(range(1, int(league_size) + 1)))
    seas = [int(s) for s in (seasons if seasons is not None else BACKTEST_SEASONS)]
    out = {
        "artifact": artifact,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "league_size": int(league_size),
        "slots_evaluated": slots,
        "target_slot": target_slot,
        "seasons": seas,
        "n_seasons": len(seas),
        "n_team_seasons": len(seas) * len(slots),
        "draft_rounds": DRAFT_ROUNDS,
        "opponent_population": opponent_population,
        "draft_picker": draft_picker,
        "candidate_window_config": candidate_window_config or window_config(),
        "playoff_format": playoff_format,
        "weekly_outcome_mode": weekly_outcome_mode,
        "mc_draws": mc_draws,
        "random_seed": random_seed,
        "replacement_ppg_source": replacement_ppg_source,
        "metric_definition": metric_definition,
        "tested_variable": tested_variable,
        "production": bool(production),
    }
    if extra:
        out.update(extra)
    return out


def shipped_draft_manifest(n_teams: int = LEAGUE_TEAMS) -> dict[str, Any]:
    return make_manifest(
        artifact="draft_backtest",
        league_size=n_teams,
        slots_evaluated=list(range(1, n_teams + 1)),
        target_slot=None,
        seasons=list(BACKTEST_SEASONS),
        opponent_population="adp_greedy",
        draft_picker="engine_shipped",
        weekly_outcome_mode="realized",
        mc_draws=None,
        random_seed=None,
        replacement_ppg_source="leave_one_year_hist",
        metric_definition="title_rate",
        production=True,
        extra={"paired_baseline": "adp_greedy_same_slot"},
    )


def championship_audit_manifest(n_teams: int = LEAGUE_TEAMS) -> dict[str, Any]:
    return make_manifest(
        artifact="championship_audit",
        league_size=n_teams,
        slots_evaluated=list(range(1, n_teams + 1)),
        target_slot=None,
        seasons=list(BACKTEST_SEASONS),
        opponent_population="adp_greedy",
        draft_picker="engine_shipped",
        weekly_outcome_mode="monte_carlo",
        mc_draws=MC_DRAWS,
        random_seed=CHAMPIONSHIP_SEED,
        replacement_ppg_source="leave_one_year_hist",
        metric_definition="title_probability",
        production=False,
        extra={"paired_baseline": "adp_greedy_same_slot"},
    )


def compare_key(m: dict) -> tuple:
    return tuple(
        _freeze(m.get(k))
        for k in COMPARE_KEYS
    )


def _freeze(v):
    if isinstance(v, list):
        return tuple(v)
    return v


def _keys_for(a: dict, b: dict) -> tuple[str, ...]:
    keys = list(COMPARE_KEYS)
    realized = a.get("weekly_outcome_mode") == "realized" and b.get("weekly_outcome_mode") == "realized"
    if realized:
        keys = [k for k in keys if k not in ("mc_draws", "random_seed")]
    return tuple(keys)


def comparable(a: dict | None, b: dict | None) -> bool:
    if not a or not b:
        return False
    return all(_freeze(a.get(k)) == _freeze(b.get(k)) for k in _keys_for(a, b))


def diffs(a: dict, b: dict) -> list[str]:
    out = []
    for k in _keys_for(a, b):
        if _freeze(a.get(k)) != _freeze(b.get(k)):
            out.append(f"{k}: {a.get(k)!r} ≠ {b.get(k)!r}")
    return out


def manifest_markdown(m: dict | None, heading: str = "Experiment manifest") -> list[str]:
    if not m:
        return [f"## {heading}", "", "(missing)", ""]
    rows = [
        ("artifact", m.get("artifact")),
        ("league_size", m.get("league_size")),
        ("slots_evaluated", m.get("slots_evaluated")),
        ("target_slot", m.get("target_slot")),
        ("seasons", f"{(m.get('seasons') or [None])[0]}–{(m.get('seasons') or [None])[-1]} (n={m.get('n_seasons')})"),
        ("opponent_population", m.get("opponent_population")),
        ("draft_picker", m.get("draft_picker")),
        ("candidate_window_config", m.get("candidate_window_config")),
        ("playoff_format", m.get("playoff_format")),
        ("weekly_outcome_mode", m.get("weekly_outcome_mode")),
        ("mc_draws", m.get("mc_draws")),
        ("random_seed", m.get("random_seed")),
        ("replacement_ppg_source", m.get("replacement_ppg_source")),
        ("metric_definition", m.get("metric_definition")),
        ("tested_variable", m.get("tested_variable")),
        ("production", m.get("production")),
    ]
    lines = [
        f"## {heading}",
        "",
        "| Field | Value |",
        "|---|---|",
    ]
    for k, v in rows:
        lines.append(f"| `{k}` | {v} |")
    lines.append("")
    return lines
