"""Reconcile title-rate artifacts. Compare only when experiment manifests match."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from ppr_engine.config import BACKTEST_SEASONS, CHAMPIONSHIP_SEED, LEAGUE_TEAMS, MC_DRAWS, OVERLAY_BACKTEST_SEASONS
from ppr_engine.experiment_manifest import (
    championship_audit_manifest,
    comparable,
    diffs,
    make_manifest,
    manifest_markdown,
    shipped_draft_manifest,
)
from ppr_engine.paths import OUTPUT_DIR, REPORTS_DIR, ensure_dirs
from ppr_engine.scoring_spec import assert_locked_scoring


def _load_json(name: str) -> dict | None:
    path = OUTPUT_DIR / name
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _pct(v) -> str:
    if v is None:
        return "—"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    if x > 1.5:
        return f"{x:.1f}%"
    return f"{100.0 * x:.1f}%"


def reconstruct_manifests() -> dict[str, dict]:
    """Attach canonical manifests to existing title-rate JSON files."""
    out: dict[str, dict] = {}

    draft = _load_json("draft_backtest.json")
    if draft:
        m = draft.get("experiment_manifest") or shipped_draft_manifest(int(draft.get("n_teams") or 8))
        draft["experiment_manifest"] = m
        (OUTPUT_DIR / "draft_backtest.json").write_text(json.dumps(draft, indent=2, default=str))
        h = draft.get("heuristic") or {}
        e, a = h.get("engine") or {}, h.get("adp") or {}
        s1 = (h.get("by_slot") or {}).get("1") or {}
        out["draft_backtest_global"] = {
            "label": "Draft backtest · all slots",
            "manifest": m,
            "engine_title": e.get("mean_title_rate"),
            "adp_title": a.get("mean_title_rate"),
            "n": e.get("n"),
            "notes": "Realized PPG championship after snake. 15y × 8 slots = 120 team-seasons.",
        }
        m1 = make_manifest(
            artifact="draft_backtest_slot1",
            league_size=int(draft.get("n_teams") or 8),
            slots_evaluated=[1],
            target_slot=1,
            seasons=list(draft.get("window") or BACKTEST_SEASONS),
            weekly_outcome_mode="realized",
            replacement_ppg_source="leave_one_year_hist",
            metric_definition="title_rate",
            production=True,
        )
        out["draft_backtest_slot1"] = {
            "label": "Draft backtest · slot 1",
            "manifest": m1,
            "engine_title": (s1.get("engine") or {}).get("mean_title_rate"),
            "adp_title": (s1.get("adp") or {}).get("mean_title_rate"),
            "n": (s1.get("engine") or {}).get("n"),
            "notes": "Same runner as global, slot 1 only. 4 titles / 15 years ≈ 26.7%.",
        }

    champ = _load_json("championship_audit.json")
    if champ:
        m = champ.get("experiment_manifest") or championship_audit_manifest(int(champ.get("n_teams") or 8))
        champ["experiment_manifest"] = m
        (OUTPUT_DIR / "championship_audit.json").write_text(json.dumps(champ, indent=2, default=str))
        e, a = champ.get("engine") or {}, champ.get("adp") or {}
        out["championship_mc"] = {
            "label": "Championship audit · MC",
            "manifest": m,
            "engine_title": e.get("mean_p_title"),
            "adp_title": a.get("mean_p_title"),
            "n": e.get("n"),
            "notes": "Same drafts as draft-backtest; weekly noise, 400 draws, seed 2026.",
        }
        m_det = dict(m)
        m_det["weekly_outcome_mode"] = "realized"
        m_det["mc_draws"] = None
        m_det["metric_definition"] = "title_rate"
        m_det["artifact"] = "championship_audit_deterministic"
        out["championship_det"] = {
            "label": "Championship audit · deterministic",
            "manifest": m_det,
            "engine_title": e.get("det_title_rate"),
            "adp_title": None,
            "n": e.get("n"),
            "notes": "det_title_rate on the same 120 team-seasons. Matches draft-backtest 9.2%.",
        }

    overlay = _load_json("overlay_backtest.json")
    if overlay:
        m = overlay.get("experiment_manifest") or make_manifest(
            artifact="overlay_backtest",
            slots_evaluated=[1],
            target_slot=1,
            seasons=list(OVERLAY_BACKTEST_SEASONS),
            weekly_outcome_mode="realized",
            replacement_ppg_source="leave_one_year_hist",
            tested_variable="injury_overlay_policy",
            production=False,
        )
        overlay["experiment_manifest"] = m
        (OUTPUT_DIR / "overlay_backtest.json").write_text(json.dumps(overlay, indent=2, default=str))
        pooled = (overlay.get("gate") or {}).get("pooled") or {}
        none = pooled.get("none") or {}
        out["overlay_slot1_2018_2025"] = {
            "label": "Overlay none · slot 1 · 2018–2025",
            "manifest": m,
            "engine_title": none.get("engine_title_rate"),
            "adp_title": None,
            "n": 7,
            "notes": "Seven seasons only. 1/7 ≈ 14.3%. Not comparable to 2011–2025 slot-1 26.7%.",
        }

    media = _load_json("media_draft_backtest.json")
    if media:
        m = media.get("experiment_manifest") or make_manifest(
            artifact="media_draft_backtest",
            slots_evaluated=[1],
            target_slot=1,
            seasons=list(BACKTEST_SEASONS),
            weekly_outcome_mode="realized",
            replacement_ppg_source=str(
                (media.get("experiment_manifest") or {}).get("replacement_ppg_source")
                or "leave_one_year_hist"
            ),
            tested_variable="media_strategy_tag",
            production=False,
        )
        media["experiment_manifest"] = m
        (OUTPUT_DIR / "media_draft_backtest.json").write_text(json.dumps(media, indent=2, default=str))
        pooled = media.get("policy_pooled_2011_2025_slot1") or {}
        out["media_engine_slot1"] = {
            "label": "Media runner · engine · slot 1",
            "manifest": m,
            "engine_title": (pooled.get("engine") or {}).get("title_rate"),
            "adp_title": (pooled.get("adp") or {}).get("title_rate"),
            "n": (pooled.get("engine") or {}).get("n"),
            "notes": (
                "Comparable to draft_backtest_slot1 only if replacement_ppg_source "
                "and draft_picker match. Older runs used same-year replacement."
            ),
        }
    return out


def run_consistency_audit() -> dict:
    ensure_dirs()
    assert_locked_scoring(where="consistency_audit")
    rows = reconstruct_manifests()
    pairs = []
    labels = list(rows.keys())
    for i, a in enumerate(labels):
        for b in labels[i + 1 :]:
            ma, mb = rows[a]["manifest"], rows[b]["manifest"]
            ok = comparable(ma, mb)
            pairs.append(
                {
                    "a": rows[a]["label"],
                    "b": rows[b]["label"],
                    "comparable": ok,
                    "diffs": [] if ok else diffs(ma, mb),
                }
            )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "league_size": LEAGUE_TEAMS,
        "rule": (
            "Compare title rates only when league_size, slots, seasons, opponent, "
            "picker, window, playoff format, weekly outcome mode, MC draws/seed, "
            "replacement source, and metric definition match. The tested variable "
            "may differ."
        ),
        "artifacts": {
            k: {
                "label": v["label"],
                "engine_title": v["engine_title"],
                "adp_title": v["adp_title"],
                "n": v["n"],
                "notes": v["notes"],
                "manifest": v["manifest"],
            }
            for k, v in rows.items()
        },
        "pairs": pairs,
        "reconciliation": [
            {
                "claim": "9.2% engine vs 12.5% ADP",
                "source": "draft_backtest_global + championship_audit det_title_rate",
                "status": "same experiment",
                "detail": (
                    "Realized title rate on 120 team-seasons (2011–2025 × 8 slots). "
                    "Championship audit stores this as det_title_rate=0.0917."
                ),
            },
            {
                "claim": "11.3% engine vs 12.5% ADP",
                "source": "championship_audit mean_p_title",
                "status": "not comparable to 9.2% without noting weekly_outcome_mode",
                "detail": (
                    f"Monte Carlo weekly outcomes, {MC_DRAWS} draws, seed {CHAMPIONSHIP_SEED}. "
                    "Same drafts and slots as the 9.2% realized rate. MC adds week noise; "
                    "ADP stays near 12.5% because greedy rosters are more stable week-to-week."
                ),
            },
            {
                "claim": "27% engine vs 20% ADP",
                "source": "draft_backtest_slot1",
                "status": "not comparable to the 8-slot pool",
                "detail": (
                    "Slot 1 only, 15 years. 4 engine titles / 15 vs 3 ADP titles / 15. "
                    "Pooling slots 4/7/8 (where engine loses) pulls the global rate to 9.2%."
                ),
            },
            {
                "claim": "6.7% engine vs 20% ADP on the first media table",
                "source": "media_draft_backtest (superseded run)",
                "status": "resolved — runner mismatch, not a real engine collapse",
                "detail": (
                    "The first media run used same-year replacement PPG. After standardizing "
                    "on leave-one-year hist, media engine slot-1 is 26.7% vs ADP 20.0% — "
                    "the same as draft_backtest_slot1. Do not cite 6.7%."
                ),
            },
            {
                "claim": "14.3% overlay slot-1 title",
                "source": "overlay_backtest none policy",
                "status": "not comparable — season filter",
                "detail": (
                    "2018–2025 only (7 years), slot 1. One title in seven years. "
                    "August as-of dates are empty in nflverse; this is week-1-close, not draft-day."
                ),
            },
        ],
        "production_unchanged": True,
    }
    (OUTPUT_DIR / "consistency_audit.json").write_text(json.dumps(payload, indent=2, default=str))
    _prepend_existing_reports(rows)
    _write_report(payload)
    print(f"  consistency pairs={len(pairs)} comparable={sum(1 for p in pairs if p['comparable'])}")
    return payload


def _prepend_existing_reports(rows: dict) -> None:
    mapping = [
        ("volume_06_draft_score.md", (rows.get("draft_backtest_global") or {}).get("manifest")),
        ("championship_audit.md", (rows.get("championship_mc") or {}).get("manifest")),
        ("overlay_backtest.md", (rows.get("overlay_slot1_2018_2025") or {}).get("manifest")),
        ("media_draft_backtest.md", (rows.get("media_engine_slot1") or {}).get("manifest")),
    ]
    for name, man in mapping:
        path = REPORTS_DIR / name
        if not path.exists() or not man:
            continue
        text = path.read_text()
        if "## Experiment manifest" in text:
            continue
        block = "\n".join(manifest_markdown(man)) + "\n"
        # Insert after the first heading block (title + blank + optional italic line).
        parts = text.split("\n", 4)
        if len(parts) >= 3:
            path.write_text("\n".join(parts[:3]) + "\n\n" + block + "\n".join(parts[3:]))
        else:
            path.write_text(block + text)


def _write_report(payload: dict) -> None:
    arts = payload.get("artifacts") or {}
    lines = [
        "# Backtest consistency audit",
        "",
        payload.get("rule") or "",
        "",
        "## Title-rate artifacts (do not pool these numbers)",
        "",
        "| Artifact | Engine title | ADP title | n | Comparable to shipped global? |",
        "|---|---:|---:|---:|---|",
    ]
    shipped = (arts.get("draft_backtest_global") or {}).get("manifest")
    for row in arts.values():
        ok = comparable(shipped, row.get("manifest"))
        lines.append(
            f"| {row['label']} | {_pct(row.get('engine_title'))} | {_pct(row.get('adp_title'))} | "
            f"{row.get('n') or '—'} | {'yes' if ok else 'no'} |"
        )
    lines += ["", "## Why the headline numbers disagree", ""]
    for rec in payload.get("reconciliation") or []:
        lines += [
            f"### {rec['claim']}",
            "",
            f"**{rec['status']}** — {rec['source']}",
            "",
            rec["detail"],
            "",
        ]
    lines += [
        "## Pairwise comparability",
        "",
        "| A | B | Comparable | Blocking diffs |",
        "|---|---|---|---|",
    ]
    for p in payload.get("pairs") or []:
        d = "; ".join(p.get("diffs") or []) or "—"
        if len(d) > 160:
            d = d[:157] + "…"
        lines.append(f"| {p['a']} | {p['b']} | {'yes' if p['comparable'] else 'no'} | {d} |")
    lines += [
        "",
        "Production DraftScore, health, queue, and SLOT_FOLLOW are unchanged. "
        "Overlay and media remain research artifacts.",
        "",
    ]
    if shipped:
        lines.extend(manifest_markdown(shipped, heading="Shipped global manifest (reference)"))
    path = REPORTS_DIR / "consistency_audit.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"  wrote {path}")
