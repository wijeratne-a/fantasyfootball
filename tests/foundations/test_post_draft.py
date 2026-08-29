"""Post-draft optimizer is decision support only."""

from __future__ import annotations

from ppr_engine.foundations.post_draft import build_post_draft, trade_suggestions, waiver_suggestions
from ppr_engine.foundations.simulations import load_league_config


def _p(pid, pos, val):
    return {"player_id": pid, "pos": pos, "fixture_value": val}


def test_waivers_do_not_auto_execute():
    cfg = load_league_config()
    roster = [_p(f"QB{i}", "QB", 200 - i) for i in range(2)]
    roster += [_p(f"RB{i}", "RB", 180 - i) for i in range(3)]
    roster += [_p(f"WR{i}", "WR", 170 - i) for i in range(3)]
    roster += [_p(f"TE{i}", "TE", 140 - i) for i in range(2)]
    roster += [_p("K0", "K", 80), _p("K1", "K", 70), _p("DEF0", "DEF", 60)]
    avail = [_p("WRx", "WR", 220)]
    sug = waiver_suggestions(roster, avail, cfg, k=3)
    assert sug
    assert all(s["auto_execute"] is False for s in sug)
    trades = trade_suggestions(roster, [_p("RBx", "RB", 300)], cfg, k=2)
    assert all(t["auto_execute"] is False for t in trades)
    built = build_post_draft(roster, avail)
    assert built["auto_execute"] is False
    assert built["manifest"]["extra"]["auto_waivers"] is False
