"""Optional local-cache builders. Research-only writes under output/foundations.

Does not refresh remote data. Does not write boards, picks, or FSE files.
"""

from __future__ import annotations

from ppr_engine.foundations._paths import FOUNDATIONS_OUTPUT, ensure_foundation_dirs
from ppr_engine.foundations.explainability import build_explainability
from ppr_engine.foundations.external_projections import build_external_archive
from ppr_engine.foundations.injuries import build_injury_archive
from ppr_engine.foundations.opportunity import build_opportunity_tables
from ppr_engine.foundations.provenance import write_manifest, write_research_table
from ppr_engine.foundations.rookies import build_rookie_foundation
from ppr_engine.foundations.routes import build_route_adapter
from ppr_engine.foundations.team_context import build_team_context
from ppr_engine.foundations.touchdowns import build_td_component


def run_local_cache_build(*, target_season: int = 2026) -> dict:
    ensure_foundation_dirs()
    opp = build_opportunity_tables(target_season=target_season, load_cache=True)
    inj = build_injury_archive(current_season=target_season, load_cache=True)
    routes = build_route_adapter()
    team = build_team_context(load_cache=True)
    # TD priors from opportunity player-week plus raw counting TDs on player_weeks via assessment.
    td = build_td_component(opp["player_week"], target_season=target_season)
    rook = build_rookie_foundation(load_cache=True)
    ext = build_external_archive()
    expl = build_explainability()
    artifacts = {}
    if not opp["player_week"].empty:
        artifacts["player_week"] = str(write_research_table(opp["player_week"], "opportunity_player_week"))
        artifacts["team_week"] = str(write_research_table(opp["team_week"], "opportunity_team_week"))
        artifacts["season"] = str(write_research_table(opp["season"], "opportunity_season_pit"))
    write_manifest("opportunity_player_week", opp["manifest"], dest_dir=FOUNDATIONS_OUTPUT)
    write_manifest("injury_eligibility_archive", inj["manifest"], dest_dir=FOUNDATIONS_OUTPUT)
    write_manifest("route_usage_adapter", routes["manifest"], dest_dir=FOUNDATIONS_OUTPUT)
    write_manifest("team_context", team["manifest"], dest_dir=FOUNDATIONS_OUTPUT)
    write_manifest("touchdown_opportunity_research", td["manifest"], dest_dir=FOUNDATIONS_OUTPUT)
    write_manifest("rookie_research_foundation", rook["manifest"], dest_dir=FOUNDATIONS_OUTPUT)
    write_manifest("external_projection_archive", ext["manifest"], dest_dir=FOUNDATIONS_OUTPUT)
    write_manifest("explainability_data_health", expl["manifest"], dest_dir=FOUNDATIONS_OUTPUT)
    return {
        "opportunity": {
            "player_week_n": len(opp["player_week"]),
            "team_week_n": len(opp["team_week"]),
            "season_n": len(opp["season"]),
            "crosswalk_unresolved": len(opp["crosswalk"].unresolved),
            "assessment": opp["assessment"],
        },
        "injuries": {
            "events_n": len(inj["events"]),
            "current_status": inj["manifest"]["extra"]["current_season_status"],
            "assessment": inj["assessment"],
        },
        "routes": routes["assessment"],
        "team_context": {
            "team_week_n": len(team["team_week"]),
            "team_season_n": len(team["team_season"]),
            "coaching_n": len(team["coaching_events"]),
            "ol": team["ol_assessment"],
        },
        "touchdowns": {"priors_n": len(td["priors"]), "priors": td["priors"].to_dict(orient="records") if not td["priors"].empty else []},
        "rookies": {
            "years_exp_zero_nfl_n": len(rook["years_exp_zero_nfl_stats"]),
            "college": rook["college"],
            "assessment": rook["assessment"],
        },
        "external": ext["assessment"],
        "explainability": expl["data_health"],
        "artifacts": artifacts,
    }
