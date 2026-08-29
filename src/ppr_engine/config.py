"""League scoring, sample windows, and elite-finish thresholds."""

from __future__ import annotations

# Historical pattern window and the season the draft rubric is applied to.
# 2010 is lag-only fuel so 2011 (first of 15 outcome years) has t-1 features.
SEASONS = list(range(2010, 2026))
APPLY_SEASON = 2026
ALL_SEASONS = SEASONS + [APPLY_SEASON]
# 15 outcome years. Walk-forward trains on every earlier season in SEASONS.
BACKTEST_SEASONS = list(range(2011, 2026))

# Calendar scheme eras (knowable on draft weekend of season T).
# Cover-3 / single-high peak after Seattle; Fangio two-high ~2019–2023.
ERA_SINGLE_HIGH = (2013, 2018)
ERA_TWO_HIGH = (2019, 2023)

# Default 8-team; CLI --league 6|8|10. 1QB / 2RB / 2WR / 2FLEX / 1TE, full PPR.
LEAGUE_TEAMS = 8
SUPPORTED_LEAGUE_SIZES = (6, 8, 10)
ROSTER = {"QB": 1, "RB": 2, "WR": 2, "FLEX": 2, "TE": 1}
SUPERFLEX = False  # 1QB; backup-QB haircut is gated on this (no change while False)
# PPR FLEX is WR-heavy; used for replacement ranks / VORP, not roster slots.
FLEX_REPLACEMENT_MIX = {"WR": 0.70, "RB": 0.25, "TE": 0.05}
LEAGUE_WINNER_ADP = 80  # outside top 80 (round 11+ / waiver in ~15-round 8-team)
DRAFT_ROUNDS = 15
DRAFT_SLOT = 1  # 1-indexed snake slot; CLI --slot overrides
# Candidate window around the current overall pick. After-slack is round-capped
# (see REACH_*); unlimited mispricing reaches are disabled.
DRAFT_WINDOW_BEFORE = 10
DRAFT_WINDOW_AFTER = 20
REACH_MISPRICING = 0.15
REACH_EARLY_LAST_ROUND = 3
REACH_MID_LAST_ROUND = 7
REACH_EARLY_ADP_SLACK = 8
REACH_MID_ADP_SLACK = 12
REACH_LATE_ADP_SLACK = 16
REACH_MIN_P_MODEL = 0.40
# DraftScore bands: PosWeight * (α P_market + β (P_model − P_market) + γ bonus + δ z(e_ppg)).
# PosWeight is the 8-team baseline; league.py scales QB/TE scarcity with N.
# δ is the expected-PPG term (value layer). Spec A P(elite) is frozen and does not include PPG.
DRAFT_BANDS = {
    "r1_3": {
        "rounds": (1, 3),
        "alpha": 0.7,
        "beta": 0.2,
        "gamma": 0.1,
        "delta": 0.10,
        "pos_weight": {"WR": 1.0, "RB": 1.0, "TE": 0.5, "QB": 0.2},
    },
    "r4_6": {
        "rounds": (4, 6),
        "alpha": 0.6,
        "beta": 0.4,
        "gamma": 0.2,
        "delta": 0.08,
        "pos_weight": {"WR": 0.9, "RB": 0.9, "TE": 0.7, "QB": 0.4},
    },
    "r7_plus": {
        "rounds": (7, 99),
        "alpha": 0.3,
        "beta": 0.5,
        "gamma": 0.3,
        "delta": 0.05,
        "pos_weight": {"WR": 0.8, "RB": 0.8, "TE": 0.6, "QB": 0.6},
    },
}
# Mid-band α/β/γ with PosWeight=1 for the round-neutral board score.
DRAFT_SCORE_BASE_BAND = "r4_6"
QB_FILLED_MULT = 0.15
# Keep the backup-QB haircut through the whole 15-round draft (do not lift at 12).
QB_BACKUP_FROM_ROUND = 16
TE_FILLED_MULT = 0.20
ZERO_STARTER_BOOST = 1.3
ZERO_STARTER_FROM_ROUND = 4
ZERO_WR_BOOST = 1.5  # stronger than generic hunger: Robust-WR / don't go Zero-WR
RB_STACK_PENALTY = 0.65  # extra RBs 4–6 deep while WR room is thin
WR_FLEX_BOOST = 1.15
RB_STACK_FROM_COUNT = 3
WR_FLEX_TARGET = 4  # 2 WR starters + WR-heavy FLEX
# Hard skip in draft_sim._allowed (not a soft roster_mult). () disables.
WR2_BEFORE_RB3_ROUNDS = (4, 6)

# Slot-conditional DraftScore + reach. Early = current shipped bands; turn is chalkier.
SLOT_PROFILES = {
    "early": {
        "slots": (1, 5),
        "weights": {
            "r1_3": {"alpha": 0.7, "beta": 0.2, "gamma": 0.1, "delta": 0.10},
            "r4_6": {"alpha": 0.6, "beta": 0.4, "gamma": 0.2, "delta": 0.08},
            "r7_plus": {"alpha": 0.3, "beta": 0.5, "gamma": 0.3, "delta": 0.05},
        },
        "REACH_LATE_ADP_SLACK": 16,
        "REACH_MISPRICING": 0.15,
    },
    "turn": {
        "slots": (6, 8),
        "weights": {
            "r1_3": {"alpha": 0.85, "beta": 0.2, "gamma": 0.1, "delta": 0.10},
            "r4_6": {"alpha": 0.6, "beta": 0.4, "gamma": 0.2, "delta": 0.08},
            "r7_plus": {"alpha": 0.3, "beta": 0.35, "gamma": 0.15, "delta": 0.05},
        },
        "REACH_LATE_ADP_SLACK": 12,
        "REACH_MISPRICING": 0.20,
    },
}


def profile_for_slot(slot: int, n_teams: int = LEAGUE_TEAMS) -> dict:
    """Weights + reach overrides for a 1-indexed snake slot.

    8-team: slots 1–5 early, 6–8 turn. Other sizes: last three slots are turn.
    Optional R1–6 sequence policy is merged from SLOT_R16_POLICY.
    """
    slot = int(slot)
    n = int(n_teams if n_teams is not None else LEAGUE_TEAMS)
    turn_from = max(2, n - 2)
    name = "turn" if slot >= turn_from else "early"
    raw = SLOT_PROFILES[name]
    try:
        from ppr_engine.slot_policy import r16_for_slot

        r16 = r16_for_slot(slot)
    except Exception:
        r16 = dict(SLOT_R16_POLICY.get(slot) or SLOT_R16_POLICY.get(str(slot)) or {})
    return {
        "name": name,
        "weights": {k: dict(v) for k, v in raw["weights"].items()},
        "REACH_LATE_ADP_SLACK": int(raw["REACH_LATE_ADP_SLACK"]),
        "REACH_MISPRICING": float(raw["REACH_MISPRICING"]),
        "r16": r16,
    }


# R1–6 sequence / window overrides by 1-indexed slot.
# Slot 4: no-reach TE overlay loses to ADP; in-window reach fails humans. Follow ADP.
# Slot 6: pre-draft top-2 TE as a *preference* (not a candidate lock), no reach.
# CIs include 0; n=15.
TURN_POLICY_SLOTS = (4, 6, 7, 8)
TE_TIER_SLOTS = (4, 6)
SLOT_R16_POLICY: dict[int, dict] = {
    6: {
        "te_early": "prefer",
        "te_use_precomputed_tier": True,
        "te_tier_k": 2,
        "te_fall_min": 0,
        "te_allow_reach": False,
    },
}
# Operating policy family by 1-indexed slot (8-team). hybrid starts ADP and
# may ENGINE_OVERRIDE; engine starts engine and falls back to ADP if blocked.
SLOT_FOLLOW: dict[int, str] = {
    1: "engine",
    2: "hybrid",
    3: "hybrid",
    4: "adp",
    5: "engine",
    6: "hybrid",  # policy_conflict: hybrid + no-reach TE prefer; see slot_policy_current.json
    7: "adp",
    8: "adp",
}


def follow_for_slot(slot: int) -> str:
    """Canonical follow mode from config/slot_policy_current.json."""
    try:
        from ppr_engine.slot_policy import follow_for_slot as _follow

        return _follow(slot)
    except Exception:
        return SLOT_FOLLOW.get(int(slot), "engine")


def queue_picker_for_slot(slot: int) -> str:
    """Pre-draft queue picker: hybrid/ADP seats write ADP; engine seats write engine."""
    fam = follow_for_slot(slot)
    return "adp" if fam in ("adp", "hybrid") else "engine"


# Extra 8-team queues besides CLI --slot: ADP/hybrid seats + slot 6 (TE prefer).
SLOT_QUEUE_PICKER: dict[int, str] = {
    s: queue_picker_for_slot(s) for s in range(1, 9) if queue_picker_for_slot(s) == "adp" or s == 6
}


ELITE_TE_P_MODEL = 0.70  # McBride/Kelce floor; mid TE is not a positional advantage
ELITE_TE_TIER_K = 2  # pre-draft top-K TEs by blended market/model/weekly value
ELITE_TE_BLEND_MARKET = 0.40
ELITE_TE_BLEND_MODEL = 0.40
ELITE_TE_BLEND_PPG = 0.20
TE_FORCE_LAST_ROUND = 4
TE_PREFER_MULT = 1.08  # slot-6 overlay: boost eligible TE, never lock out RB/WR
# Force never reaches: ADP must be <= current overall pick (at-market or a fall).
ELITE_QB_P_MODEL = 0.75  # generational dual-threat bar to spend an early pick
EARLY_QB_WAIT_MULT = 0.45  # extra wait unless dual-threat AND value
EARLY_TE_WAIT_MULT = 0.35  # mid-TE in rounds 1–3
VORP_MIX = 0.03  # default if round unknown
VORP_MIX_EARLY = 0.03  # rounds 1–6
VORP_MIX_LATE = 0.025  # rounds 7+: slightly lighter; e_ppg already sits in DraftScore δ
BYE_CLUSTER_PENALTY = 0.12  # fraction of VORP shaved when bye stacks at a position
LINEUP_WEEKS = 17
HEALTH_SHRINK_K = 8
P_MARKET_SMOOTH_WINDOW = 3  # ± ranks for local elite-rate smoother
P_MARKET_SHRINK_K = 8
ARCHETYPE_BONUS_DUAL_THREAT = 0.05
ARCHETYPE_BONUS_YEAR2_WR = 0.03
ARCHETYPE_BONUS_CHECKLIST = 0.05
ARCHETYPE_BONUS_BREAKOUT = 0.08  # scaled by breakout_score_wr in rounds 4–8 only
ARCHETYPE_PENALTY_COMMITTEE_RB = -0.03
YEAR2_WR_TARGET_SHARE = 0.18
BREAKOUT_WR_ROUNDS = (4, 8)
# Pocket QB "high-volume" bar for qb_tier=2 (lagged; not this-year volume).
QB_TIER2_ATTEMPTS = 550
QB_TIER2_XFP_PG = 18.0
# Ridge for E[PPG | plays]. Separate from frozen spec A logit.
EP_L2 = 1.0
EP_PPG_CLIP = (0.0, 45.0)

# Scoring: 1.0 PPR, 4-pt passing TD, 6-pt rush/rec TD, standard yardage/turnovers.
PASS_YD_PTS = 1.0 / 25.0
RUSH_YD_PTS = 0.1
REC_YD_PTS = 0.1
REC_PTS = 1.0
PASS_TD_PTS = 4.0
RUSH_TD_PTS = 6.0
REC_TD_PTS = 6.0
INT_PTS = -2.0
FUM_LOST_PTS = -2.0
TWO_PT_PTS = 2.0

MIN_GAMES = 8
ELITE_N = {"QB": 12, "RB": 24, "WR": 24, "TE": 12}
# Prior-year games below this = short sample (sleeper label; spec A still haircuts P(elite)).
SHORT_SAMPLE_GAMES = 12
SHORT_SAMPLE_PENALTY = 0.75  # spec A only; spec D uses shrinkage + prev_games instead
SHRINK_K = 8  # James-Stein-style: (n*x + k*pos_mean) / (n+k)
# WOPR (Hermsmeyer) and RB weighted opportunity (PPR points per touch).
WOPR_TARGET_W = 1.5
WOPR_AIR_YARDS_W = 0.7
RB_TARGET_WOP = 1.57
RB_CARRY_WOP = 0.60
# Late + high P(elite) + full prior season. Old "4/5 + ADP>80" is late_unproven only.
SLEEPER_P_ELITE = 0.40
SKILL_POSITIONS = ("QB", "RB", "WR", "TE")

# --- Championship evaluation (H2H + playoffs + Monte Carlo) ---
CHAMPIONSHIP_SEED = 2026
MC_DRAWS = 400
MC_DRAWS_FAST = 120
MC_OPPONENT_REPLICATES = 3
# Default matches a common 8-team ESPN bracket, not aggregate 15–17 among qualifiers.
PLAYOFF_FORMAT_NAME = "bracket_w15_sf_w16_17"
PLAYOFF_FORMATS = {
    "aggregate_15_17": {
        "name": "aggregate_15_17",
        "teams": 4,
        "semifinal_weeks": (),
        "championship_weeks": (15, 16, 17),
        "seeding": "wins_then_points_for",
        "tie_breaker": "points_for",
        "mode": "aggregate",
    },
    "bracket_w15_sf_w16": {
        "name": "bracket_w15_sf_w16",
        "teams": 4,
        "semifinal_weeks": (15,),
        "championship_weeks": (16,),
        "seeding": "wins_then_points_for",
        "tie_breaker": "points_for",
        "mode": "bracket",
    },
    "bracket_w15_sf_w16_17": {
        "name": "bracket_w15_sf_w16_17",
        "teams": 4,
        "semifinal_weeks": (15,),
        "championship_weeks": (16, 17),
        "seeding": "wins_then_points_for",
        "tie_breaker": "points_for",
        "mode": "bracket",
    },
}
# Position-specific weekly residual around season PPG (PPR points). Not a fitted dist.
WEEKLY_SIGMA = {"QB": 6.5, "RB": 7.5, "WR": 7.0, "TE": 5.5}
# Combined DST+K streamer — identical mean for every team; noise only in MC sensitivity.
DST_K_MU = 14.0
DST_K_SIGMA = 9.0
USE_DYNAMIC_VORP = False  # ablation: static VORP +0.4pp title and +1.2 starter EV vs blend
DYNAMIC_VORP_BLEND = 0.5  # 0 = static replacement only; 1 = next-pick only
# Opponent softmax temperature (ADP-distance). Lower = greedier.
OPPONENT_TAU = {
    "adp": 0.35,
    "adp_value": 2.5,
    "human": 5.5,
    "market": 3.5,
}

# |r| = 0.50 maps to 10. Smaller |r| is typical with n ≈ 60–120.
CORR_R_FOR_TEN = 0.50

USER_AGENT = (
    "Mozilla/5.0 (compatible; PPRFantasyEngine/0.1; +local-research; respectful)"
)
HTTP_TIMEOUT = 20.0
HTTP_PAUSE_S = 0.4

# ADP snapshot freshness. Locked ENGINE/CONSENSUS is blocked after BLOCK hours.
ADP_FRESH_HOURS_WARNING = 24
ADP_FRESH_HOURS_BLOCK = 72
ADP_FORMAT = "8team_ppr"
ADP_SOURCE = "ffc"

# Live availability overlay. Production scoring stays off until overlay_gate.json passes.
LIVE_OVERLAY_PRODUCTION = False
LIVE_OVERLAY_POLICY = "off"  # off | official | high_confidence | full
OVERLAY_BACKTEST_SEASONS = list(range(2018, 2026))
OVERLAY_ASOF_MD = ((8, 15), (8, 25), (9, 1))

FFC_ADP_URL = "https://fantasyfootballcalculator.com/api/v1/adp/ppr"
NFLDATA_GAMES_URL = (
    "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
)
OC_WIKI_URL = (
    "https://en.wikipedia.org/wiki/List_of_current_National_Football_League_offensive_coordinators"
)
DC_WIKI_URL = (
    "https://en.wikipedia.org/wiki/List_of_current_National_Football_League_defensive_coordinators"
)
WIKI_PARSE_API = "https://en.wikipedia.org/w/api.php"

# --- Separate 6-team 26-round product (does NOT mutate 8-team production defaults) ---
# Frozen 8-team surfaces keep LEAGUE_TEAMS=8, ROSTER, DRAFT_ROUNDS=15, scoring lock.
# Listed starters: 2QB / 3RB / 3WR / 2TE / 3FLEX / 2K / 1DEF = 16. Bench = 26-16 = 10.
# The product brief's "26-12=14" does not match that starter list; listed slots win.
SIX_TEAM_26_PROFILE_ID = "six_team_26round_v1"
SIX_TEAM_26_TEAMS = 6
SIX_TEAM_26_ROUNDS = 26
SIX_TEAM_26_STARTERS = {
    "QB": 2,
    "RB": 3,
    "WR": 3,
    "TE": 2,
    "FLEX": 3,
    "K": 2,
    "DEF": 1,
}
SIX_TEAM_26_FLEX_POSITIONS = ("RB", "WR", "TE")
SIX_TEAM_26_BENCH = SIX_TEAM_26_ROUNDS - sum(SIX_TEAM_26_STARTERS.values())
SIX_TEAM_26_PROFILE = {
    "profile_id": SIX_TEAM_26_PROFILE_ID,
    "n_teams": SIX_TEAM_26_TEAMS,
    "n_rounds": SIX_TEAM_26_ROUNDS,
    "starters": dict(SIX_TEAM_26_STARTERS),
    "flex_positions": list(SIX_TEAM_26_FLEX_POSITIONS),
    "bench": SIX_TEAM_26_BENCH,
    "scoring_lock_id": "ppr_8team_v1",
    "scoring_lock_hash": "dae0e05e986e5fe0",
    "mutates_eight_team_defaults": False,
}
