"""FSE 14-day transcript monitor: research-only, fixture-driven, no live YouTube."""

from __future__ import annotations

import ast
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from ppr_engine.fse_claims import (
    apply_expiry,
    extract_claims,
    independent_source_count,
    player_index,
    resolve_mention,
)
from ppr_engine.fse_transcript_monitor import (
    CHANNEL_ID,
    FSEMonitorWriteBlocked,
    FSEUndatedRejected,
    filter_index,
    guarded_write,
    in_window,
    join_draft_prep_context,
    refuse_score_write,
    require_published_at,
    run_monitor,
    save_transcript,
    SCORE_DENYLIST,
    verify_channel,
    window_bounds,
)
from ppr_engine.fse_verification import apply_logged_confirmation, default_verification
from ppr_engine.paths import PACKAGE_DIR
from ppr_engine.scoring_spec import LOCKED_HASH, scoring_hash

AS_OF = "2026-08-28"

BOARD = pd.DataFrame(
    [
        {"player_id": "00-0039139", "player_name": "Jahmyr Gibbs", "pos": "RB", "team": "DET", "adp": 1.5, "e_ppg": 18.1, "e_games": 12.6, "e_points": 229.9, "team_change": False, "adp_vs_roster_conflict": False, "limited_history": False, "overlay_applied_to_e_games": False, "data_completeness_tier": "high", "ds_r1_rank": 3},
        {"player_id": "00-0035676", "player_name": "A.J. Brown", "pos": "WR", "team": "PHI", "adp": 12.0, "e_ppg": 15.0, "e_games": 14.0, "e_points": 210.0, "team_change": False, "adp_vs_roster_conflict": True, "limited_history": False, "overlay_applied_to_e_games": False, "data_completeness_tier": "high", "ds_r1_rank": 8},
        {"player_id": "00-0039032", "player_name": "Chase Brown", "pos": "RB", "team": "CIN", "adp": 24.0, "e_ppg": 12.0, "e_games": 14.0, "e_points": 168.0, "team_change": False, "adp_vs_roster_conflict": False, "limited_history": False, "overlay_applied_to_e_games": False, "data_completeness_tier": "high", "ds_r1_rank": 20},
        {"player_id": "00-0037740", "player_name": "Garrett Wilson", "pos": "WR", "team": "NYJ", "adp": 18.0, "e_ppg": 14.0, "e_games": 15.0, "e_points": 210.0, "team_change": False, "adp_vs_roster_conflict": False, "limited_history": True, "overlay_applied_to_e_games": False, "data_completeness_tier": "medium", "ds_r1_rank": 14},
    ]
)


def _vid(video_id: str, published: str, title: str = "Camp notes", **extra) -> dict:
    row = {
        "video_id": video_id,
        "channel_id": CHANNEL_ID,
        "channel_name": "Fantasy Stock Exchange",
        "title": title,
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "published_at_utc": published,
        "discovered_at_utc": "2026-08-28T12:00:00+00:00",
        "duration_seconds": extra.pop("duration_seconds", 900),
        "is_short": extra.pop("is_short", False),
        "live_or_premiere": extra.pop("live_or_premiere", "none"),
        "video_status": extra.pop("video_status", "listed"),
        "transcript_status": "unknown",
        "caption_type": "",
        "transcript_language": "",
        "duplicate_of_video_id": "",
        "retrieval_error": "",
    }
    row.update(extra)
    return row


GIBBS_SEGS = [
    {"start_seconds": 12.0, "duration_seconds": 5.0, "text": "Jahmyr Gibbs is the starter and this is a committee backfield."},
    {"start_seconds": 18.0, "duration_seconds": 4.0, "text": "He will see goal-line work and a heavy workload."},
]
INJURY_SEGS = [
    {"start_seconds": 40.0, "duration_seconds": 6.0, "text": "A.J. Brown is on injured reserve with a hamstring."},
]
AMBIG_SEGS = [
    {"start_seconds": 8.0, "duration_seconds": 5.0, "text": "Brown is out for the season with a torn hamstring."},
]
OPINION_SEGS = [
    {"start_seconds": 3.0, "duration_seconds": 4.0, "text": "Garrett Wilson is a league winner and a must draft."},
]


def _transcripts():
    return {
        "vidGibbs": {"status": "available", "caption_type": "manual", "language": "en", "source_method": "fixture", "segments": GIBBS_SEGS},
        "vidGibbs2": {"status": "available", "caption_type": "auto_generated", "language": "en", "source_method": "fixture", "segments": GIBBS_SEGS},
        "vidAj": {"status": "available", "caption_type": "manual", "language": "en", "source_method": "fixture", "segments": INJURY_SEGS},
        "vidAmbig": {"status": "available", "caption_type": "auto_generated", "language": "en", "source_method": "fixture", "segments": AMBIG_SEGS},
        "vidOpinion": {"status": "available", "caption_type": "auto_generated", "language": "en", "source_method": "fixture", "segments": OPINION_SEGS},
        "vidNoTr": {"status": "unavailable", "caption_type": "", "language": "", "source_method": "fixture", "segments": []},
        "vidShort": {"status": "available", "caption_type": "auto_generated", "language": "en", "source_method": "fixture", "segments": GIBBS_SEGS},
        "vidOld": {"status": "available", "caption_type": "manual", "language": "en", "source_method": "fixture", "segments": GIBBS_SEGS},
    }


def _catalog():
    return [
        _vid("vidGibbs", "2026-08-20T15:00:00+00:00", "Same title twice A"),
        _vid("vidGibbs2", "2026-08-22T15:00:00+00:00", "Same title twice A"),
        _vid("vidAj", "2026-08-18T12:00:00+00:00", "Injury mailbag"),
        _vid("vidAmbig", "2026-08-21T12:00:00+00:00", "Surnames only"),
        _vid("vidOpinion", "2026-08-25T12:00:00+00:00", "Rankings"),
        _vid("vidNoTr", "2026-08-19T12:00:00+00:00", "No captions"),
        _vid("vidShort", "2026-08-24T12:00:00+00:00", "Shorts clip", duration_seconds=28, is_short=True),
        _vid("vidOld", "2026-08-10T12:00:00+00:00", "Too old"),
        _vid("vidFutureish", "2026-08-29T00:00:00+00:00", "After as_of"),
        {**_vid("vidNoDate", "2026-08-20T15:00:00+00:00", "Missing date"), "published_at_utc": ""},
    ]


def _run(tmp_path: Path, videos=None, as_of=AS_OF, prior_index=None, prior_claims=None):
    bag = _transcripts()

    def discover():
        return list(videos if videos is not None else _catalog())

    def transcripts(video):
        return bag.get(video["video_id"], {"status": "retrieval_failed", "segments": [], "error": "missing fixture"})

    return run_monitor(
        as_of=as_of,
        lookback_days=14,
        discover_fn=discover,
        transcript_fn=transcripts,
        board=BOARD.copy(),
        prior_index=prior_index if prior_index is not None else pd.DataFrame(),
        prior_claims=prior_claims if prior_claims is not None else pd.DataFrame(),
        output_dir=tmp_path,
        transcript_dir=tmp_path / "transcripts",
        write_outputs=True,
        official_roster=pd.DataFrame(),
        official_injuries=pd.DataFrame(),
    )


def test_scoring_hash_locked():
    assert scoring_hash() == LOCKED_HASH == "dae0e05e986e5fe0"


def test_window_uses_published_at_not_fetch_time():
    start, end = window_bounds(AS_OF, 14)
    assert start.isoformat().startswith("2026-08-14T00:00:00")
    assert end.date().isoformat() == "2026-08-28"
    assert in_window("2026-08-14T00:00:00+00:00", AS_OF, 14)
    assert in_window("2026-08-28T23:00:00+00:00", AS_OF, 14)
    assert not in_window("2026-08-13T23:59:59+00:00", AS_OF, 14)
    assert not in_window("2026-08-29T00:00:00+00:00", AS_OF, 14)
    # fetch/discovery time is not a substitute
    late_fetch = _vid("x", "2026-08-10T00:00:00+00:00")
    late_fetch["discovered_at_utc"] = "2026-08-28T20:00:00+00:00"
    kept = filter_index([late_fetch], AS_OF, 14)
    assert kept == []


def test_ytdlp_upload_date_normalizes_to_utc():
    from ppr_engine.fse_transcript_monitor import _ytdlp_published_at

    assert _ytdlp_published_at({"upload_date": "20260810"}).startswith("2026-08-10T00:00:00")
    assert _ytdlp_published_at({}) == ""


def test_three_week_window_includes_day_20():
    start, end = window_bounds(AS_OF, 21)
    assert start.isoformat().startswith("2026-08-07T00:00:00")
    assert end.date().isoformat() == "2026-08-28"
    assert in_window("2026-08-07T00:00:00+00:00", AS_OF, 21)
    assert in_window("2026-08-10T12:00:00+00:00", AS_OF, 21)
    assert not in_window("2026-08-06T23:59:59+00:00", AS_OF, 21)
    assert not in_window("2026-08-10T12:00:00+00:00", AS_OF, 14)
    mid = _vid("vidOld", "2026-08-10T12:00:00+00:00")
    assert filter_index([mid], AS_OF, 14) == []
    assert [v["video_id"] for v in filter_index([mid], AS_OF, 21)] == ["vidOld"]


def test_duplicate_titles_remain_distinct(tmp_path):
    result = _run(tmp_path)
    idx = result["index_df"]
    same_title = idx[idx["title"] == "Same title twice A"]
    assert set(same_title["video_id"]) == {"vidGibbs", "vidGibbs2"}
    assert len(idx[idx["video_id"] == "vidGibbs"]) == 1
    assert "vidOld" not in set(idx["video_id"])
    assert "vidFutureish" not in set(idx["video_id"])
    assert "vidNoDate" not in set(idx["video_id"])


def test_missing_transcript_no_fabricated_claims(tmp_path):
    result = _run(tmp_path)
    idx = result["index_df"].set_index("video_id")
    assert idx.loc["vidNoTr", "transcript_status"] == "unavailable"
    claims = result["claims_df"]
    assert claims.empty or "vidNoTr" not in set(claims["video_id"])
    q = result["quality_df"].set_index("video_id")
    assert q.loc["vidNoTr", "quality_tier"] == "no_transcript"
    assert int(q.loc["vidNoTr", "segment_count"]) == 0


def test_claim_requires_id_pub_hash_timestamp(tmp_path):
    result = _run(tmp_path)
    claims = result["claims_df"]
    assert not claims.empty
    for _, r in claims.iterrows():
        assert r["video_id"]
        assert r["published_at_utc"]
        assert r["transcript_hash"]
        assert pd.notna(r["start_seconds"])
        assert float(r["start_seconds"]) >= 0
        assert r["claim_time_valid"] == "yes"
    # no transcript timestamp → not admissible
    idx = player_index(BOARD)
    empty = extract_claims(
        video=_vid("z", "2026-08-20T00:00:00+00:00"),
        segments=[{"duration_seconds": 4, "text": "Jahmyr Gibbs is the starter"}],
        transcript_hash="abc",
        caption_type="manual",
        idx=idx,
    )
    assert empty == []


def test_ambiguous_surname_does_not_resolve():
    idx = player_index(BOARD)
    r = resolve_mention("Brown", idx, "Brown is out")
    assert r["player_resolution_status"] == "ambiguous"
    assert r["player_id"] == ""
    result_rows = extract_claims(
        video=_vid("vidAmbig", "2026-08-21T12:00:00+00:00"),
        segments=AMBIG_SEGS,
        transcript_hash="h",
        caption_type="auto_generated",
        idx=idx,
    )
    assert result_rows
    assert all(x["player_resolution_status"] == "ambiguous" for x in result_rows)
    assert all(not x["player_id"] for x in result_rows)
    assert all(x["engine_treatment"] == "rejected" for x in result_rows)


def test_repeated_claims_are_one_source(tmp_path):
    result = _run(tmp_path)
    claims = result["claims_df"]
    gibbs = claims[(claims["player_id"] == "00-0039139") & (claims["primary_claim_type"] == "depth_chart")]
    assert not gibbs.empty
    groups = set(gibbs["duplicate_claim_group"])
    assert len(groups) == 1
    counts = independent_source_count(gibbs)
    assert all(v == 1 for v in counts.values())
    assert (gibbs["independent_source_count"] == 1).all()
    # two videos, still not consensus
    assert gibbs["video_id"].nunique() >= 2


def test_undated_item_rejected():
    with pytest.raises(FSEUndatedRejected):
        require_published_at({"video_id": "x"})
    with pytest.raises(FSEUndatedRejected):
        require_published_at({"published_at_utc": ""})


def test_label_only_cannot_write_score_fields(tmp_path):
    with pytest.raises(FSEMonitorWriteBlocked):
        refuse_score_write(["e_ppg"], path=tmp_path / "board_2026_8.csv")
    for col in ("e_ppg", "e_games", "e_points", "e_ppg_z", "p_model", "health_factor", "draft_score_r1_3"):
        assert col in SCORE_DENYLIST
        with pytest.raises(FSEMonitorWriteBlocked):
            refuse_score_write([col], path="queue_2026.csv")


def test_guarded_write_blocks_boards_queues_picks(tmp_path):
    df = pd.DataFrame({"e_ppg": [1.0]})
    for name in ("board_2026_8.csv", "queue_2026.csv", "pick_cards_slot1.csv", "current_manual_review_queue.csv"):
        with pytest.raises(FSEMonitorWriteBlocked):
            guarded_write(tmp_path / name, df)
    guarded_write(tmp_path / "fse_recent_video_index.csv", pd.DataFrame({"video_id": ["a"]}))
    assert (tmp_path / "fse_recent_video_index.csv").exists()


def test_modules_do_not_import_score_writers():
    forbidden = {
        "pick_dispatch",
        "draft_score",
        "apply_2026",
        "slot_policy",
        "points",
        "board_contract",
        "promotion",
        "model",
    }
    for name in ("fse_transcript_monitor.py", "fse_claims.py", "fse_verification.py"):
        path = PACKAGE_DIR / name
        tree = ast.parse(path.read_text(), filename=name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(f in alias.name for f in forbidden), f"{name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not any(f in mod for f in forbidden), f"{name} imports {mod}"
                for alias in node.names:
                    assert alias.name not in forbidden


def test_context_flags_always_false(tmp_path):
    result = _run(tmp_path)
    ctx = result["context_df"]
    assert not ctx.empty
    assert (ctx["score_changed_by_fse"] == False).all()  # noqa: E712
    assert (ctx["pick_changed_by_fse"] == False).all()  # noqa: E712
    ctx2 = join_draft_prep_context(BOARD, result["claims_df"])
    ctx2["score_changed_by_fse"] = True
    ctx2["pick_changed_by_fse"] = True
    forced = join_draft_prep_context(BOARD, result["claims_df"])
    assert (forced["score_changed_by_fse"] == False).all()  # noqa: E712
    assert (forced["pick_changed_by_fse"] == False).all()  # noqa: E712


def test_transcript_hash_immutable_on_change(tmp_path):
    video = _vid("vidGibbs", "2026-08-20T15:00:00+00:00")
    tdir = tmp_path / "tr"
    rec1 = save_transcript(video=video, segments=GIBBS_SEGS, caption_type="manual", language="en", source_method="fixture", transcript_dir=tdir)
    original = json.loads((tdir / "vidGibbs.json").read_text())
    changed = [{"start_seconds": 1.0, "duration_seconds": 2.0, "text": "completely different caption text about Jahmyr Gibbs the starter"}]
    rec2 = save_transcript(video=video, segments=changed, caption_type="manual", language="en", source_method="fixture", transcript_dir=tdir)
    still = json.loads((tdir / "vidGibbs.json").read_text())
    assert still["content_sha256"] == original["content_sha256"] == rec1["content_sha256"]
    assert rec2["content_sha256"] != rec1["content_sha256"]
    assert rec2.get("prior_content_sha256") == rec1["content_sha256"]
    versioned = tdir / f"vidGibbs.{rec2['content_sha256'][:12]}.json"
    assert versioned.exists()
    assert json.loads(versioned.read_text())["content_sha256"] == rec2["content_sha256"]


def test_expired_injury_not_current_alert_but_archived(tmp_path):
    result = _run(tmp_path)
    claims = result["claims_df"]
    aj = claims[(claims["player_id"] == "00-0035676") & (claims["primary_claim_type"] == "injury")]
    assert not aj.empty
    assert bool(aj["expired"].iloc[0]) is True
    assert bool(aj["current_alert"].iloc[0]) is False
    review = (tmp_path / "fse_recent_claim_review.md").read_text()
    assert "archived" in review.lower() or "expired" in review.lower()
    # still retrievable
    assert "00-0035676" in claims["player_id"].astype(str).tolist()


def test_channel_identity_locked():
    with pytest.raises(Exception):
        verify_channel({"channel_id": "UCsomeoneelse"})
    verify_channel({"channel_id": CHANNEL_ID})
    verify_channel({"channel_id": CHANNEL_ID[2:]})  # RSS feed-level omits UC


def test_rss_feed_level_channel_id_without_uc_prefix():
    from ppr_engine.fse_transcript_monitor import parse_rss

    xml = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns:yt="http://www.youtube.com/xml/schemas/2015" xmlns:media="http://search.yahoo.com/mrss/" xmlns="http://www.w3.org/2005/Atom">
 <yt:channelId>nW5EElk92fFI1htFAKKunQ</yt:channelId>
 <title>Fantasy Stock Exchange</title>
 <entry>
  <yt:videoId>abc123XYZ00</yt:videoId>
  <yt:channelId>UCnW5EElk92fFI1htFAKKunQ</yt:channelId>
  <title>Camp notes</title>
  <link rel="alternate" href="https://www.youtube.com/watch?v=abc123XYZ00"/>
  <published>2026-08-20T15:00:00+00:00</published>
 </entry>
</feed>
"""
    videos = parse_rss(xml)
    assert len(videos) == 1
    assert videos[0]["channel_id"] == CHANNEL_ID
    assert videos[0]["video_id"] == "abc123XYZ00"


def test_verification_never_auto_confirms_from_fse():
    assert default_verification("factual", "injury") == "verification_queued"
    assert default_verification("projected", "projection") == "not_verifiable_opinion"
    assert apply_logged_confirmation(source_url="", source_tier=1, published_at_utc="2026-08-20T00:00:00Z", matched_statement="traded", primary_type="transaction") == "unverified"
    assert apply_logged_confirmation(source_url="https://nfl.com/x", source_tier=1, published_at_utc="2026-08-20T00:00:00Z", matched_statement="signed", primary_type="transaction") == "confirmed_tier_1"
    assert apply_logged_confirmation(source_url="https://blog.example", source_tier=4, published_at_utc="2026-08-20T00:00:00Z", matched_statement="must draft", primary_type="projection") == "unverified"


def test_discovery_failure_preserves_prior(tmp_path):
    prior = pd.DataFrame([_vid("keepMe", "2026-08-20T00:00:00+00:00")])
    guarded_write(tmp_path / "fse_recent_video_index.csv", prior)

    def bad():
        from ppr_engine.fse_transcript_monitor import FSEChannelMismatch

        raise FSEChannelMismatch("wrong channel")

    result = run_monitor(
        as_of=AS_OF,
        lookback_days=14,
        discover_fn=bad,
        transcript_fn=lambda v: {"status": "unavailable", "segments": []},
        board=BOARD,
        output_dir=tmp_path,
        transcript_dir=tmp_path / "tr",
        write_outputs=True,
        preserve_on_failure=True,
    )
    assert result["failed"] is True
    assert "wrong channel" in " ".join(result["errors"])
    kept = pd.read_csv(tmp_path / "fse_recent_video_index.csv")
    assert "keepMe" in set(kept["video_id"].astype(str))
    man = json.loads((tmp_path / "fse_monitor_run_manifest.json").read_text())
    assert man["errors"]
    assert "not a no-claims" in man.get("note", "") or man["n_videos"] == 0


def test_shorts_recorded_not_silently_dropped(tmp_path):
    result = _run(tmp_path)
    idx = result["index_df"]
    short = idx[idx["video_id"] == "vidShort"]
    assert len(short) == 1
    assert bool(short.iloc[0]["is_short"]) in {True, "True", 1}
    # transcript available so claims may exist
    assert short.iloc[0]["transcript_status"] == "available"


def test_title_is_not_used_as_transcript(tmp_path):
    only = [_vid("vidNoTr", "2026-08-19T12:00:00+00:00", "Jahmyr Gibbs is the starter on injured reserve")]
    result = _run(tmp_path, videos=only)
    assert result["claims_df"].empty


def test_apply_expiry_injury_window():
    claims = pd.DataFrame(
        [
            {
                "primary_claim_type": "injury",
                "published_at_utc": "2026-08-18T12:00:00+00:00",
                "verification_status": "verification_queued",
            },
            {
                "primary_claim_type": "transaction",
                "published_at_utc": "2026-08-18T12:00:00+00:00",
                "verification_status": "verification_queued",
            },
        ]
    )
    as_of = datetime(2026, 8, 28, 23, 59, tzinfo=timezone.utc)
    out = apply_expiry(claims, as_of, {"injury": 7, "transaction": None})
    assert bool(out.loc[0, "expired"]) is True
    assert bool(out.loc[0, "current_alert"]) is False
    assert bool(out.loc[1, "expired"]) is False
    assert bool(out.loc[1, "current_alert"]) is True


def test_cached_transcript_used_when_live_fetch_unavailable(tmp_path):
    from ppr_engine.fse_transcript_monitor import retrieve_transcript

    video = _vid("vidGibbs", "2026-08-20T15:00:00+00:00")
    tdir = tmp_path / "tr"
    save_transcript(video=video, segments=GIBBS_SEGS, caption_type="manual", language="en", source_method="fixture", transcript_dir=tdir)
    rec = retrieve_transcript(video, cache_dir=tdir)
    assert rec["status"] == "available"
    assert rec["segments"]
    assert rec["source_method"].startswith("cache:")


def test_required_artifacts_written(tmp_path):
    result = _run(tmp_path)
    for name in (
        "fse_recent_video_index.csv",
        "fse_transcript_quality_report.csv",
        "fse_recent_transcript_claims.csv",
        "fse_recent_claim_changes.csv",
        "fse_monitor_run_manifest.json",
        "draft_prep_fse_context.csv",
        "fse_recent_claim_review.md",
        "fse_label_only_annotations.csv",
    ):
        assert (tmp_path / name).exists(), name
    assert (tmp_path / "transcripts" / "vidGibbs.json").exists()
    assert (tmp_path / "transcripts" / "vidGibbs.txt").exists()
    txt = (tmp_path / "transcripts" / "vidGibbs.txt").read_text()
    assert "[0:12]" in txt
    man = json.loads((tmp_path / "fse_monitor_run_manifest.json").read_text())
    assert man["score_changed_by_fse"] is False
    assert man["pick_changed_by_fse"] is False
    assert man["scoring_hash"] == LOCKED_HASH
    review = (tmp_path / "fse_recent_claim_review.md").read_text()
    assert "does not change e_ppg, e_games, e_points, DraftScore, or pick recommendations" in review
    ctx = result["context_df"]
    gibbs = ctx[ctx["player_id"] == "00-0039139"].iloc[0]
    assert int(gibbs["recent_fse_mention_count"]) >= 1
    assert float(gibbs["e_ppg"]) == 18.1
    assert float(gibbs["e_games"]) == 12.6
    assert float(gibbs["e_points"]) == 229.9


def test_retrospective_is_not_current_player_state():
    claims = pd.DataFrame(
        [
            {
                "primary_claim_type": "retrospective",
                "published_at_utc": "2026-08-25T12:00:00+00:00",
                "verification_status": "not_verifiable_opinion",
                "claim_text": "last season he was a league winner",
                "player_id": "00-0039139",
                "player_name": "Jahmyr Gibbs",
                "engine_treatment": "not_actionable",
            },
            {
                "primary_claim_type": "transaction",
                "published_at_utc": "2026-08-25T12:00:00+00:00",
                "verification_status": "verification_queued",
                "claim_text": "Omar Cooper Jr. got traded to the Jets in week 10",
                "player_id": "",
                "player_name": "Omar Cooper Jr.",
                "engine_treatment": "official_verification_needed",
            },
        ]
    )
    as_of = datetime(2026, 8, 28, 23, 59, tzinfo=timezone.utc)
    out = apply_expiry(claims, as_of, {"retrospective": 21, "transaction": None})
    assert bool(out.loc[0, "current_alert"]) is False
    assert bool(out.loc[1, "current_alert"]) is False
    ctx = join_draft_prep_context(BOARD, out)
    gibbs = ctx[ctx["player_id"] == "00-0039139"].iloc[0]
    assert int(gibbs["recent_fse_mention_count"]) == 0
    assert int(gibbs["recent_fse_player_state_claim_count"]) == 0


def test_verify_pass_label_only_outcomes():
    from ppr_engine.fse_verification import verify_claims

    roster = pd.DataFrame(
        [
            {
                "gsis_id": "00-0033288",
                "full_name": "George Kittle",
                "team": "SF",
                "status": "ACT",
                "status_description_abbr": "A01",
                "season": 2026,
                "week": 1,
            },
            {
                "gsis_id": "00-0036973",
                "full_name": "Josh Jacobs",
                "team": "GB",
                "status": "ACT",
                "status_description_abbr": "A01",
                "season": 2026,
                "week": 1,
            },
            {
                "gsis_id": "00-0037238",
                "full_name": "Alec Pierce",
                "team": "IND",
                "status": "ACT",
                "status_description_abbr": "A01",
                "season": 2026,
                "week": 1,
            },
            {
                "gsis_id": "pup-still",
                "full_name": "Still Pup",
                "team": "SF",
                "status": "RES",
                "status_description_abbr": "R34",
                "season": 2026,
                "week": 1,
            },
        ]
    )
    claims = pd.DataFrame(
        [
            {
                "claim_id": "kittle",
                "player_id": "00-0033288",
                "player_name": "George Kittle",
                "primary_claim_type": "eligibility",
                "claim_mode": "factual",
                "claim_text": "George Kittle was activated from the PUP list and is practicing",
                "transcript_excerpt": "George Kittle was activated from the PUP list",
            },
            {
                "claim_id": "jacobs",
                "player_id": "00-0036973",
                "player_name": "Josh Jacobs",
                "primary_claim_type": "eligibility",
                "claim_mode": "factual",
                "claim_text": "If and when he gets suspended they have been preparing",
                "transcript_excerpt": "If and when he gets suspended",
            },
            {
                "claim_id": "pierce",
                "player_id": "00-0037238",
                "player_name": "Alec Pierce",
                "primary_claim_type": "injury",
                "claim_mode": "factual",
                "claim_text": "Alec Pierce is back at practice. He was cleared from the pup",
                "transcript_excerpt": "cleared from the pup",
            },
            {
                "claim_id": "jeanty",
                "player_id": "00-0039999",
                "player_name": "Ashton Jeanty",
                "primary_claim_type": "injury",
                "claim_mode": "factual",
                "claim_text": "Ashton Jeanty ankle injury is being monitored",
                "transcript_excerpt": "Jeanty ankle injury",
            },
            {
                "claim_id": "pup",
                "player_id": "pup-still",
                "player_name": "Still Pup",
                "primary_claim_type": "eligibility",
                "claim_mode": "factual",
                "claim_text": "Still Pup was activated from the PUP list",
                "transcript_excerpt": "activated from the PUP",
            },
            {
                "claim_id": "opinion",
                "player_id": "00-0037740",
                "player_name": "Garrett Wilson",
                "primary_claim_type": "projection",
                "claim_mode": "projected",
                "claim_text": "Garrett Wilson is a league winner and a must draft",
                "transcript_excerpt": "league winner and a must draft",
            },
        ]
    )
    out = verify_claims(claims, roster=roster, injuries=pd.DataFrame(), checked_at="2026-08-28T00:00:00+00:00")
    by_id = {r["claim_id"]: r for _, r in out.iterrows()}
    assert by_id["kittle"]["verification_status"] == "partially_confirmed"
    assert by_id["kittle"]["label_only_annotation"] == "official_roster_active"
    assert by_id["jacobs"]["verification_status"] == "no_official_source_found"
    assert by_id["jacobs"]["label_only_annotation"] == ""
    assert by_id["jeanty"]["verification_status"] == "no_official_source_found"
    assert by_id["pierce"]["verification_status"] == "no_official_source_found"
    assert "official roster status=ACT" in str(by_id["pierce"]["matched_statement"])
    assert by_id["pierce"]["label_only_annotation"] == ""
    assert by_id["pup"]["verification_status"] == "contradicted"
    assert by_id["opinion"]["verification_status"] == "not_verifiable_opinion"
    assert (out["verification_source"].fillna("") != "").any()


def test_caption_retry_only_failed_under_daily_cap(tmp_path):
    from ppr_engine.fse_transcript_monitor import plan_caption_fetches, seed_failed_backoff

    now = datetime(2026, 8, 28, 18, 0, tzinfo=timezone.utc)
    retry_cfg = {"max_per_run": 3, "max_per_day": 6, "base_backoff_hours": 24, "max_backoff_hours": 168}
    ok = _vid("ok1", "2026-08-20T00:00:00+00:00")
    fails = [_vid(f"fail{i}", "2026-08-08T00:00:00+00:00") for i in range(5)]
    disabled = _vid("dis1", "2026-08-10T00:00:00+00:00")
    newbie = _vid("new1", "2026-08-27T00:00:00+00:00")
    extra_new = [_vid(f"newx{i}", "2026-08-27T12:00:00+00:00") for i in range(4)]
    windowed = [ok, *fails, disabled, newbie, *extra_new]
    prior = pd.DataFrame(
        [
            {**ok, "transcript_status": "available"},
            *[{**f, "transcript_status": "retrieval_failed", "retrieval_error": "IpBlocked"} for f in fails],
            {**disabled, "transcript_status": "disabled"},
        ]
    )
    tdir = tmp_path / "tr"
    save_transcript(video=ok, segments=GIBBS_SEGS, caption_type="manual", language="en", source_method="fixture", transcript_dir=tdir)
    prior_by_id = {str(r["video_id"]): r.to_dict() for _, r in prior.iterrows()}
    ledger = seed_failed_backoff({"attempts_by_day": {}, "by_video": {}}, prior, now, retry_cfg)
    plan = plan_caption_fetches(
        windowed,
        prior_by_id=prior_by_id,
        ledger=ledger,
        retry_cfg=retry_cfg,
        now=now,
        cache_dir=tdir,
        retry_failed_captions=True,
    )
    assert "ok1" in plan["cache_ids"]
    assert "new1" in plan["first_fetch_ids"]
    assert len(plan["first_fetch_ids"]) == 3
    assert sum(1 for vid, reason in plan["skip_retry"].items() if reason == "new_fetch_cap") == 2
    assert "dis1" not in plan["retry_ids"]
    assert plan["retain"].get("dis1") == "disabled"
    assert plan["retry_ids"] == set()
    for f in fails:
        assert f["video_id"] in plan["skip_retry"]

    for f in fails:
        ledger["by_video"][f["video_id"]]["next_eligible_at_utc"] = "2026-08-27T00:00:00+00:00"
    plan2 = plan_caption_fetches(
        windowed,
        prior_by_id=prior_by_id,
        ledger=ledger,
        retry_cfg=retry_cfg,
        now=now,
        cache_dir=tdir,
        retry_failed_captions=True,
    )
    assert len(plan2["retry_ids"]) == 3
    assert "ok1" not in plan2["retry_ids"]
    assert "dis1" not in plan2["retry_ids"]
    assert "new1" not in plan2["retry_ids"]
    skipped_cap = [vid for vid, reason in plan2["skip_retry"].items() if reason == "daily_or_run_cap"]
    assert len(skipped_cap) == 2

    plan3 = plan_caption_fetches(
        windowed,
        prior_by_id=prior_by_id,
        ledger=ledger,
        retry_cfg=retry_cfg,
        now=now,
        cache_dir=tdir,
        retry_failed_captions=False,
    )
    assert plan3["retry_ids"] == set()


def test_context_scores_unchanged_after_label_only_annotation():
    from ppr_engine.fse_verification import verify_claims

    claims = pd.DataFrame(
        [
            {
                "claim_id": "k",
                "player_id": "00-0039139",
                "player_name": "Jahmyr Gibbs",
                "primary_claim_type": "eligibility",
                "claim_mode": "factual",
                "claim_text": "Jahmyr Gibbs was activated from the PUP list",
                "transcript_excerpt": "activated from the PUP",
                "published_at_utc": "2026-08-25T12:00:00+00:00",
                "engine_treatment": "official_verification_needed",
                "current_alert": True,
            }
        ]
    )
    roster = pd.DataFrame(
        [
            {
                "gsis_id": "00-0039139",
                "full_name": "Jahmyr Gibbs",
                "team": "DET",
                "status": "ACT",
                "status_description_abbr": "A01",
                "season": 2026,
                "week": 1,
            }
        ]
    )
    verified = verify_claims(claims, roster=roster, injuries=pd.DataFrame())
    ctx = join_draft_prep_context(BOARD, verified)
    row = ctx[ctx["player_id"] == "00-0039139"].iloc[0]
    assert row["recent_fse_label_only_annotation"] == "official_roster_active"
    assert float(row["e_ppg"]) == 18.1
    assert float(row["e_games"]) == 12.6
    assert float(row["e_points"]) == 229.9
    assert bool(row["score_changed_by_fse"]) is False
    assert bool(row["pick_changed_by_fse"]) is False
