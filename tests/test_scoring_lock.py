from ppr_engine.media_drafts import POINTS_ACCURACY_EXCLUDED, POINTS_ACCURACY_EXCLUSION_REASON
from ppr_engine.scoring_spec import LOCKED_HASH, assert_locked_scoring, scoring_hash


def test_assert_locked_scoring_matches_published_hash():
    h = assert_locked_scoring(where="test")
    assert h == LOCKED_HASH == "dae0e05e986e5fe0"
    assert scoring_hash() == h


def test_media_library_excluded_from_points_accuracy():
    assert POINTS_ACCURACY_EXCLUDED is True
    assert "half_ppr" in POINTS_ACCURACY_EXCLUSION_REASON
    assert "8-team" in POINTS_ACCURACY_EXCLUSION_REASON
