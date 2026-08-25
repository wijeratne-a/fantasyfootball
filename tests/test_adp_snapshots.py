from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from ppr_engine import adp_snapshots as snap


def _adp(names_adp, fetched_at):
    rows = []
    for name, adp in names_adp:
        rows.append(
            {
                "name": name,
                "pos": "RB",
                "position": "RB",
                "adp": adp,
                "season": 2026,
                "fetched_at": fetched_at.isoformat(),
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def snapdir(tmp_path, monkeypatch):
    monkeypatch.setattr(snap, "SNAP_DIR", tmp_path)
    monkeypatch.setattr(snap, "MANIFEST_PATH", tmp_path / "manifest.jsonl")
    return tmp_path


def test_snapshot_persistence_and_no_overwrite(snapdir):
    now = datetime(2026, 8, 21, 12, 0, tzinfo=timezone.utc)
    df = _adp([("Bijan Robinson", 1.7)], now)
    p1 = snap.snapshot_adp(df, n_teams=8, as_of=now)
    p2 = snap.snapshot_adp(df, n_teams=8, as_of=now + timedelta(hours=1))
    assert p1 is not None and p1.exists()
    assert p2 == p1
    assert len(list(snapdir.glob("adp_8_*.parquet"))) == 1


def test_distinct_hash_writes_new_file(snapdir):
    now = datetime(2026, 8, 21, 12, 0, tzinfo=timezone.utc)
    a = _adp([("Bijan Robinson", 1.7)], now)
    b = _adp([("Bijan Robinson", 2.1)], now)
    p1 = snap.snapshot_adp(a, n_teams=8, as_of=now)
    p2 = snap.snapshot_adp(b, n_teams=8, as_of=now + timedelta(minutes=1))
    assert p1 != p2
    assert len(list(snapdir.glob("adp_8_*.parquet"))) == 2


def test_staleness_boundaries(snapdir, monkeypatch):
    now = datetime(2026, 8, 21, 18, 0, tzinfo=timezone.utc)
    fresh = now - timedelta(hours=10)
    warn = now - timedelta(hours=30)
    block = now - timedelta(hours=80)
    snap.snapshot_adp(_adp([("A", 1.0)], fresh), n_teams=8, as_of=fresh)
    st = snap.freshness_state(8, now=now)
    assert st["warn"] is False and st["block"] is False
    snapdir.joinpath("manifest.jsonl").write_text("")
    for p in snapdir.glob("adp_8_*.parquet"):
        p.unlink()
        p.with_suffix(".json").unlink(missing_ok=True)
    snap.snapshot_adp(_adp([("A", 1.0)], warn), n_teams=8, as_of=warn)
    st = snap.freshness_state(8, now=now)
    assert st["warn"] is True and st["block"] is False
    for p in snapdir.glob("adp_8_*"):
        p.unlink()
    (snapdir / "manifest.jsonl").write_text("")
    snap.snapshot_adp(_adp([("A", 1.0)], block), n_teams=8, as_of=block)
    st = snap.freshness_state(8, now=now)
    assert st["block"] is True
    monkeypatch.setattr(snap, "utc_now", lambda: now)
    with pytest.raises(snap.StaleAdpError):
        snap.assert_adp_fresh(8)


def test_one_snapshot_movement_is_na(snapdir):
    now = datetime(2026, 8, 21, 18, 0, tzinfo=timezone.utc)
    df = _adp([("Bijan Robinson", 1.7)], now)
    snap.snapshot_adp(df, n_teams=8, as_of=now)
    board = pd.DataFrame([{"name": "Bijan Robinson", "pos": "RB", "adp": 1.7}])
    out = snap.attach_adp_movement(board, n_teams=8, as_of=now)
    assert pd.isna(out.loc[0, "adp_7d_change"])
    assert pd.isna(out.loc[0, "adp_3d_change"])
    assert pd.isna(out.loc[0, "adp_14d_change"])
    assert out.loc[0, "adp_current"] == 1.7


def test_old_fetched_at_does_not_invent_zero_movement(snapdir):
    now = datetime(2026, 8, 22, 12, 0, tzinfo=timezone.utc)
    fetched = now - timedelta(days=6)
    df = _adp([("Bijan Robinson", 1.7)], fetched)
    snap.snapshot_adp(df, n_teams=8, as_of=now)
    board = pd.DataFrame([{"name": "Bijan Robinson", "pos": "RB", "adp": 1.7}])
    out = snap.attach_adp_movement(board, n_teams=8, as_of=now)
    assert pd.isna(out.loc[0, "adp_3d_change"])
    assert pd.isna(out.loc[0, "adp_7d_change"])


def test_assert_adp_fresh_fails_when_empty(snapdir):
    with pytest.raises(snap.StaleAdpError):
        snap.assert_adp_fresh(8)
