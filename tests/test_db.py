import time

from ytfp.db import DB


def _add(db, vid):
    db.x("INSERT INTO videos(video_id, grp, status, created_at) VALUES(?,?,?,?)", (vid, "g", "queued", time.time()))


def test_retry_backoff_then_fail(tmp_path):
    db = DB(tmp_path / "s.db")
    _add(db, "a")
    for attempt in range(1, 4):
        v = db.claim("queued", "downloading", 1, bump_attempts=True)
        assert v and v[0]["attempts"] == attempt
        assert db.fail_or_retry(v[0], "boom", max_attempts=3, base_minutes=0) == ("failed" if attempt == 3 else "retry")
    assert db.one("SELECT status FROM videos")["status"] == "failed"


def test_backoff_delays_claim(tmp_path):
    db = DB(tmp_path / "s.db")
    _add(db, "a")
    v = db.claim("queued", "downloading", 1, bump_attempts=True)[0]
    db.fail_or_retry(v, "boom", 4, base_minutes=10)
    assert db.claim("queued", "downloading", 1) == []   # not ready for 10 minutes


def test_recover_after_crash(tmp_path):
    db = DB(tmp_path / "s.db")
    for v in ("a", "b", "c"):
        _add(db, v)
    db.set_video("a", status="downloading")
    db.set_video("b", status="processing", local_path=str(tmp_path / "s.db"))  # file exists
    db.set_video("c", status="processing", local_path="/nope.mp4")
    db.recover_stuck(lambda p: __import__("os").path.exists(p))
    st = dict(db.q("SELECT video_id, status FROM videos"))
    assert st == {"a": "queued", "b": "downloaded", "c": "queued"}
