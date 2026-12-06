"""Whole orchestrator with threads: YouTube search + download are faked, everything else is real."""
import shutil
import threading
import time

from ytfp import main as m
from ytfp.db import DB


def test_end_to_end(cfg_path, video, monkeypatch):
    def fake_discover(db, cfg):
        if db.scalar("SELECT COUNT(*) FROM videos"):
            return 0
        for vid in ("vid1", "vid2_reupload", "vid3_broken"):
            db.x("INSERT INTO videos(video_id, grp, query, title, channel, license, status, created_at) VALUES(?,?,?,?,?,?,?,?)",
                 (vid, "ship_at_sea", "q", vid, "c", "creativeCommon", "queued", time.time()))
        return 3

    def fake_download(vid, out_dir, cfg):
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / f"{vid}.mp4"
        if "broken" in vid:
            dst.write_bytes(b"not a video")
        else:
            shutil.copy(video, dst)
        return dst

    monkeypatch.setattr(m, "discover_once", fake_discover)
    monkeypatch.setattr(m, "download", fake_download)
    p = m.Pipeline(str(cfg_path), start_metrics=False)
    p.cfg["runner"]["max_attempts"] = 1
    t = threading.Thread(target=p.run, daemon=True)
    t.start()
    deadline = time.time() + 90
    while time.time() < deadline:
        st = dict(p.db.q("SELECT video_id, status FROM videos"))
        if st and all(s in ("done", "failed") for s in st.values()):
            break
        time.sleep(1)
    p.stop.set()
    t.join(30)
    st = dict(p.db.q("SELECT video_id, status FROM videos"))
    assert st == {"vid1": "done", "vid2_reupload": "done", "vid3_broken": "failed"}
    n1 = p.db.scalar("SELECT n_exported FROM videos WHERE video_id='vid1'")
    n2 = p.db.scalar("SELECT n_exported FROM videos WHERE video_id='vid2_reupload'")
    assert n1 > 5 and n2 <= max(1, n1 // 5)       # re-upload deduped globally
    assert p.db.scalar("SELECT COUNT(*) FROM batches WHERE status='ready'") >= 1
    assert not list(p.vdir.glob("*"))              # temp videos cleaned up
