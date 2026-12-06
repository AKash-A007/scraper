"""SQLite state store = the pipeline's job queue + audit log.

Video lifecycle:
  queued -> downloading -> downloaded -> processing -> done
     ^          |                            |
     +----------+---- retry w/ backoff ------+        (after max_attempts -> failed)
  skipped  = filtered at discovery (license, duration, blocklist, channel cap)
"""
import sqlite3
import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos(
  video_id      TEXT PRIMARY KEY,
  grp           TEXT, query TEXT, title TEXT, channel TEXT, channel_id TEXT,
  duration_s    INTEGER, license TEXT, published_at TEXT,
  status        TEXT DEFAULT 'queued',
  skip_reason   TEXT,
  attempts      INTEGER DEFAULT 0,
  next_retry_at REAL DEFAULT 0,
  local_path    TEXT,
  error         TEXT,
  n_candidates  INTEGER DEFAULT 0,
  n_exported    INTEGER DEFAULT 0,
  created_at    REAL, updated_at REAL
);
CREATE INDEX IF NOT EXISTS ix_videos_status ON videos(status, next_retry_at);
CREATE INDEX IF NOT EXISTS ix_videos_channel ON videos(channel_id);

CREATE TABLE IF NOT EXISTS frames(
  frame_id TEXT PRIMARY KEY, video_id TEXT, grp TEXT, t_sec REAL, phash TEXT,
  relevance REAL, sharpness REAL, split TEXT, batch_id TEXT, path TEXT, created_at REAL
);
CREATE INDEX IF NOT EXISTS ix_frames_batch ON frames(batch_id);
CREATE INDEX IF NOT EXISTS ix_frames_grp ON frames(grp);

CREATE TABLE IF NOT EXISTS quota(day TEXT PRIMARY KEY, search_calls INTEGER DEFAULT 0, units INTEGER DEFAULT 0);

CREATE TABLE IF NOT EXISTS query_state(
  query TEXT PRIMARY KEY, grp TEXT, page_token TEXT, exhausted_at REAL,
  published_after TEXT, last_run REAL, total_results INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS batches(
  batch_id TEXT PRIMARY KEY, status TEXT, n_images INTEGER DEFAULT 0,
  opened_at REAL, closed_at REAL, synced INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS events(ts REAL, level TEXT, stage TEXT, video_id TEXT, message TEXT);
"""


def quota_day() -> str:
    """YouTube quota resets at midnight Pacific Time."""
    return datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d")


class DB:
    def __init__(self, path):
        self.conn = sqlite3.connect(str(path), check_same_thread=False, timeout=60)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(SCHEMA)
        self.lock = threading.RLock()

    def x(self, sql, args=()):
        with self.lock:
            cur = self.conn.execute(sql, args)
            self.conn.commit()
            return cur

    def q(self, sql, args=()):
        with self.lock:
            return self.conn.execute(sql, args).fetchall()

    def one(self, sql, args=()):
        rows = self.q(sql, args)
        return rows[0] if rows else None

    def scalar(self, sql, args=()):
        r = self.one(sql, args)
        return r[0] if r else None

    def event(self, level, stage, message, video_id=None):
        self.x("INSERT INTO events VALUES(?,?,?,?,?)", (time.time(), level, stage, video_id, str(message)[:1000]))

    # ---- quota ----
    def search_calls_today(self):
        return self.scalar("SELECT search_calls FROM quota WHERE day=?", (quota_day(),)) or 0

    def add_quota(self, search_calls=0, units=0):
        d = quota_day()
        with self.lock:
            self.conn.execute("INSERT OR IGNORE INTO quota(day) VALUES(?)", (d,))
            self.conn.execute("UPDATE quota SET search_calls=search_calls+?, units=units+? WHERE day=?",
                              (search_calls, units, d))
            self.conn.commit()

    # ---- queue ops ----
    def recover_stuck(self, file_exists):
        """After a crash: in-flight downloads restart; processed-but-unfinished go back to downloaded if file still there."""
        with self.lock:
            self.conn.execute("UPDATE videos SET status='queued' WHERE status='downloading'")
            for r in self.conn.execute("SELECT video_id, local_path FROM videos WHERE status IN ('processing','downloaded')").fetchall():
                st = "downloaded" if r["local_path"] and file_exists(r["local_path"]) else "queued"
                self.conn.execute("UPDATE videos SET status=? WHERE video_id=?", (st, r["video_id"]))
            self.conn.commit()

    def count(self, status):
        return self.scalar("SELECT COUNT(*) FROM videos WHERE status=?", (status,))

    def claim(self, from_status, to_status, n=1, bump_attempts=False):
        """Atomically move up to n ready videos between states (safe across threads)."""
        now = time.time()
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM videos WHERE status=? AND next_retry_at<=? ORDER BY next_retry_at, created_at LIMIT ?",
                (from_status, now, n)).fetchall()
            for r in rows:
                self.conn.execute(
                    f"UPDATE videos SET status=?, updated_at=?{', attempts=attempts+1' if bump_attempts else ''} WHERE video_id=?",
                    (to_status, now, r["video_id"]))
            self.conn.commit()
        out = [dict(r) for r in rows]
        for r in out:
            r["status"] = to_status
            if bump_attempts:
                r["attempts"] += 1
        return out

    def set_video(self, vid, **kw):
        kw["updated_at"] = time.time()
        cols = ", ".join(f"{k}=?" for k in kw)
        self.x(f"UPDATE videos SET {cols} WHERE video_id=?", (*kw.values(), vid))

    def fail_or_retry(self, video, err, max_attempts, base_minutes, permanent=False):
        attempts = video.get("attempts", 0)
        if permanent or attempts >= max_attempts:
            self.set_video(video["video_id"], status="failed", error=str(err)[:500])
            return "failed"
        delay = base_minutes * 60 * (3 ** max(attempts - 1, 0))  # 10m, 30m, 90m ...
        self.set_video(video["video_id"], status="queued", error=str(err)[:500], next_retry_at=time.time() + delay)
        return "retry"
