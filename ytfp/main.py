"""Orchestrator: long-running worker threads that talk only through the SQLite job queue.

  DiscoverWorker  x1  keeps the queue topped up (respects daily API budget)
  DownloadWorker  xN  queued -> downloaded   (bounded buffer so disk never fills)
  Processor       x1  downloaded -> done     (frames, quality, dedup, CLIP, privacy, pre-label, export)
  Watchdog        x1  metrics, stale batches, stall / error-rate alerts, config hot-reload

CLI:
  python -m ytfp.main run                 run forever (Docker / systemd)
  python -m ytfp.main stats               progress report
  python -m ytfp.main validate            check config.yaml and exit
  python -m ytfp.main retry-failed        put failed videos back in the queue
  python -m ytfp.main test-file a.mp4     run stages 3-8 on a local video (no YouTube needed)
"""
import argparse
import fcntl
import json
import logging
import logging.handlers
import os
import signal
import threading
import time
from pathlib import Path

from . import config as config_mod
from .db import DB
from .discover import QuotaExceeded, discover_once
from .download import PermanentDownloadError, download
from .export import Exporter
from .frames import GlobalHashIndex, select_frames
from .integrations import Metrics, Notifier, S3Sync

log = logging.getLogger("main")


# ------------------------------------------------------------------ logging
class JsonFormatter(logging.Formatter):
    def format(self, r):
        d = {"ts": self.formatTime(r, "%Y-%m-%dT%H:%M:%S"), "level": r.levelname, "logger": r.name,
             "thread": r.threadName, "msg": r.getMessage()}
        if r.exc_info:
            d["exc"] = self.formatException(r.exc_info)
        return json.dumps(d)


def setup_logging(work: Path):
    work.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fh = logging.handlers.RotatingFileHandler(work / "pipeline.jsonl", maxBytes=20_000_000, backupCount=10)
    fh.setFormatter(JsonFormatter())  # machine-readable (Loki / ELK / CloudWatch)
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(threadName)-11s %(name)s: %(message)s"))
    root.handlers = [fh, sh]


# ------------------------------------------------------------------ pipeline
class Pipeline:
    def __init__(self, cfg_path, start_metrics=True):
        self.cfg_path = cfg_path
        self.cfg = config_mod.load(cfg_path)
        self.cfg_mtime = os.path.getmtime(cfg_path)
        self.work = Path(self.cfg["paths"]["work_dir"])
        self.work.mkdir(parents=True, exist_ok=True)
        self.vdir = self.work / "videos"
        self.stop = threading.Event()
        self.db = DB(self.work / "state.db")
        self.db.recover_stuck(lambda p: Path(p).exists())
        self.notifier = Notifier(self.cfg)
        self.metrics = Metrics(self.cfg) if start_metrics else Metrics({"metrics": {"enabled": False}})
        self.gindex = GlobalHashIndex(self.db)
        log.info("global dedup index: %d frames", len(self.gindex))

        c = self.cfg
        self.relevance = self.blur = self.prelabel = None
        if c["relevance"]["enabled"]:
            from .relevance import RelevanceFilter
            self.relevance = RelevanceFilter(c, self.work / "clip_embeddings.npy")
        if c["privacy"]["blur_faces"]:
            from .privacy import FaceBlurrer
            self.blur = FaceBlurrer(c)
        if c["prelabel"]["enabled"]:
            from .prelabel import PreLabeler
            self.prelabel = PreLabeler(c)
        s3 = S3Sync(c) if c["storage"]["s3"]["enabled"] else None
        self.exporter = Exporter(self.db, c, self.notifier, s3, self.metrics,
                                 model_name=c["prelabel"]["model"] if self.prelabel else None)
        self.last_export = time.time()
        self._alerted = {}

    def group(self, name):
        return next((g for g in self.cfg["keyword_groups"] if g["name"] == name), None)

    def sleep(self, s):
        self.stop.wait(s)

    # ---------------- workers ----------------
    def discover_worker(self):
        while not self.stop.is_set():
            try:
                if self.db.count("queued") >= self.cfg["runner"]["max_queue"]:
                    self.sleep(60)
                    continue
                n = discover_once(self.db, self.cfg)
                if n < 0:
                    log.info("daily search budget used (%d calls) - waiting for reset", self.db.search_calls_today())
                    self.sleep(1800)
                elif n == 0 and self.db.count("queued") == 0:
                    self.sleep(self.cfg["runner"]["idle_sleep_s"] * 5)
                else:
                    self.sleep(1)
            except QuotaExceeded as e:
                log.warning("YouTube quota exceeded: %s", e)
                self.sleep(1800)
            except Exception as e:
                log.exception("discover error")
                self.db.event("error", "discover", e)
                self.sleep(300)

    def download_worker(self):
        d = self.cfg["download"]
        while not self.stop.is_set():
            busy = self.db.count("downloaded") + self.db.count("downloading")
            if busy >= d["buffer_max"]:
                self.sleep(5)
                continue
            vids = self.db.claim("queued", "downloading", 1, bump_attempts=True)
            if not vids:
                self.sleep(10)
                continue
            v = vids[0]
            t0 = time.time()
            try:
                path = download(v["video_id"], self.vdir, self.cfg)
                self.db.set_video(v["video_id"], status="downloaded", local_path=str(path), error=None)
                log.info("downloaded %s (%.1f MB, %.0fs)", v["video_id"], path.stat().st_size / 1e6, time.time() - t0)
            except PermanentDownloadError as e:
                self._fail(v, e, "download", permanent=True)
            except Exception as e:
                self._fail(v, e, "download")
            finally:
                if self.metrics.on:
                    self.metrics.stage_s.labels("download").inc(time.time() - t0)

    def _fail(self, v, e, stage, permanent=False):
        r = self.cfg["runner"]
        res = self.db.fail_or_retry(v, e, r["max_attempts"], r["retry_base_minutes"], permanent)
        log.warning("%s %s %s: %s", stage, v["video_id"], res, str(e)[:200])
        self.db.event("warn" if res == "retry" else "error", stage, e, v["video_id"])
        if res == "failed" and self.metrics.on:
            self.metrics.videos.labels("failed").inc()
        for p in self.vdir.glob(f"{v['video_id']}.*"):
            p.unlink(missing_ok=True)

    def processor(self):
        while not self.stop.is_set():
            vids = self.db.claim("downloaded", "processing", 1)
            if not vids:
                self.sleep(3)
                continue
            v = vids[0]
            try:
                cands, n, stats = self.process_file(v, Path(v["local_path"]))
                self.db.set_video(v["video_id"], status="done", n_candidates=cands, n_exported=n, error=None)
                if self.metrics.on:
                    self.metrics.videos.labels("done").inc()
            except Exception as e:
                log.exception("processing %s failed", v["video_id"])
                self._fail(v, e, "process")
                continue
            if self.cfg["download"]["delete_video_after"]:
                for p in self.vdir.glob(f"{v['video_id']}.*"):
                    p.unlink(missing_ok=True)

    def process_file(self, video, path: Path):
        c = self.cfg
        t0 = time.time()
        rej = Path(c["paths"]["output_dir"]) / "_rejects" if c["quality"]["save_rejects_sample"] else None
        frames, stats = select_frames(path, c, self.gindex, rej)
        t1 = time.time()
        new_embs = []
        if self.relevance and frames:
            g = self.group(video["grp"])
            if g:
                frames, new_embs, st = self.relevance.filter(frames, g)
                stats.update(st)
        t2 = time.time()
        if self.blur:
            for f in frames:
                f["img"], f["faces_blurred"] = self.blur(f["img"])
        if self.prelabel:
            for f in frames:
                f["boxes"] = self.prelabel(f["img"])
        t3 = time.time()
        n = self.exporter.add(video, frames)
        # commit dedup state only after export succeeded
        self.gindex.add([f["phash"] for f in frames])
        if self.relevance:
            self.relevance.commit(new_embs)
        stats["exported"] = n
        if n:
            self.last_export = time.time()
        if self.metrics.on:
            self.metrics.frame_stats(stats)
            for k, s in (("frames", t1 - t0), ("relevance", t2 - t1), ("privacy_prelabel", t3 - t2), ("export", time.time() - t3)):
                self.metrics.stage_s.labels(k).inc(s)
        log.info("%s [%s] %s", video["video_id"], video["grp"], stats)
        return stats.get("candidates", 0), n, stats

    def watchdog(self):
        while not self.stop.is_set():
            try:
                self._maybe_reload_config()
                self.exporter.close_stale()
                self.metrics.refresh(self.db)
                if self.metrics.on:
                    self.metrics.heartbeat.set(time.time())
                (self.work / "heartbeat").write_text(str(time.time()))
                self._alerts()
            except Exception:
                log.exception("watchdog error")
            self.sleep(60)

    def _alert_once(self, key, text, every_s=3600):
        if time.time() - self._alerted.get(key, 0) > every_s:
            self._alerted[key] = time.time()
            log.error("ALERT: %s", text)
            self.notifier.send(f":warning: {text}", kind="error")

    def _alerts(self):
        stall = self.cfg["notify"]["stall_hours"] * 3600
        pending = self.db.count("queued") + self.db.count("downloaded")
        if pending and time.time() - self.last_export > stall:
            self._alert_once("stall", f"no frames exported for {stall / 3600:.0f}h while {pending} videos are pending")
        since = time.time() - 3600
        errs = self.db.scalar("SELECT COUNT(*) FROM events WHERE level='error' AND ts>?", (since,)) or 0
        warns = self.db.scalar("SELECT COUNT(*) FROM events WHERE level='warn' AND stage='download' AND ts>?", (since,)) or 0
        if errs + warns >= 20:
            top = self.db.scalar("SELECT message FROM events WHERE ts>? ORDER BY ts DESC LIMIT 1", (since,))
            self._alert_once("errors", f"{errs + warns} errors in the last hour. Latest: {str(top)[:200]}")

    def _maybe_reload_config(self):
        m = os.path.getmtime(self.cfg_path)
        if m == self.cfg_mtime:
            return
        self.cfg_mtime = m
        try:
            new = config_mod.load(self.cfg_path)
        except Exception as e:
            log.error("config.yaml changed but is INVALID - keeping old config:\n%s", e)
            self.notifier.send(f"config.yaml invalid, still using previous version: {e}", kind="error")
            return
        # keywords, thresholds, limits hot-reload; model/storage changes need a restart
        self.cfg.update({k: new[k] for k in ("youtube", "keyword_groups", "frames", "quality", "dedup", "export", "runner", "notify")})
        self.cfg["relevance"]["min_score"] = new["relevance"]["min_score"]
        log.info("config reloaded")

    # ---------------- lifecycle ----------------
    def run(self):
        lock = open(self.work / ".lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another pipeline instance is already running on this work_dir")

        def _stop(*_):
            log.warning("shutdown requested - finishing in-flight work")
            self.stop.set()
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, _stop)
            signal.signal(signal.SIGINT, _stop)

        threads = [threading.Thread(target=self.discover_worker, name="discover", daemon=True),
                   threading.Thread(target=self.processor, name="processor", daemon=True),
                   threading.Thread(target=self.watchdog, name="watchdog", daemon=True)]
        threads += [threading.Thread(target=self.download_worker, name=f"download-{i}", daemon=True)
                    for i in range(self.cfg["download"]["workers"])]
        for t in threads:
            t.start()
        log.info("pipeline started: %d threads", len(threads))
        self.notifier.send("pipeline started")
        while not self.stop.is_set():
            for t in threads:
                if not t.is_alive():
                    log.critical("thread %s died - exiting so the supervisor restarts us", t.name)
                    self.notifier.send(f"thread {t.name} died, restarting", kind="error")
                    self.stop.set()
            self.stop.wait(10)
        for t in threads:
            t.join(timeout=120)
        log.info("stopped cleanly")


# ------------------------------------------------------------------ CLI helpers
def stats(cfg_path):
    cfg = config_mod.load(cfg_path)
    db = DB(Path(cfg["paths"]["work_dir"]) / "state.db")
    print("== Videos ==")
    for r in db.q("SELECT status, COUNT(*) c FROM videos GROUP BY status ORDER BY c DESC"):
        print(f"  {r['status']:<12} {r['c']}")
    print("== Skipped at discovery (why) ==")
    for r in db.q("SELECT skip_reason, COUNT(*) c FROM videos WHERE status='skipped' GROUP BY skip_reason ORDER BY c DESC"):
        print(f"  {r['skip_reason']:<18} {r['c']}")
    print("== Frames per group / split ==")
    for r in db.q("SELECT grp, split, COUNT(*) c FROM frames GROUP BY grp, split"):
        print(f"  {r['grp']:<22} {r['split']:<6} {r['c']}")
    print("== Yield per query (frames per processed video) ==")
    for r in db.q("""SELECT query, COUNT(*) v, SUM(n_exported) f FROM videos WHERE status='done'
                     GROUP BY query ORDER BY 1.0*SUM(n_exported)/COUNT(*) DESC"""):
        print(f"  {r['f'] / r['v']:6.1f}  ({r['v']} videos)  {r['query']}")
    print("== Batches ==")
    for r in db.q("SELECT status, COUNT(*) c, SUM(n_images) n FROM batches GROUP BY status"):
        print(f"  {r['status']:<9} {r['c']} batches, {r['n']} images")
    print(f"== Search calls today: {db.search_calls_today()}/{cfg['youtube']['max_search_calls_per_day']}")
    print("== Top errors (24h) ==")
    for r in db.q("""SELECT stage, substr(message,1,90) m, COUNT(*) c FROM events WHERE ts>?
                     GROUP BY stage, m ORDER BY c DESC LIMIT 6""", (time.time() - 86400,)):
        print(f"  {r['c']:>4}  [{r['stage']}] {r['m']}")


def main():
    ap = argparse.ArgumentParser(prog="ytfp")
    ap.add_argument("cmd", choices=["run", "stats", "validate", "retry-failed", "test-file"])
    ap.add_argument("file", nargs="?")
    ap.add_argument("--config", default=os.environ.get("YTFP_CONFIG", "config.yaml"))
    ap.add_argument("--group", default=None)
    a = ap.parse_args()

    if a.cmd == "validate":
        config_mod.load(a.config)
        print("config OK")
        return
    if a.cmd == "stats":
        return stats(a.config)
    cfg = config_mod.load(a.config)
    if a.cmd == "retry-failed":
        db = DB(Path(cfg["paths"]["work_dir"]) / "state.db")
        n = db.x("UPDATE videos SET status='queued', attempts=0, next_retry_at=0 WHERE status='failed'").rowcount
        print(f"{n} videos re-queued")
        return
    setup_logging(Path(cfg["paths"]["work_dir"]))
    if a.cmd == "run":
        Pipeline(a.config).run()
    else:  # test-file
        p = Pipeline(a.config, start_metrics=False)
        path = Path(a.file)
        v = {"video_id": path.stem, "grp": a.group or cfg["keyword_groups"][0]["name"], "query": "local-test",
             "title": path.name, "channel": "local", "license": "local", "published_at": ""}
        p.process_file(v, path)
        for r in p.db.q("SELECT batch_id FROM batches WHERE status='open'"):
            p.exporter.close(r["batch_id"])


if __name__ == "__main__":
    main()
