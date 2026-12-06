"""Outbound integrations: S3/MinIO sync, Label Studio upload, Slack/Teams/Discord webhooks, Prometheus metrics."""
import json
import logging
import os
from pathlib import Path

import requests

log = logging.getLogger("integrations")


# ------------------------------------------------------------------ notifications
class Notifier:
    """Posts {"text": ...} to a webhook (Slack, Mattermost, Google Chat; Discord/Teams accept similar)."""

    def __init__(self, cfg):
        self.url = os.environ.get(cfg["notify"]["webhook_env"] or "", "")
        self.cfg = cfg["notify"]

    def send(self, text, kind="info"):
        if not self.url:
            return
        if kind == "batch" and not self.cfg["on_batch_ready"]:
            return
        if kind == "error" and not self.cfg["on_errors"]:
            return
        try:
            requests.post(self.url, json={"text": f"[yt-frame-pipeline] {text}", "content": f"[yt-frame-pipeline] {text}"},
                          timeout=15)
        except requests.RequestException as e:
            log.warning("webhook failed: %s", e)


# ------------------------------------------------------------------ S3 / MinIO
class S3Sync:
    def __init__(self, cfg):
        import boto3
        s = cfg["storage"]["s3"]
        self.bucket, self.prefix = s["bucket"], s["prefix"]
        self.client = boto3.client("s3", endpoint_url=s["endpoint_url"], region_name=s["region"])

    def upload_dir(self, d: Path, batch_id: str):
        n = 0
        # READY marker last, so consumers never see a half-uploaded batch
        files = sorted((p for p in d.rglob("*") if p.is_file()), key=lambda p: p.name == "READY")
        for p in files:
            key = f"{self.prefix}{batch_id}/{p.relative_to(d).as_posix()}"
            self.client.upload_file(str(p), self.bucket, key)
            n += 1
        return n


# ------------------------------------------------------------------ Label Studio
def push_label_studio(cfg, batch_dir: Path, rows):
    ls = cfg["export"]["label_studio"]
    token = os.environ.get(ls["token_env"], "")
    if not token:
        raise RuntimeError(f"{ls['token_env']} not set")
    url = f"{ls['url'].rstrip('/')}/api/projects/{ls['project_id']}/import"
    hdr = {"Authorization": f"Token {token}"}
    for i in range(0, len(rows), 50):
        files = [("files", (Path(r["file"]).name, open(batch_dir / r["file"], "rb"), "image/jpeg")) for r in rows[i:i + 50]]
        try:
            resp = requests.post(url, headers=hdr, files=files, timeout=300)
            resp.raise_for_status()
        finally:
            for _, (_, fh, _) in files:
                fh.close()


# ------------------------------------------------------------------ Prometheus
class Metrics:
    """Exposes /metrics on metrics.port for Prometheus + Grafana. No-op if prometheus_client is missing."""

    def __init__(self, cfg):
        self.on = False
        if not cfg["metrics"]["enabled"]:
            return
        try:
            from prometheus_client import Counter, Gauge, start_http_server
        except ImportError:
            log.warning("prometheus_client not installed - metrics disabled")
            return
        start_http_server(cfg["metrics"]["port"])
        self.on = True
        self.videos = Counter("ytfp_videos_total", "Videos finished", ["status"])
        self.frames = Counter("ytfp_frames_total", "Frames by outcome", ["outcome"])
        self.batches = Counter("ytfp_batches_ready_total", "Batches closed")
        self.queue = Gauge("ytfp_queue", "Videos per status", ["status"])
        self.quota = Gauge("ytfp_search_calls_today", "search.list calls used today")
        self.stage_s = Counter("ytfp_stage_seconds_total", "Time spent per stage", ["stage"])
        self.heartbeat = Gauge("ytfp_last_heartbeat_ts", "Unix time of last processor loop")

    def frame_stats(self, stats: dict):
        if self.on:
            for k, v in stats.items():
                if k not in ("candidates", "decoded"):
                    self.frames.labels(k).inc(v)

    def refresh(self, db):
        if not self.on:
            return
        for st in ("queued", "downloading", "downloaded", "processing", "done", "failed", "skipped"):
            self.queue.labels(st).set(db.count(st))
        self.quota.set(db.search_calls_today())


def write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)
