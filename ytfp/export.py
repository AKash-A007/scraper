"""Stage 8 - EXPORT: annotator-ready batches with full provenance.

output/batches/batch_00001/
  images/<video_id>_<ms>.jpg
  labels/<video_id>_<ms>.txt        (only if prelabel.enabled - YOLO format pre-labels)
  manifest.csv / manifest.jsonl     (source URL with timestamp, channel, license, split, scores ...)
  labelstudio_tasks.json            (import-ready tasks, incl. pre-label predictions)
  contact_sheet.jpg                 (thumbnail grid for a 10-second visual QA by the team lead)
  READY                             (written LAST - consumers only pick up folders containing it)
"""
import csv
import hashlib
import json
import logging
import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import requests

from .integrations import push_label_studio, write_json
from .prelabel import to_labelstudio_prediction, to_yolo_txt

log = logging.getLogger("export")


def split_for(video_id, val_pct, test_pct):
    """Split by VIDEO (not by frame) so near-identical frames never leak between train and val."""
    b = int(hashlib.md5(video_id.encode()).hexdigest(), 16) % 100
    if b < test_pct:
        return "test"
    if b < test_pct + val_pct:
        return "val"
    return "train"


def contact_sheet(img_paths, out, cols=10, thumb=192):
    if not img_paths:
        return
    paths = img_paths[:100]
    rows = math.ceil(len(paths) / cols)
    th = thumb * 9 // 16
    sheet = np.full((rows * th, cols * thumb, 3), 30, np.uint8)
    for i, p in enumerate(paths):
        im = cv2.imread(str(p))
        if im is None:
            continue
        im = cv2.resize(im, (thumb, th), interpolation=cv2.INTER_AREA)
        r, c = divmod(i, cols)
        sheet[r * th:(r + 1) * th, c * thumb:(c + 1) * thumb] = im
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


class Exporter:
    def __init__(self, db, cfg, notifier=None, s3=None, metrics=None, model_name=None):
        self.db, self.cfg, self.notifier, self.s3, self.metrics = db, cfg, notifier, s3, metrics
        self.model_name = model_name
        self.lock = threading.RLock()  # processor adds while watchdog may close stale batches
        self.root = Path(cfg["paths"]["output_dir"]) / "batches"
        self.root.mkdir(parents=True, exist_ok=True)

    def _open_batch(self):
        row = self.db.one("SELECT batch_id FROM batches WHERE status='open' ORDER BY opened_at DESC LIMIT 1")
        if row:
            return row["batch_id"]
        n = (self.db.scalar("SELECT COUNT(*) FROM batches") or 0) + 1
        bid = f"batch_{n:05d}"
        self.db.x("INSERT INTO batches(batch_id, status, n_images, opened_at) VALUES(?,?,0,?)", (bid, "open", time.time()))
        (self.root / bid / "images").mkdir(parents=True, exist_ok=True)
        return bid

    def add(self, video, frames):
        with self.lock:
            return self._add(video, frames)

    def _add(self, video, frames):
        e = self.cfg["export"]
        split = split_for(video["video_id"], e["val_percent"], e["test_percent"])
        n = 0
        for f in frames:
            bid = self._open_batch()
            d = self.root / bid
            fid = f"{video['video_id']}_{int(round(f['t'] * 1000)):08d}"
            cv2.imwrite(str(d / "images" / f"{fid}.jpg"), f["img"], [cv2.IMWRITE_JPEG_QUALITY, self.cfg["frames"]["jpeg_quality"]])
            boxes = f.get("boxes")
            if boxes is not None:
                (d / "labels").mkdir(exist_ok=True)
                (d / "labels" / f"{fid}.txt").write_text(to_yolo_txt(boxes))
            meta = {
                "frame_id": fid, "file": f"images/{fid}.jpg", "group": video["grp"], "split": split,
                "video_id": video["video_id"], "timestamp_s": round(f["t"], 2),
                "source_url": f"https://www.youtube.com/watch?v={video['video_id']}&t={int(f['t'])}s",
                "title": video.get("title", ""), "channel": video.get("channel", ""), "license": video.get("license", ""),
                "query": video.get("query", ""), "published_at": video.get("published_at", ""),
                "relevance": round(f.get("relevance", -1.0), 4), "sharpness": round(f.get("sharpness", 0.0), 1),
                "faces_blurred": f.get("faces_blurred", 0), "n_prelabels": len(boxes) if boxes is not None else None,
                "width": int(f["img"].shape[1]), "height": int(f["img"].shape[0]),
            }
            with open(d / "manifest.jsonl", "a") as fh:
                fh.write(json.dumps(meta) + "\n")
            if boxes is not None:
                with open(d / "prelabels.jsonl", "a") as fh:
                    fh.write(json.dumps({"frame_id": fid, "boxes": boxes}) + "\n")
            self.db.x("""INSERT OR IGNORE INTO frames(frame_id, video_id, grp, t_sec, phash, relevance, sharpness, split,
                         batch_id, path, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                      (fid, video["video_id"], video["grp"], f["t"], f"{f['phash']:016x}", f.get("relevance"),
                       f.get("sharpness"), split, bid, f"{bid}/images/{fid}.jpg", time.time()))
            self.db.x("UPDATE batches SET n_images=n_images+1 WHERE batch_id=?", (bid,))
            n += 1
            if self.db.scalar("SELECT n_images FROM batches WHERE batch_id=?", (bid,)) >= e["batch_size"]:
                self.close(bid)
        return n

    def close_stale(self):
        with self.lock:
            self._close_stale()

    def _close_stale(self):
        row = self.db.one("SELECT * FROM batches WHERE status='open'")
        if row and row["n_images"] > 0 and time.time() - row["opened_at"] > self.cfg["export"]["max_batch_age_hours"] * 3600:
            self.close(row["batch_id"])

    def close(self, bid):
        with self.lock:
            self._close(bid)

    def _close(self, bid):
        d = self.root / bid
        mf = d / "manifest.jsonl"
        rows = [json.loads(l) for l in mf.read_text().splitlines()] if mf.exists() else []
        if rows:
            with open(d / "manifest.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            self._labelstudio_tasks(d, bid, rows)
            if self.cfg["export"]["contact_sheet"]:
                contact_sheet([d / r["file"] for r in rows], d / "contact_sheet.jpg")
        groups = {}
        for r in rows:
            groups[r["group"]] = groups.get(r["group"], 0) + 1
        (d / "READY").write_text(json.dumps({"images": len(rows), "groups": groups,
                                             "closed": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
        self.db.x("UPDATE batches SET status='ready', closed_at=? WHERE batch_id=?", (time.time(), bid))
        log.info("batch %s READY (%d images) %s", bid, len(rows), groups)
        if self.metrics and self.metrics.on:
            self.metrics.batches.inc()
        self._deliver(d, bid, rows)

    def _labelstudio_tasks(self, d, bid, rows):
        ls = self.cfg["export"]["label_studio"]
        prefix = ls.get("image_url_prefix") or ""
        pre = {}
        pl = d / "prelabels.jsonl"
        if pl.exists():
            for line in pl.read_text().splitlines():
                o = json.loads(line)
                pre[o["frame_id"]] = o["boxes"]
        tasks = []
        for r in rows:
            t = {"data": {"image": f"{prefix}{bid}/{r['file']}", **{k: r[k] for k in ("frame_id", "group", "split", "source_url")}}}
            if r["frame_id"] in pre:
                t["predictions"] = [to_labelstudio_prediction(pre[r["frame_id"]], self.model_name or "prelabel")]
            tasks.append(t)
        write_json(d / "labelstudio_tasks.json", tasks)

    def _deliver(self, d, bid, rows):
        where = [str(d)]
        if self.s3:
            try:
                self.s3.upload_dir(d, bid)
                self.db.x("UPDATE batches SET synced=1 WHERE batch_id=?", (bid,))
                where.append(f"s3://{self.s3.bucket}/{self.s3.prefix}{bid}/")
            except Exception as e:
                log.error("S3 upload failed for %s: %s", bid, e)
                self.db.event("error", "s3", e)
        ls = self.cfg["export"]["label_studio"]
        if ls["enabled"] and rows:
            try:
                if ls.get("image_url_prefix"):  # images reachable by URL (S3 / local storage) -> import tasks WITH pre-labels
                    import os
                    url = f"{ls['url'].rstrip('/')}/api/projects/{ls['project_id']}/import"
                    tasks = json.loads((d / "labelstudio_tasks.json").read_text())
                    requests.post(url, headers={"Authorization": f"Token {os.environ[ls['token_env']]}"},
                                  json=tasks, timeout=300).raise_for_status()
                else:                            # upload the image files themselves
                    push_label_studio(self.cfg, d, rows)
                self.db.x("UPDATE batches SET status='uploaded' WHERE batch_id=?", (bid,))
                where.append(f"Label Studio project {ls['project_id']}")
            except Exception as e:
                log.error("Label Studio upload failed for %s: %s", bid, e)
                self.db.event("error", "labelstudio", e)
        if self.notifier:
            self.notifier.send(f"{bid} ready: {len(rows)} images -> {', '.join(where)}", kind="batch")
