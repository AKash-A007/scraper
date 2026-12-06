"""Stages 3-5 - SAMPLE -> QUALITY -> DEDUP.

Sampling: ffmpeg decodes at sample_fps * oversample (e.g. 4 fps), then from every window of
`oversample` frames we keep only the SHARPEST one. This avoids exporting motion-blurred frames
that a naive 1-fps sampler picks by chance.
"""
import subprocess
import tempfile
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image


def probe_duration(video: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
                         capture_output=True, text=True, timeout=120)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0


def extract_candidates(video: Path, cfg, tmp: Path):
    f = cfg["frames"]
    dur = probe_duration(video)
    if dur <= 0:
        raise RuntimeError("unreadable video (ffprobe found no duration)")
    start = f["skip_first_s"] if dur > f["skip_first_s"] + f["skip_last_s"] + 5 else 0
    end = dur - f["skip_last_s"] if start else dur
    fps = f["sample_fps"] * f["oversample"]
    budget = f["max_frames_per_video"] * 3 * f["oversample"]  # keep decode cost bounded for long videos
    if (end - start) * fps > budget:
        fps = budget / (end - start)
    m = f["resize_max_side"]
    vf = f"fps={fps:.6f},scale='if(gt(iw,ih),min({m},iw),-2)':'if(gt(iw,ih),-2,min({m},ih))'"
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(video),
           "-vf", vf, "-q:v", "2", str(tmp / "f_%06d.jpg")]
    subprocess.run(cmd, check=True, timeout=3600)
    files = sorted(tmp.glob("f_*.jpg"))
    return [(start + i / fps, p) for i, p in enumerate(files)]


def crop_letterbox(img, thr=12):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rows = np.where(gray.max(axis=1) > thr)[0]
    cols = np.where(gray.max(axis=0) > thr)[0]
    if len(rows) < 10 or len(cols) < 10:
        return img
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def sharpness(img) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def quality_check(img, q):
    """-> (ok, reason, sharpness)"""
    h, w = img.shape[:2]
    if min(h, w) < q["min_side_px"]:
        return False, "small", 0.0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean, std = float(gray.mean()), float(gray.std())
    if mean < q["min_brightness"]:
        return False, "dark", 0.0
    if mean > q["max_brightness"]:
        return False, "bright", 0.0
    if std < q["min_contrast_std"]:
        return False, "flat", 0.0
    s = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if s < q["blur_threshold"]:
        return False, "blur", s
    return True, "ok", s


def phash64(img) -> int:
    return int(str(imagehash.phash(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))), 16)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def popcount64(arr: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(arr)
    return np.unpackbits(arr.view(np.uint8).reshape(-1, 8), axis=1).sum(1)


class GlobalHashIndex:
    """pHash of every frame ever exported. Vectorised Hamming search (~ms per query at 1M frames)."""

    def __init__(self, db=None):
        rows = db.q("SELECT phash FROM frames") if db else []
        self.arr = np.array([int(r["phash"], 16) for r in rows], dtype=np.uint64)

    def __len__(self):
        return int(self.arr.size)

    def is_dup(self, h: int, thr: int) -> bool:
        if self.arr.size == 0:
            return False
        return bool(popcount64(np.bitwise_xor(self.arr, np.uint64(h))).min() <= thr)

    def add(self, hashes):
        if hashes:
            self.arr = np.concatenate([self.arr, np.array(hashes, dtype=np.uint64)])


def select_frames(video: Path, cfg, gindex: GlobalHashIndex, rejects_dir: Path | None = None):
    """-> (frames, stats). frames: [{t, img(BGR), phash, sharpness}]"""
    q, dd, f = cfg["quality"], cfg["dedup"], cfg["frames"]
    stats = {"candidates": 0}
    kept, recent = [], []

    def reject(img, why, t):
        stats[why] = stats.get(why, 0) + 1
        if rejects_dir is not None and stats[why] <= 3:
            rejects_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(rejects_dir / f"{video.stem}_{why}_{t:.1f}.jpg"), img)

    with tempfile.TemporaryDirectory() as td:
        cands = extract_candidates(video, cfg, Path(td))
        stats["decoded"] = len(cands)
        win = max(1, f["oversample"])
        for i in range(0, len(cands), win):
            # --- pick sharpest acceptable frame in this window ---
            best, last_reject = None, None
            for t, p in cands[i:i + win]:
                img = cv2.imread(str(p))
                if img is None:
                    continue
                img = crop_letterbox(img)
                ok, why, s = quality_check(img, q)
                if ok and (best is None or s > best[2]):
                    best = (t, img, s)
                if not ok:
                    last_reject = (img, why, t)
            stats["candidates"] += 1
            if best is None:
                if last_reject:
                    reject(*last_reject)
                continue
            t, img, s = best
            h = phash64(img)
            if any(hamming(h, r) <= dd["phash_threshold_in_video"] for r in recent[-30:]):
                stats["dup_video"] = stats.get("dup_video", 0) + 1
                continue
            if gindex.is_dup(h, dd["phash_threshold_global"]):
                stats["dup_global"] = stats.get("dup_global", 0) + 1
                continue
            recent.append(h)
            kept.append({"t": t, "img": img, "phash": h, "sharpness": s})

    cap = f["max_frames_per_video"]
    if len(kept) > cap:  # spread evenly over the whole video
        idx = sorted(set(np.linspace(0, len(kept) - 1, cap).round().astype(int)))
        stats["capped"] = len(kept) - len(idx)
        kept = [kept[i] for i in idx]
    return kept, stats
