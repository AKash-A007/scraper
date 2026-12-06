"""Stage 2 - DOWNLOAD: fetch one video with yt-dlp (video stream only - no audio, no merge)."""
import os
import shutil
from pathlib import Path

import yt_dlp

# yt-dlp error substrings that will never succeed on retry
PERMANENT_ERRORS = (
    "private video", "video unavailable", "has been removed", "copyright", "members-only",
    "join this channel", "confirm your age", "not available in your country", "this live event", "premieres in",
)


class PermanentDownloadError(Exception):
    pass


def free_gb(path) -> float:
    return shutil.disk_usage(path).free / 1e9


def download(video_id: str, out_dir: Path, cfg) -> Path:
    d = cfg["download"]
    out_dir.mkdir(parents=True, exist_ok=True)
    if free_gb(out_dir) < d["min_free_disk_gb"]:
        raise RuntimeError(f"low disk space (<{d['min_free_disk_gb']} GB free)")
    h = d["max_height"]
    opts = {
        "format": f"bv*[height<={h}][ext=mp4]/bv*[height<={h}]/b[height<={h}]/b",
        "outtmpl": str(out_dir / f"{video_id}.%(ext)s"),
        "quiet": True, "no_warnings": True, "noplaylist": True, "noprogress": True,
        "retries": 5, "fragment_retries": 5, "socket_timeout": 30, "continuedl": True,
        "max_filesize": d["max_filesize_mb"] * 1024 * 1024,
        "sleep_interval_requests": 1,
    }
    if d.get("rate_limit_kbps"):
        opts["ratelimit"] = d["rate_limit_kbps"] * 1024
    proxy = os.environ.get(d.get("proxy_env") or "", "")
    if proxy:
        opts["proxy"] = proxy
    if d.get("cookies_file"):
        opts["cookiefile"] = d["cookies_file"]
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
            path = Path(ydl.prepare_filename(info))
    except yt_dlp.utils.DownloadError as e:
        msg = str(e).lower()
        if any(k in msg for k in PERMANENT_ERRORS):
            raise PermanentDownloadError(str(e)[:300]) from e
        raise
    if not path.exists():
        found = [p for p in out_dir.glob(f"{video_id}.*") if not p.name.endswith(".part")]
        if not found:
            raise PermanentDownloadError("no file produced (over max_filesize or no matching format)")
        path = found[0]
    return path
