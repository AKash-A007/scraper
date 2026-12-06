"""Config loading: user YAML is deep-merged over DEFAULTS, then validated.
A bad config fails fast at startup with a readable message instead of crashing hours later."""
import copy

import yaml

DEFAULTS = {
    "paths": {"work_dir": "./data", "output_dir": "./output"},
    "youtube": {
        "api_key_env": "YOUTUBE_API_KEY",
        "max_search_calls_per_day": 95,
        "results_per_search": 50,
        "video_license": "creativeCommon",
        "video_definition": "high",
        "min_duration_s": 20,
        "max_duration_s": 1800,
        "relevance_language": "en",
        "region_code": None,
        "safe_search": "moderate",
        "refresh_hours": 24,
        "max_videos_per_channel": 15,
        "title_blocklist": [],
        "channel_blocklist": [],
    },
    "keyword_groups": [],
    "download": {
        "workers": 3,
        "buffer_max": 6,
        "max_height": 1080,
        "max_filesize_mb": 800,
        "min_free_disk_gb": 10,
        "rate_limit_kbps": None,
        "proxy_env": "YTDLP_PROXY",
        "cookies_file": None,
        "delete_video_after": True,
        "timeout_s": 1800,
    },
    "frames": {
        "sample_fps": 1.0,
        "oversample": 4,
        "max_frames_per_video": 300,
        "resize_max_side": 1920,
        "jpeg_quality": 95,
        "skip_first_s": 3,
        "skip_last_s": 5,
    },
    "quality": {
        "min_side_px": 480,
        "blur_threshold": 80.0,
        "min_brightness": 25,
        "max_brightness": 235,
        "min_contrast_std": 18,
        "save_rejects_sample": True,
    },
    "dedup": {"phash_threshold_in_video": 10, "phash_threshold_global": 6, "clip_cosine_threshold": 0.95},
    "relevance": {
        "enabled": True, "model": "ViT-B-32", "pretrained": "laion2b_s34b_b79k",
        "device": "auto", "min_score": 0.55, "batch_size": 64,
    },
    "privacy": {"blur_faces": False, "face_min_size_px": 24, "cascade_path": None},
    "prelabel": {"enabled": False, "model": "yolo11n.pt", "conf": 0.25, "classes": None, "device": "auto"},
    "export": {
        "batch_size": 500,
        "max_batch_age_hours": 6,
        "target_frames_per_group": None,
        "val_percent": 10,
        "test_percent": 0,
        "contact_sheet": True,
        "label_studio": {"enabled": False, "url": "http://localhost:8080", "token_env": "LABEL_STUDIO_TOKEN", "project_id": 1,
                         "image_url_prefix": None},
    },
    "storage": {"s3": {"enabled": False, "bucket": "", "prefix": "yt-frames/", "endpoint_url": None, "region": None}},
    "notify": {"webhook_env": "NOTIFY_WEBHOOK_URL", "on_batch_ready": True, "on_errors": True, "stall_hours": 3},
    "metrics": {"enabled": True, "port": 9108},
    "runner": {"max_queue": 300, "max_attempts": 4, "retry_base_minutes": 10, "idle_sleep_s": 60},
}


class ConfigError(ValueError):
    pass


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def validate(c):
    errs = []
    gs = c["keyword_groups"]
    if not gs:
        errs.append("keyword_groups is empty - add at least one group")
    names = set()
    for i, g in enumerate(gs):
        for key in ("name", "queries"):
            if not g.get(key):
                errs.append(f"keyword_groups[{i}] missing '{key}'")
        if g.get("name") in names:
            errs.append(f"duplicate keyword group name {g.get('name')!r}")
        names.add(g.get("name"))
        if c["relevance"]["enabled"] and not g.get("positive"):
            errs.append(f"group {g.get('name')!r}: relevance enabled but no 'positive' prompts")
        g.setdefault("negative", [])
        g.setdefault("positive", [])
    yt = c["youtube"]
    if yt["video_license"] not in ("any", "creativeCommon"):
        errs.append("youtube.video_license must be 'any' or 'creativeCommon'")
    if not 1 <= yt["results_per_search"] <= 50:
        errs.append("youtube.results_per_search must be 1..50")
    if yt["min_duration_s"] >= yt["max_duration_s"]:
        errs.append("youtube.min_duration_s must be < max_duration_s")
    for k in ("phash_threshold_in_video", "phash_threshold_global"):
        if not 0 <= c["dedup"][k] <= 64:
            errs.append(f"dedup.{k} must be 0..64")
    if not 0 < c["relevance"]["min_score"] < 1:
        errs.append("relevance.min_score must be between 0 and 1")
    if c["frames"]["sample_fps"] <= 0 or c["frames"]["oversample"] < 1:
        errs.append("frames.sample_fps must be > 0 and frames.oversample >= 1")
    if c["export"]["val_percent"] + c["export"]["test_percent"] >= 100:
        errs.append("export.val_percent + test_percent must be < 100")
    if c["storage"]["s3"]["enabled"] and not c["storage"]["s3"]["bucket"]:
        errs.append("storage.s3.enabled but no bucket")
    if errs:
        raise ConfigError("Invalid config:\n  - " + "\n  - ".join(errs))
    return c


def load(path):
    with open(path) as f:
        user = yaml.safe_load(f) or {}
    return validate(_merge(DEFAULTS, user))
