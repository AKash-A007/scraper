<div align="center">

# 🎞️ YT Frame Pipeline

**Automated, always-on data pipeline that turns search keywords into clean, deduplicated, relevant, annotation-ready image batches from YouTube videos.**

[![CI](https://github.com/AKash-A007/yt-frame-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/AKash-A007/yt-frame-pipeline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Docker](https://img.shields.io/badge/docker-ready-2496ED)
![CLIP](https://img.shields.io/badge/relevance-OpenCLIP-purple)
![Monitoring](https://img.shields.io/badge/monitoring-Prometheus%20%2B%20Grafana-orange)

`keywords` ➜ **search** ➜ **download** ➜ **sample** ➜ **quality gate** ➜ **dedup** ➜ **relevance (CLIP)** ➜ **pre-label / blur** ➜ **annotator batches**

![Architecture](docs/architecture.png)

</div>

---

## 📑 Table of contents

1. [Why this exists](#-why-this-exists)
2. [Key features](#-key-features)
3. [Architecture](#-architecture)
4. [The 8 stages in detail](#-the-8-stages-in-detail)
5. [Tech stack](#-tech-stack)
6. [Repository structure](#-repository-structure)
7. [Getting started](#-getting-started)
8. [Configuration reference](#-configuration-reference)
9. [Output format: what annotators receive](#-output-format-what-annotators-receive)
10. [Annotator workflow with Label Studio](#-annotator-workflow-with-label-studio)
11. [Monitoring and alerts](#-monitoring-and-alerts)
12. [Operations runbook](#-operations-runbook)
13. [Tuning playbook](#-tuning-playbook)
14. [Testing and CI](#-testing-and-ci)
15. [Troubleshooting / FAQ](#-troubleshooting--faq)
16. [Legal and compliance](#%EF%B8%8F-legal-and-compliance)
17. [Roadmap](#-roadmap)

---

## 🎯 Why this exists

Training a computer-vision model needs **lots of diverse, relevant images** for annotators to label. Doing that by hand means searching YouTube, scrubbing through videos, taking screenshots, throwing away blurry and duplicate ones, and keeping track of where each came from. That is slow, inconsistent and doesn't scale.

This pipeline does all of it **without supervision, 24/7**:

- You describe **what** you want in `config.yaml`: search queries, plus short text descriptions of a good frame and a junk frame.
- The pipeline **finds** videos, **extracts** the best frames, **rejects** blurry, dark, duplicate and off-topic ones, and **delivers** batches to annotators, optionally with pre-drawn boxes.
- Every image keeps a full **audit trail**: source video, timestamp, channel and license.

---

## ✨ Key features

| Category | Features |
|---|---|
| **Fully automated** | Separate long-running workers, crash recovery, retries with backoff, live config reload, self-restart under Docker/systemd |
| **Frame quality** | Keeps the sharpest frame per second (oversampled decode), letterbox crop, blur/exposure/contrast/resolution checks |
| **No duplicates** | Perceptual hash within each video **and** against every frame ever exported (catches re-uploads), plus CLIP-based semantic dedup |
| **Relevance** | CLIP zero-shot filter driven by plain-English positive/negative prompts |
| **Dataset hygiene** | Creative-Commons-only mode, per-channel cap, title/channel blocklists, per-group targets, train/val split **by video** |
| **Faster annotation** | Optional YOLO pre-labels exported as YOLO txt and Label Studio predictions; contact sheets for quick QA |
| **Privacy** | Optional face blurring before images leave the pipeline |
| **Integrations** | Label Studio auto-import, S3/MinIO sync, Slack/Teams/Discord webhooks |
| **Observability** | Prometheus metrics, ready-made Grafana dashboard, JSON logs, stall and error-rate alerts, `stats` CLI |
| **Engineering** | Config validation, single-instance lock, graceful shutdown, unit and end-to-end tests, GitHub Actions CI |

---

## 🏗️ Architecture

### Component view

The workers are **independent threads that never call each other**. They only move jobs through a **SQLite job queue** (WAL mode). So:

- a slow download never blocks the GPU, and the GPU never blocks downloads
- a crash at any point loses nothing: on restart, in-flight jobs go back to the right state
- each stage can be scaled or tuned on its own

```mermaid
flowchart LR
    subgraph EXT[External]
        API[(YouTube Data API v3)]
        CDN[(YouTube video CDN)]
    end

    subgraph INGEST[Ingest threads]
        D[1 · Discover worker ×1]
        DL[2 · Download workers ×N]
    end

    subgraph PROC[Processor thread · GPU]
        S[3 · Sample<br/>sharpest per 1 s]
        Q[4 · Quality gate]
        DD[5 · pHash dedup]
        R[6 · CLIP relevance<br/>+ semantic dedup]
        P[7 · Pre-label + blur]
        E[8 · Export batch]
    end

    DB[(SQLite job queue<br/>+ audit log)]
    BUF[/Video buffer on disk/]
    OUT[/output/batches/]
    W[Watchdog]

    API <--> D
    CDN --> DL
    D -- queued --> DB
    DB -- claim --> DL
    DL --> BUF
    BUF --> S --> Q --> DD --> R --> P --> E --> OUT
    OUT --> LS[Label Studio / CVAT]
    OUT --> S3[(S3 / MinIO)]
    W --> SL[Slack / Teams]
    W --> PR[Prometheus → Grafana]
    DB -.- W
```

### Video lifecycle (state machine)

Every video is a row in the `videos` table and moves through these states:

```mermaid
stateDiagram-v2
    [*] --> skipped: filtered at discovery<br/>(license, duration, live,<br/>blocklist, channel cap)
    [*] --> queued: passes filters
    queued --> downloading: download worker claims
    downloading --> downloaded: file on disk
    downloading --> queued: transient error<br/>(retry after 10m/30m/90m)
    downloading --> failed: permanent error<br/>(private, removed...)
    downloaded --> processing: processor claims
    processing --> done: frames exported
    processing --> queued: error (retry with backoff)
    queued --> failed: max_attempts reached
    done --> [*]
    failed --> queued: `retry-failed` CLI
```

**Crash recovery:** at startup, `downloading` jobs go back to `queued`. A `processing` job goes back to `downloaded` if its file is still on disk, otherwise to `queued`.

### Threading model

| Thread | Count | Responsibility |
|---|---|---|
| `discover` | 1 | Keeps the queue topped up to `runner.max_queue` while respecting the daily API budget |
| `download-N` | `download.workers` | `queued → downloaded`; never more than `download.buffer_max` videos on disk |
| `processor` | 1 | `downloaded → done`; runs every CPU/GPU-heavy stage (3–8) |
| `watchdog` | 1 | Config hot-reload, closing stale batches, metrics, heartbeat, alerts |
| main | 1 | Supervises the threads; if one dies, exits non-zero so Docker/systemd restarts the process |

---

## 🔬 The 8 stages in detail

### 1. Discover (`ytfp/discover.py`)
- Calls the **official YouTube Data API v3**: `search.list` to find videos, then `videos.list` for duration, license and channel in one cheap batched call.
- **Round-robin** over every query in every group, least-recently-run first, so all keywords get coverage.
- **Paginates** each query. When a query runs out of pages, it is marked exhausted. After `refresh_hours` it is searched again with `publishedAfter` and `order=date`, so only **new uploads** come back.
- **Metadata filters run before anything is downloaded** (this saves the most bandwidth):

  | Filter | Config key | Skip reason in DB |
  |---|---|---|
  | Live / upcoming streams | – | `live` |
  | Duration outside range | `youtube.min_duration_s`, `max_duration_s` | `duration` |
  | Not Creative Commons (re-checked from `status.license`, not just the search filter) | `youtube.video_license` | `license` |
  | Title contains a blocked word | `youtube.title_blocklist` | `title_blocklist` |
  | Blocked channel | `youtube.channel_blocklist` | `channel_blocklist` |
  | Channel already has too many videos | `youtube.max_videos_per_channel` | `channel_cap` |
- **Quota guard:** counts `search.list` calls per day (YouTube resets quota at midnight Pacific Time) and stops at `max_search_calls_per_day`.
- **Group targets:** once a group reaches `export.target_frames_per_group`, its queries are no longer searched.

### 2. Download (`ytfp/download.py`)
- `yt-dlp`, **video stream only** (no audio, so no merge step, smaller files), capped at `max_height` and `max_filesize_mb`.
- Errors are classified:
  - **Permanent** (private, removed, copyright-blocked, members-only, age-gated, region-locked): marked `failed` immediately, never retried.
  - **Transient** (network, throttling): retried with **exponential backoff** of `retry_base_minutes × 3^(attempt-1)`.
- A **disk guard** refuses to download below `min_free_disk_gb`, and the **bounded buffer** (`buffer_max`) keeps downloads from running far ahead of processing.
- Optional `YTDLP_PROXY` and `cookies_file` for networks that YouTube throttles.

### 3. Sample (`ytfp/frames.py`)
- `ffprobe` reads the duration; `ffmpeg` decodes at `sample_fps × oversample` (default 1 × 4 = **4 fps**), scaled so the longest side is at most `resize_max_side`.
- Frames are grouped into windows of `oversample` frames, and only the **sharpest** acceptable frame of each window is kept. A naive 1-fps sampler often lands on a motion-blurred frame; this doesn't.
- Skips `skip_first_s` (intros) and `skip_last_s` (end screens), and auto-crops **letterbox/pillarbox black bars**.
- For long videos the decode rate is lowered automatically, so cost stays bounded while still covering the whole video.

### 4. Quality gate (`ytfp/frames.py`)

| Check | Metric | Config key |
|---|---|---|
| Too small | shorter side in px | `quality.min_side_px` |
| Too dark / too bright | mean gray level | `quality.min_brightness` / `max_brightness` |
| Flat (fades, black or white screens, solid slides) | gray std-dev | `quality.min_contrast_std` |
| Blurry | variance of the Laplacian | `quality.blur_threshold` |

Up to 3 rejected examples per reason per video are saved to `output/_rejects/`, so you can **see** what each threshold throws away.

### 5. Dedup (`ytfp/frames.py`)
- **pHash** (64-bit perceptual hash) for every kept frame.
- **In-video:** compared with the last 30 kept frames (handles cameras that pan away and come back). Hamming distance ≤ `phash_threshold_in_video` counts as a duplicate.
- **Global:** compared with **every frame ever exported**, using a vectorised NumPy XOR + popcount index (milliseconds per query, even at a million frames). Catches re-uploads, compilations and mirrored channels.
- If more than `max_frames_per_video` frames survive, they are thinned **evenly across the video's timeline**.

### 6. Relevance (`ytfp/relevance.py`)
- **OpenCLIP** (default `ViT-B-32` trained on LAION-2B) embeds each frame and the group's text prompts.
- Score = probability mass on the **positive** prompts after a softmax over positive + negative prompts. Frames below `relevance.min_score` are dropped.
- **Negative prompts are the secret weapon:** describe the junk you see ("a person talking to the camera", "a title card with text", "a video game screenshot") and it disappears.
- **Semantic dedup:** CLIP embeddings are compared with every embedding ever exported (`data/clip_embeddings.npy`). Cosine ≥ `dedup.clip_cosine_threshold` is the same scene in a different crop, zoom or colour, and is dropped.
- Runs on CUDA, Apple MPS or CPU (`device: auto`).

### 7. Pre-label + privacy (`ytfp/prelabel.py`, `ytfp/privacy.py`)
- **Pre-labels (optional):** an Ultralytics YOLO model predicts boxes. They are exported as YOLO `labels/*.txt` and as Label Studio `predictions`, so annotators **correct** boxes instead of drawing them. Start with a COCO model and its `classes` filter, then switch to your own fine-tuned weights (see the [roadmap](#-roadmap)).
- **Face blur (optional):** OpenCV Haar-cascade detection plus a Gaussian blur with padding, for datasets that may contain bystanders.

### 8. Export and delivery (`ytfp/export.py`, `ytfp/integrations.py`)
- Frames are written into the open batch. A batch **closes** when it reaches `export.batch_size` images or after `export.max_batch_age_hours`, so annotators are never waiting on a half-full batch.
- **Split by video:** an md5 hash of `video_id` decides train/val/test, so frames from the same video never end up on both sides (no leakage, and stable across runs).
- On close: `manifest.csv`, `labelstudio_tasks.json`, `contact_sheet.jpg`, then the `READY` marker **last**. After that it optionally syncs to S3 (`READY` uploaded last there too), imports into Label Studio, and posts a webhook message.

---

## 🧰 Tech stack

| Layer | Technology | Why |
|---|---|---|
| Language | **Python 3.11+** | Ecosystem for CV/ML |
| Discovery | **YouTube Data API v3** | Official, quota-tracked search with license metadata |
| Download | **yt-dlp** | Most maintained YouTube downloader; auto-upgraded on every start |
| Decoding | **FFmpeg / ffprobe** | Fastest, most robust frame extraction |
| Classic CV | **OpenCV** | Sharpness, exposure, letterbox crop, face blur, contact sheets |
| Hashing | **imagehash** (pHash) + **NumPy** | Near-duplicate detection at scale |
| Relevance | **OpenCLIP** on **PyTorch** | Zero-shot, prompt-driven; no training needed |
| Pre-labels | **Ultralytics YOLO11** | Model-assisted labelling |
| State | **SQLite (WAL)** | Zero-ops, transactional job queue and audit log |
| Annotation | **Label Studio** (bundled) / CVAT | Annotator UI |
| Storage | **S3 / MinIO / GCS** (boto3) | Durable batch storage |
| Alerts | Slack / Teams / Discord webhooks | Push notifications |
| Monitoring | **Prometheus + Grafana** | Throughput, queues, quota, stage timings |
| Runtime | **Docker Compose** (tini, healthcheck, restart policy) / **systemd** | 24/7 supervision |
| Quality | **pytest** + **GitHub Actions** | Tests on every push |

---

## 📁 Repository structure

```
yt-frame-pipeline/
├── ytfp/                         # the Python package
│   ├── config.py                 # defaults + validation (fails fast, readable errors)
│   ├── db.py                     # SQLite job queue, state machine, retries, crash recovery
│   ├── discover.py               # [1] YouTube API search, filters, quota
│   ├── download.py               # [2] yt-dlp wrapper, error classification
│   ├── frames.py                 # [3-5] sampling, quality gate, pHash dedup
│   ├── relevance.py              # [6] CLIP scoring + semantic dedup
│   ├── privacy.py                # [7] face blurring
│   ├── prelabel.py               # [7] YOLO pre-labels → YOLO txt + Label Studio predictions
│   ├── export.py                 # [8] batches, manifest, splits, contact sheet, delivery
│   ├── integrations.py           # S3, Label Studio, webhooks, Prometheus metrics
│   └── main.py                   # worker threads, watchdog, CLI
├── tests/                        # unit tests + multi-threaded end-to-end test
├── deploy/
│   ├── prometheus.yml            # scrape config
│   ├── grafana/                  # datasource + ready-made dashboard
│   └── ytfp.service              # systemd unit (bare-metal alternative to Docker)
├── docs/architecture.{png,svg}   # architecture diagram
├── .github/workflows/ci.yml      # tests + docker build on every push
├── config.yaml                   # ← the only file you normally edit
├── docker-compose.yml            # pipeline (+ optional monitoring / Label Studio)
├── Dockerfile
├── Makefile
├── requirements.txt              # core deps
├── requirements-ml.txt           # torch, open_clip, ultralytics
├── requirements-dev.txt          # pytest
├── .env.example                  # secrets template
└── CHANGELOG.md
```

---

## 🚀 Getting started

### Prerequisites
- **Docker + Docker Compose** (recommended), or Python 3.11+ and FFmpeg
- An **NVIDIA GPU** with `nvidia-container-toolkit` is recommended for CLIP/YOLO. CPU works too, just slower. On CPU, remove the `deploy:` block from `docker-compose.yml`.
- A **YouTube Data API key**

### 1. Get a YouTube API key
1. Open [Google Cloud Console](https://console.cloud.google.com/) → create a project.
2. **APIs & Services → Library →** enable **YouTube Data API v3**.
3. **APIs & Services → Credentials → Create credentials → API key.** Restrict it to the YouTube Data API.

### 2. Configure
```bash
git clone https://github.com/AKash-A007/yt-frame-pipeline.git
cd yt-frame-pipeline
cp .env.example .env            # paste YOUTUBE_API_KEY (+ optional webhook, proxy, tokens)
```
Edit `config.yaml` → `keyword_groups`. One group per concept you want annotated:

```yaml
keyword_groups:
  - name: ship_at_sea
    queries:                       # what we type into YouTube
      - "cargo ship sailing open sea drone footage"
      - "fishing boat at sea aerial view"
    positive:                      # what a GOOD frame looks like (CLIP)
      - "an aerial photo of a ship on the sea"
      - "a photo of a boat on the water"
    negative:                      # what JUNK looks like (CLIP)
      - "a person talking to the camera"
      - "a title card with text"
      - "a black screen"
```
```bash
python -m ytfp.main validate      # or: docker compose run --rm pipeline python -m ytfp.main validate
```

### 3. Try it on a local video first (no YouTube needed)
```bash
pip install -r requirements.txt -r requirements-ml.txt
python -m ytfp.main test-file sample.mp4 --group ship_at_sea
# check output/batches/batch_00001/contact_sheet.jpg and output/_rejects/
```

### 4. Run 24/7
```bash
docker compose up -d --build                                       # pipeline only
docker compose --profile monitoring --profile labelstudio up -d    # + Grafana, Prometheus, Label Studio
docker compose logs -f pipeline
docker compose exec pipeline python -m ytfp.main stats
```

| Service | URL |
|---|---|
| Pipeline metrics | http://localhost:9108/metrics |
| Prometheus | http://localhost:9090 |
| Grafana (dashboard "YT Frame Pipeline") | http://localhost:3000 |
| Label Studio | http://localhost:8080 |

**Without Docker:** `make install && make test && make run`, or install `deploy/ytfp.service` with systemd.

---

## ⚙️ Configuration reference

All keys are optional except `keyword_groups`; the defaults live in `ytfp/config.py`. Keys marked 🔄 **hot-reload** while running. Changes to models or storage need a restart.

### `paths`
| Key | Default | Description |
|---|---|---|
| `work_dir` | `./data` | State DB, temp videos, logs, CLIP embedding bank |
| `output_dir` | `./output` | Annotator batches and `_rejects/` samples |

### `youtube` 🔄
| Key | Default | Description |
|---|---|---|
| `api_key_env` | `YOUTUBE_API_KEY` | Env var holding the API key |
| `max_search_calls_per_day` | `95` | Stop searching after this many `search.list` calls (default Google limit ≈100/day) |
| `results_per_search` | `50` | 1–50 results per call |
| `video_license` | `creativeCommon` | `creativeCommon` or `any` (see [Legal](#%EF%B8%8F-legal-and-compliance)) |
| `video_definition` | `high` | `high` = HD only, `any` |
| `min_duration_s` / `max_duration_s` | `20` / `1800` | Accepted video length |
| `relevance_language` | `en` | Search language bias |
| `region_code` | `null` | e.g. `IN` |
| `safe_search` | `moderate` | `none`, `moderate`, `strict` |
| `refresh_hours` | `24` | Re-search exhausted queries for new uploads this often |
| `max_videos_per_channel` | `15` | Diversity cap per channel |
| `title_blocklist` | `[]` | Skip videos whose title contains any of these (case-insensitive) |
| `channel_blocklist` | `[]` | Channel IDs or names to skip |

### `keyword_groups` 🔄
| Key | Required | Description |
|---|---|---|
| `name` | ✅ | Unique group / class name; appears in the manifest |
| `queries` | ✅ | YouTube search strings |
| `positive` | ✅ if relevance enabled | CLIP prompts describing a good frame |
| `negative` | – | CLIP prompts describing junk frames |

### `download`
| Key | Default | Description |
|---|---|---|
| `workers` | `3` | Parallel download threads (restart to change) |
| `buffer_max` | `6` | Max downloaded-but-unprocessed videos on disk |
| `max_height` | `1080` | Max resolution |
| `max_filesize_mb` | `800` | Skip larger files |
| `min_free_disk_gb` | `10` | Pause downloads below this |
| `rate_limit_kbps` | `null` | Bandwidth cap per download |
| `proxy_env` | `YTDLP_PROXY` | Env var with proxy URL |
| `cookies_file` | `null` | Netscape cookies.txt |
| `delete_video_after` | `true` | Delete video once processed |

### `frames` 🔄
| Key | Default | Description |
|---|---|---|
| `sample_fps` | `1.0` | Output candidate frames per second |
| `oversample` | `4` | Decode this many × more, keep the sharpest of each window |
| `max_frames_per_video` | `300` | Hard cap, spread evenly across the video |
| `resize_max_side` | `1920` | Downscale large frames |
| `jpeg_quality` | `95` | Output JPEG quality |
| `skip_first_s` / `skip_last_s` | `3` / `5` | Skip intros / end screens |

### `quality` 🔄
| Key | Default | Description |
|---|---|---|
| `min_side_px` | `480` | Minimum shorter side |
| `blur_threshold` | `80.0` | Laplacian variance; higher = stricter |
| `min_brightness` / `max_brightness` | `25` / `235` | Mean gray level range |
| `min_contrast_std` | `18` | Rejects flat frames |
| `save_rejects_sample` | `true` | Save examples to `output/_rejects/` |

### `dedup` 🔄
| Key | Default | Description |
|---|---|---|
| `phash_threshold_in_video` | `10` | Hamming distance (0–64) within a video |
| `phash_threshold_global` | `6` | Against all frames ever exported |
| `clip_cosine_threshold` | `0.95` | Semantic duplicate threshold (relevance must be enabled) |

### `relevance`
| Key | Default | Description |
|---|---|---|
| `enabled` | `true` | Needs `requirements-ml.txt` |
| `model` / `pretrained` | `ViT-B-32` / `laion2b_s34b_b79k` | Any OpenCLIP pair (e.g. `ViT-L-14` for higher accuracy) |
| `device` | `auto` | `auto`, `cuda`, `mps`, `cpu` |
| `min_score` 🔄 | `0.55` | Keep threshold (0–1) |
| `batch_size` | `64` | Lower if GPU memory is tight |

### `privacy`
| Key | Default | Description |
|---|---|---|
| `blur_faces` | `false` | Blur detected faces |
| `face_min_size_px` | `24` | Smallest face to detect |
| `cascade_path` | `null` | Custom Haar cascade XML |

### `prelabel`
| Key | Default | Description |
|---|---|---|
| `enabled` | `false` | Generate pre-labels |
| `model` | `yolo11n.pt` | Ultralytics weights (path or name) |
| `conf` | `0.25` | Confidence threshold |
| `classes` | `null` | Class-id filter, e.g. `[8]` for COCO "boat" |
| `device` | `auto` | Inference device |

### `export` 🔄
| Key | Default | Description |
|---|---|---|
| `batch_size` | `500` | Images per batch |
| `max_batch_age_hours` | `6` | Close partial batches after this long |
| `target_frames_per_group` | `null` | Stop searching a group at this count |
| `val_percent` / `test_percent` | `10` / `0` | Split percentages (by video) |
| `contact_sheet` | `true` | Generate thumbnail grid |
| `label_studio.enabled` | `false` | Auto-import each batch |
| `label_studio.url` | `http://localhost:8080` | Label Studio URL |
| `label_studio.token_env` | `LABEL_STUDIO_TOKEN` | Env var with API token |
| `label_studio.project_id` | `1` | Target project |
| `label_studio.image_url_prefix` | `null` | If set, imports JSON tasks **with pre-labels** referencing this URL prefix; if not, uploads image files |

### `storage.s3`
| Key | Default | Description |
|---|---|---|
| `enabled` | `false` | Sync READY batches |
| `bucket` / `prefix` | – / `yt-frames/` | Destination |
| `endpoint_url` | `null` | Set for MinIO / on-prem |
| `region` | `null` | AWS region |

Credentials use the standard `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` env vars or an IAM role.

### `notify` 🔄, `metrics`, `runner` 🔄
| Key | Default | Description |
|---|---|---|
| `notify.webhook_env` | `NOTIFY_WEBHOOK_URL` | Slack/Discord/Google Chat incoming webhook |
| `notify.on_batch_ready` / `on_errors` | `true` | Which events to send |
| `notify.stall_hours` | `3` | Alert if nothing is exported for this long while work is pending |
| `metrics.enabled` / `port` | `true` / `9108` | Prometheus endpoint |
| `runner.max_queue` | `300` | Stop discovering while this many videos are queued |
| `runner.max_attempts` | `4` | Before a video is marked `failed` |
| `runner.retry_base_minutes` | `10` | Backoff base (10 → 30 → 90 min) |
| `runner.idle_sleep_s` | `60` | Sleep when there's nothing to do |

### Environment variables (`.env`)
| Variable | Required | Purpose |
|---|---|---|
| `YOUTUBE_API_KEY` | ✅ | YouTube Data API |
| `NOTIFY_WEBHOOK_URL` | – | Alerts |
| `YTDLP_PROXY` | – | `http://user:pass@host:port` |
| `LABEL_STUDIO_TOKEN` | – | Label Studio API |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | – | S3 / MinIO |
| `YTFP_CONFIG` | – | Alternative config path |

---

## 📦 Output format: what annotators receive

```
output/
├── batches/
│   └── batch_00042/
│       ├── images/dQw4w9WgXcQ_00012000.jpg   # <video_id>_<timestamp in ms>.jpg
│       ├── labels/dQw4w9WgXcQ_00012000.txt   # YOLO pre-labels (if enabled)
│       ├── manifest.csv / manifest.jsonl     # one row per image (columns below)
│       ├── prelabels.jsonl                   # raw pre-label boxes (if enabled)
│       ├── labelstudio_tasks.json            # import-ready tasks (+ predictions)
│       ├── contact_sheet.jpg                 # 10×10 thumbnail grid for quick QA
│       └── READY                             # JSON summary, written LAST
└── _rejects/                                 # sample rejected frames, for tuning
```

> **Rule for consumers:** only pick up a batch folder once it contains `READY`.

### Manifest columns
| Column | Example | Meaning |
|---|---|---|
| `frame_id` | `dQw4w9WgXcQ_00012000` | Unique id = video id + ms timestamp |
| `file` | `images/…jpg` | Path relative to the batch |
| `group` | `ship_at_sea` | Keyword group / target class |
| `split` | `train` | train / val / test (decided per video) |
| `video_id`, `timestamp_s` | `dQw4w9WgXcQ`, `12.0` | Exact source location |
| `source_url` | `https://www.youtube.com/watch?v=…&t=12s` | Opens at the exact second |
| `title`, `channel`, `published_at` | | Provenance |
| `license` | `creativeCommon` | For attribution / compliance |
| `query` | | Which search found it |
| `relevance` | `0.87` | CLIP score (`-1` if disabled) |
| `sharpness` | `412.6` | Laplacian variance |
| `faces_blurred` | `0` | Faces blurred in this image |
| `n_prelabels` | `3` | Pre-label boxes (`null` if disabled) |
| `width`, `height` | `1920`, `1080` | Image size |

---

## 🏷️ Annotator workflow with Label Studio

1. `docker compose --profile labelstudio up -d` → open http://localhost:8080 and create an account and a project.
2. In the project, set up the **labeling interface** (e.g. *Object Detection with Bounding Boxes*) with your classes. If you use pre-labels, the label names must match the model's class names.
3. **Account & Settings → Access Token** → put it in `.env` as `LABEL_STUDIO_TOKEN`; set `export.label_studio.enabled: true` and the `project_id`.
4. Choose an import mode:
   - **Simple:** leave `image_url_prefix: null`. Image files are uploaded on each batch close (no pre-labels).
   - **With pre-labels:** add **Local storage** (path `/label-studio/files`, the mounted `output/`) or S3 storage in the project's *Cloud Storage* settings, then set `image_url_prefix` (e.g. `/data/local-files/?d=batches/`). Tasks are imported **with predictions** already drawn.
5. Annotators open the project; new batches appear automatically.

**CVAT users:** import the batch's `images/` folder; with pre-labels, also import `labels/` in "YOLO 1.1" format.

---

## 📈 Monitoring and alerts

### Prometheus metrics (`:9108/metrics`)
| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `ytfp_queue` | gauge | `status` | Videos per state |
| `ytfp_frames_total` | counter | `outcome` | `exported`, `blur`, `dark`, `dup_video`, `dup_global`, `irrelevant`, `dup_semantic`, … |
| `ytfp_videos_total` | counter | `status` | Videos finished (`done` / `failed`) |
| `ytfp_batches_ready_total` | counter | – | Batches closed |
| `ytfp_search_calls_today` | gauge | – | API budget used |
| `ytfp_stage_seconds_total` | counter | `stage` | Time spent per stage (find bottlenecks) |
| `ytfp_last_heartbeat_ts` | gauge | – | Liveness |

The bundled **Grafana dashboard** (`deploy/grafana/dashboards/ytfp.json`) shows frames per hour, batches, quota, queue, rejection reasons, stage timings and heartbeat.

### Alerts (webhook)
| Event | Trigger |
|---|---|
| ✅ Batch ready | Each closed batch (where it went: disk / S3 / Label Studio) |
| ⚠️ Stall | No frames exported for `notify.stall_hours` while work is pending |
| ⚠️ Error spike | ≥ 20 errors / retries in the last hour (with the latest message) |
| ⚠️ Bad config | `config.yaml` edited into an invalid state (the old config stays active) |
| ⚠️ Thread died | A worker crashed (the process restarts) |

### Logs
- Human-readable on stdout (`docker compose logs -f pipeline`)
- JSON lines in `data/pipeline.jsonl` (rotated, 10 × 20 MB), ready for Loki, ELK or CloudWatch
- Error history in the `events` table, summarised by `stats`

---

## 🛠️ Operations runbook

### CLI
```bash
python -m ytfp.main run                 # run forever
python -m ytfp.main stats               # status report (below)
python -m ytfp.main validate            # check config.yaml
python -m ytfp.main retry-failed        # re-queue all failed videos
python -m ytfp.main test-file x.mp4     # stages 3-8 on a local video
```
`stats` prints videos by state, **why videos were skipped**, frames per group and split, **yield per query** (frames per processed video, the best signal for improving queries), batches, quota used, and the top errors in the last 24 h.

### Common tasks
| Task | How |
|---|---|
| Add keywords / classes | Edit `config.yaml`; picked up within a minute, no restart |
| Change thresholds | Edit `config.yaml` (hot-reload) |
| Change models / workers / storage | Edit, then `docker compose restart pipeline` |
| Upgrade yt-dlp | Automatic on every container start; `docker compose restart pipeline` |
| Pause | `docker compose stop pipeline` (graceful: finishes the current step) |
| Re-run failed videos | `python -m ytfp.main retry-failed` |
| Start fresh | Stop, delete `data/` (state + dedup history) and optionally `output/` |
| Back up | `data/state.db`, `data/clip_embeddings.npy`, `output/` |

### Scaling
- **More throughput:** increase `download.workers` and `buffer_max`; use a stronger GPU; lower `frames.oversample` to 2.
- **More videos per day:** add queries (the default budget of ~100 searches × 50 results is usually plenty), or request a quota extension from Google (requires their compliance audit). **Don't** create multiple projects to get around the quota; that breaks the YouTube API terms.
- **Multiple machines:** run one instance per machine with separate `work_dir`s and **different keyword groups**. A single-instance lock stops two processes from sharing one `work_dir`.

---

## 🎛️ Tuning playbook

Do this in week 1, using the contact sheets, `output/_rejects/`, and feedback from annotators.

| Symptom | Fix |
|---|---|
| Blurry frames get through | Raise `quality.blur_threshold` (80 → 120) |
| Good frames rejected as blurry (night, water, fog) | Lower `blur_threshold`; check `_rejects/blur` |
| Near-identical frames | Raise `dedup.phash_threshold_in_video` (10 → 14); lower `clip_cosine_threshold` (0.95 → 0.92) |
| Frames without the target | Raise `relevance.min_score`; add **negative** prompts describing what you see |
| Too few frames, good ones missing | Lower `relevance.min_score`; add more varied **positive** prompts |
| Many talking heads / text slides | Add negatives: "a person talking to the camera", "a slide with text" |
| Bad videos from some queries | `stats` → yield per query → remove low-yield queries; add `title_blocklist` words |
| One channel dominates | Lower `youtube.max_videos_per_channel` |
| Class imbalance | Set `export.target_frames_per_group` |

**Prompt tips:** write CLIP prompts as captions ("a photo of …", "an aerial photo of …"), use 2–5 positives covering viewpoints and conditions, and add a negative for every recurring junk type.

---

## 🧪 Testing and CI

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -v tests
```

| Test file | Covers |
|---|---|
| `test_config.py` | Defaults merging; invalid configs fail with clear messages |
| `test_db.py` | Retry/backoff state machine; backoff delays; crash recovery |
| `test_discover.py` | Round-robin, pagination, every skip reason, channel cap, quota budget, ISO-8601 durations |
| `test_frames.py` | Quality checks, letterbox crop, black-segment rejection, re-upload dedup, Hamming index |
| `test_export.py` | Stable per-video split, batch rollover, READY marker, YOLO + Label Studio pre-labels, contact sheet |
| `test_pipeline_e2e.py` | **Whole multi-threaded pipeline** (search and download faked): good video done, re-upload deduped, broken file failed, temp files cleaned |

Tests use synthetic FFmpeg-generated videos and need no network, GPU or API key. **GitHub Actions** runs them on Python 3.11 and 3.12 and builds the Docker image on every push and PR.

---

## ❓ Troubleshooting / FAQ

<details>
<summary><b>"Sign in to confirm you're not a bot" / many download failures</b></summary>

YouTube often blocks datacenter and cloud IPs. Options, from simplest: run on an office or home machine; set `YTDLP_PROXY` to a residential proxy; export cookies from a logged-in browser to `download.cookies_file`. Then run `python -m ytfp.main retry-failed`.
</details>

<details>
<summary><b>Everything suddenly fails to download</b></summary>

YouTube changed something and yt-dlp needs an update. `docker compose restart pipeline` (it upgrades on start), or `pip install -U yt-dlp`.
</details>

<details>
<summary><b>"daily search budget used"</b></summary>

Expected: the API quota resets at midnight Pacific Time (13:30 IST in winter, 12:30 IST in summer). The pipeline keeps processing its queue meanwhile. Raise `runner.max_queue` so there's always enough queued work.
</details>

<details>
<summary><b>Very few frames exported per video</b></summary>

Run `stats` and check the log line for each video: it shows how many frames each filter removed (`blur`, `dark`, `dup_video`, `irrelevant`, …). Loosen whichever filter dominates; see the tuning playbook.
</details>

<details>
<summary><b>CUDA out of memory</b></summary>

Lower `relevance.batch_size` (64 → 16), or use `ViT-B-32` instead of a larger model.
</details>

<details>
<summary><b>"face cascade not found"</b></summary>

OpenCV 5 wheels no longer ship Haar cascades. `requirements.txt` pins `opencv-python-headless<5`; or set `privacy.cascade_path` to the XML file.
</details>

<details>
<summary><b>"another pipeline instance is already running"</b></summary>

Two processes are pointed at the same `work_dir`. Stop one, or give each its own `work_dir`.
</details>

<details>
<summary><b>Can I use sources other than YouTube?</b></summary>

Yes. Only `discover.py` (finding videos) and `download.py` (fetching a file) are YouTube-specific. Stages 3–8 work on any video file. Write a discoverer for a stock-footage API (Pexels, Pixabay, Shutterstock…) that inserts rows into `videos`, and a matching downloader.
</details>

---

## ⚖️ Legal and compliance

> **Get written approval from your manager or legal team before running this at scale.**

- YouTube's Terms of Service don't allow downloading videos except through features YouTube provides, and most videos are copyrighted by their creators. Using them to train commercial models carries legal risk.
- The default `video_license: creativeCommon` only takes **Creative Commons (CC-BY)** videos. The license is re-checked per video, and every exported image keeps its source URL, channel and license in the manifest, so attribution and audits are possible. That deals with the copyright side much better, but **not** the download rule.
- For a fully clean source, use licensed footage (stock-video APIs or data vendors). Only stages 1–2 need replacing.
- If datasets may include people, enable `privacy.blur_faces` and follow your organisation's data-protection policy (e.g. India's DPDP Act, GDPR).
- Respect the YouTube API terms: one project, quota increases only through Google's official audit.

---

## 🗺️ Roadmap

- [ ] **Data flywheel:** fine-tune YOLO on annotated batches → better pre-labels and relevance each iteration
- [ ] Active learning: send frames the model is least sure about to annotators first
- [ ] Stock-footage discoverers (Pexels / Pixabay) as licensed alternative sources
- [ ] Postgres backend + multiple processor nodes for horizontal scaling
- [ ] Web dashboard for annotation leads (approve or reject batches, edit prompts)
- [ ] Scene-change-aware sampling (PySceneDetect) as an alternative to fixed-rate sampling

---

<div align="center">
Built by <b>Akash A</b> · Changes are recorded in <a href="CHANGELOG.md">CHANGELOG.md</a>
</div>
