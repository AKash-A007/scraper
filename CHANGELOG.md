# Changelog

## [2.0.0] - 2026-12-06
### Added
- Multi-worker design (discover / N downloaders / processor / watchdog) that communicates only through the SQLite job queue
- Retry with exponential backoff; permanent vs. transient error classification; crash recovery
- Sharpest-frame-per-window sampling (oversampled decode)
- Diversity controls: per-channel cap, title/channel blocklists, per-group frame targets
- Train/val/test split by video (no leakage)
- Optional YOLO pre-labels (YOLO txt + Label Studio predictions)
- Optional face blurring
- S3 / MinIO sync, Label Studio auto-import, Slack/Teams/Discord webhooks
- Prometheus metrics + Grafana dashboard; stall and error-rate alerts
- Config validation with defaults; live hot-reload
- Contact sheets per batch for quick QA
- Unit tests and a multi-threaded end-to-end test; GitHub Actions CI

## [1.0.0] - 2026-12-06
- First version: search → download → sample → quality → pHash dedup → CLIP relevance → batches
