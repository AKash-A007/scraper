"""Stage 1 - DISCOVER: find new relevant videos via the official YouTube Data API v3.

- round-robin across all queries (least-recently-run first) so every keyword gets coverage
- paginates each query, then after `refresh_hours` re-searches only for NEW uploads (publishedAfter)
- tracks the daily search.list budget in the DB (resets at midnight Pacific)
- filters at metadata level (cheap) before anything is downloaded:
  license, duration, live streams, title/channel blocklists, per-channel cap, per-group target
"""
import logging
import os
import re
import time
from datetime import datetime, timezone

import requests

log = logging.getLogger("discover")
API = "https://www.googleapis.com/youtube/v3"
PERMANENT_HTTP = {400, 401, 404}


class QuotaExceeded(Exception):
    pass


def iso_duration_to_s(d: str) -> int:
    m = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", d or "")
    if not m:
        return 0
    dd, h, mi, s = (int(x) if x else 0 for x in m.groups())
    return dd * 86400 + h * 3600 + mi * 60 + s


def _get(path, params, retries=5):
    last = None
    for i in range(retries):
        try:
            r = requests.get(f"{API}/{path}", params=params, timeout=30)
        except requests.RequestException as e:  # network blip
            last = e
            time.sleep(min(2 ** i * 5, 120))
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 403 and ("quota" in r.text.lower() or "rateLimitExceeded" in r.text):
            raise QuotaExceeded(r.text[:300])
        if r.status_code in PERMANENT_HTTP or r.status_code == 403:
            raise RuntimeError(f"YouTube API {r.status_code}: {r.text[:300]}")
        last = RuntimeError(f"YouTube API {r.status_code}")
        time.sleep(min(2 ** i * 5, 120))
    raise RuntimeError(f"YouTube API retries exhausted: {last}")


def _group_full(db, cfg, grp):
    target = cfg["export"].get("target_frames_per_group")
    if not target:
        return False
    return (db.scalar("SELECT COUNT(*) FROM frames WHERE grp=?", (grp,)) or 0) >= target


def pick_next_query(db, cfg):
    now = time.time()
    refresh = cfg["youtube"]["refresh_hours"] * 3600
    cands = []
    for g in cfg["keyword_groups"]:
        if _group_full(db, cfg, g["name"]):
            continue
        for q in g["queries"]:
            st = db.one("SELECT * FROM query_state WHERE query=?", (q,))
            if st is None:
                cands.append((0, q, g["name"], None))
            elif st["exhausted_at"] is None or now - st["exhausted_at"] > refresh:
                cands.append((st["last_run"] or 0, q, g["name"], st))
    if not cands:
        return None
    cands.sort(key=lambda c: c[0])
    return cands[0]


def _skip_reason(v, dur, lic, cfg, db, batch_channel_counts):
    yt = cfg["youtube"]
    title = v["snippet"]["title"].lower()
    ch_id = v["snippet"].get("channelId", "")
    if v["snippet"].get("liveBroadcastContent", "none") != "none":
        return "live"
    if not yt["min_duration_s"] <= dur <= yt["max_duration_s"]:
        return "duration"
    if yt["video_license"] == "creativeCommon" and lic != "creativeCommon":
        return "license"  # double-check: never trust the search filter alone
    if any(w.lower() in title for w in yt["title_blocklist"]):
        return "title_blocklist"
    if ch_id in yt["channel_blocklist"] or v["snippet"]["channelTitle"] in yt["channel_blocklist"]:
        return "channel_blocklist"
    used = (db.scalar("SELECT COUNT(*) FROM videos WHERE channel_id=? AND status!='skipped'", (ch_id,)) or 0) \
        + batch_channel_counts.get(ch_id, 0)
    if used >= yt["max_videos_per_channel"]:
        return "channel_cap"  # dataset diversity: one channel can't dominate
    return None


def discover_once(db, cfg) -> int:
    """One search.list call + one videos.list call. Returns #videos queued, or -1 if out of daily budget."""
    yt = cfg["youtube"]
    key = os.environ.get(yt["api_key_env"])
    if not key:
        raise RuntimeError(f"environment variable {yt['api_key_env']} is not set")
    if db.search_calls_today() >= yt["max_search_calls_per_day"]:
        return -1
    pick = pick_next_query(db, cfg)
    if pick is None:
        return 0
    _, query, grp, st = pick
    now = time.time()

    refreshing = bool(st and st["exhausted_at"] is not None)
    page_token = None if (st is None or refreshing) else st["page_token"]
    published_after = st["published_after"] if st else None
    if refreshing:
        published_after = datetime.fromtimestamp(st["exhausted_at"], timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    params = {
        "part": "snippet", "type": "video", "q": query, "key": key,
        "maxResults": yt["results_per_search"], "videoLicense": yt["video_license"],
        "videoDefinition": yt["video_definition"], "safeSearch": yt["safe_search"],
        "order": "date" if published_after else "relevance",
    }
    for k, ck in (("relevanceLanguage", "relevance_language"), ("regionCode", "region_code")):
        if yt.get(ck):
            params[k] = yt[ck]
    if page_token:
        params["pageToken"] = page_token
    if published_after:
        params["publishedAfter"] = published_after

    data = _get("search", params)
    db.add_quota(search_calls=1)
    ids = [it["id"]["videoId"] for it in data.get("items", []) if it.get("id", {}).get("videoId")]
    nxt = data.get("nextPageToken")
    db.x("""INSERT INTO query_state(query, grp, page_token, exhausted_at, published_after, last_run, total_results)
            VALUES(?,?,?,?,?,?,?)
            ON CONFLICT(query) DO UPDATE SET grp=excluded.grp, page_token=excluded.page_token,
              exhausted_at=excluded.exhausted_at, published_after=excluded.published_after,
              last_run=excluded.last_run, total_results=query_state.total_results+excluded.total_results""",
         (query, grp, nxt, None if nxt else now, published_after, now, len(ids)))

    new_ids = [i for i in ids if not db.one("SELECT 1 FROM videos WHERE video_id=?", (i,))]
    if not new_ids:
        log.info("query=%r results=%d new=0", query, len(ids))
        return 0
    det = _get("videos", {"part": "snippet,contentDetails,status", "id": ",".join(new_ids), "key": key})
    db.add_quota(units=1)

    queued, ch_counts = 0, {}
    for v in det.get("items", []):
        dur = iso_duration_to_s(v["contentDetails"].get("duration"))
        lic = v.get("status", {}).get("license", "youtube")
        why = _skip_reason(v, dur, lic, cfg, db, ch_counts)
        sn = v["snippet"]
        db.x("""INSERT OR IGNORE INTO videos(video_id, grp, query, title, channel, channel_id, duration_s, license,
                published_at, status, skip_reason, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
             (v["id"], grp, query, sn["title"], sn["channelTitle"], sn.get("channelId", ""), dur, lic,
              sn["publishedAt"], "skipped" if why else "queued", why, now, now))
        if not why:
            queued += 1
            ch_counts[sn.get("channelId", "")] = ch_counts.get(sn.get("channelId", ""), 0) + 1
    log.info("query=%r results=%d new=%d queued=%d", query, len(ids), len(new_ids), queued)
    return queued
