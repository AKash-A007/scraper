from ytfp import config, discover
from ytfp.db import DB


def fake_api(calls):
    def _get(path, params):
        calls.append((path, params.get("q"), params.get("pageToken")))
        if path == "search":
            n = int(params.get("pageToken") or 0)
            items = [{"id": {"videoId": f"{params['q'][:4]}_{n}_{i}"}} for i in range(4)]
            return {"items": items, **({"nextPageToken": str(n + 1)} if n < 1 else {})}
        out = []
        for vid in params["id"].split(","):
            i = int(vid[-1])
            out.append({"id": vid, "snippet": {
                "title": "Top 10 boats compilation" if i == 3 else "raw drone footage",
                "channelTitle": "c", "channelId": "same" if i == 2 else f"ch_{vid}",
                "publishedAt": "2026-01-01T00:00:00Z", "liveBroadcastContent": "none"},
                "contentDetails": {"duration": "PT2H" if i == 1 else "PT3M"},
                "status": {"license": "creativeCommon"}})
        return {"items": out}
    return _get


def test_round_robin_pagination_filters(cfg_path, monkeypatch):
    monkeypatch.setenv("YOUTUBE_API_KEY", "x")
    c = config.load(cfg_path)
    c["youtube"]["max_videos_per_channel"] = 2
    db = DB(c["paths"]["work_dir"] + ".db")
    calls = []
    monkeypatch.setattr(discover, "_get", fake_api(calls))
    results = [discover.discover_once(db, c) for _ in range(8)]
    searches = [x for x in calls if x[0] == "search"]
    assert len(searches) == 6                       # 3 queries x 2 pages, then all exhausted
    assert [s[2] for s in searches[:3]] == [None, None, None]   # round robin before page 2
    reasons = dict(db.q("SELECT skip_reason, COUNT(*) FROM videos WHERE status='skipped' GROUP BY skip_reason"))
    assert reasons["duration"] == 6 and reasons["title_blocklist"] == 6 and reasons["channel_cap"] == 4
    assert db.search_calls_today() == 6 and results[-1] == 0


def test_budget_respected(cfg_path, monkeypatch):
    monkeypatch.setenv("YOUTUBE_API_KEY", "x")
    c = config.load(cfg_path)
    c["youtube"]["max_search_calls_per_day"] = 2
    db = DB(c["paths"]["work_dir"] + ".db")
    monkeypatch.setattr(discover, "_get", fake_api([]))
    assert discover.discover_once(db, c) >= 0 and discover.discover_once(db, c) >= 0
    assert discover.discover_once(db, c) == -1


def test_iso_duration():
    assert discover.iso_duration_to_s("PT1H2M3S") == 3723 and discover.iso_duration_to_s("P1DT1S") == 86401
