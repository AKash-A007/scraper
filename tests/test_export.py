import json

import numpy as np

from ytfp import config
from ytfp.db import DB
from ytfp.export import Exporter, split_for


def test_split_is_per_video_and_stable():
    assert split_for("abc", 10, 0) == split_for("abc", 10, 0)
    s = [split_for(f"v{i}", 10, 5) for i in range(2000)]
    assert 0.12 < (s.count("val") + s.count("test")) / 2000 < 0.18


def test_batches_ready_marker_and_prelabels(cfg_path):
    c = config.load(cfg_path)
    c["export"]["batch_size"] = 3
    db = DB(c["paths"]["work_dir"] + ".db")
    ex = Exporter(db, c, model_name="yolo11n.pt")
    img = np.random.default_rng(0).integers(0, 255, (360, 640, 3), dtype=np.uint8)
    frames = [{"t": i, "img": img, "phash": i, "boxes": [{"cls": 8, "name": "boat", "conf": 0.9,
               "cx": .5, "cy": .5, "w": .2, "h": .1}]} for i in range(4)]
    ex.add({"video_id": "vid", "grp": "g", "title": "t", "channel": "c", "license": "creativeCommon", "query": "q"}, frames)
    root = ex.root
    b1 = root / "batch_00001"
    assert (b1 / "READY").exists() and not (root / "batch_00002" / "READY").exists()
    assert (b1 / "labels" / "vid_00000000.txt").read_text().startswith("8 0.5")
    tasks = json.loads((b1 / "labelstudio_tasks.json").read_text())
    assert len(tasks) == 3 and tasks[0]["predictions"][0]["result"][0]["value"]["rectanglelabels"] == ["boat"]
    assert (b1 / "contact_sheet.jpg").exists() and (b1 / "manifest.csv").exists()
    ex.close("batch_00002")
    assert json.loads((root / "batch_00002" / "READY").read_text())["images"] == 1
