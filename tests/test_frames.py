import numpy as np

from ytfp import config
from ytfp.frames import GlobalHashIndex, crop_letterbox, quality_check, select_frames


def test_quality_rejects_black_and_blur(cfg_path):
    q = config.load(cfg_path)["quality"]
    assert quality_check(np.zeros((720, 1280, 3), np.uint8), q)[1] == "dark"
    flat = np.full((720, 1280, 3), 128, np.uint8)
    assert quality_check(flat, q)[1] == "flat"
    noisy = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    assert quality_check(noisy, q)[0]


def test_letterbox_crop():
    img = np.zeros((720, 1280, 3), np.uint8)
    img[90:630] = 200
    assert crop_letterbox(img).shape[:2] == (540, 1280)


def test_select_dedups_and_drops_black(cfg_path, video):
    c = config.load(cfg_path)
    idx = GlobalHashIndex()
    frames, st = select_frames(video, c, idx)
    assert st.get("dark", 0) >= 4                 # 5s black segment rejected
    assert 0 < len(frames) < st["candidates"]
    ts = [f["t"] for f in frames]
    assert not any(12 <= t < 17 for t in ts)       # nothing from the black part
    # same video again (a "re-upload") -> almost everything is a global duplicate
    idx.add([f["phash"] for f in frames])
    again, st2 = select_frames(video, c, idx)
    assert len(again) <= max(1, len(frames) // 5) and st2.get("dup_global", 0) > 0


def test_popcount_index():
    idx = GlobalHashIndex()
    idx.add([0b1111, 2 ** 63 - 1])
    assert idx.is_dup(0b0111, 1) and not idx.is_dup(0, 3)
