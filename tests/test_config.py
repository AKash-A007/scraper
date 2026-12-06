import pytest
import yaml

from ytfp import config


def test_defaults_merge(cfg_path):
    c = config.load(cfg_path)
    assert c["frames"]["oversample"] == 4 and c["runner"]["max_attempts"] == 4


def test_bad_config_fails_fast(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"keyword_groups": [{"name": "x"}], "dedup": {"phash_threshold_global": 99},
                                 "youtube": {"video_license": "free"}}))
    with pytest.raises(config.ConfigError) as e:
        config.load(p)
    msg = str(e.value)
    assert "queries" in msg and "phash_threshold_global" in msg and "video_license" in msg
