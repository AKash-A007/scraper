import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def make_video(path: Path, seed_filter="testsrc2"):
    """12s test pattern + 5s black + 12s mandelbrot zoom (1280x720)."""
    fc = ("[0:v]format=yuv420p[a];[1:v]format=yuv420p[b];[2:v]trim=duration=12,setpts=PTS-STARTPTS,format=yuv420p[c];"
          "[a][b][c]concat=n=3[v]")
    subprocess.run(["ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", f"{seed_filter}=s=1280x720:r=25:d=12",
                    "-f", "lavfi", "-i", "color=black:s=1280x720:r=25:d=5",
                    "-f", "lavfi", "-i", "mandelbrot=s=1280x720:r=25",
                    "-filter_complex", fc, "-map", "[v]", str(path)], check=True)
    return path


@pytest.fixture(scope="session")
def video(tmp_path_factory):
    return make_video(tmp_path_factory.mktemp("vid") / "vidA.mp4")


@pytest.fixture
def cfg_path(tmp_path):
    c = yaml.safe_load((ROOT / "config.yaml").read_text())
    c["paths"] = {"work_dir": str(tmp_path / "data"), "output_dir": str(tmp_path / "out")}
    c["relevance"]["enabled"] = False
    c["metrics"]["enabled"] = False
    c["export"]["batch_size"] = 15
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(c))
    return p
