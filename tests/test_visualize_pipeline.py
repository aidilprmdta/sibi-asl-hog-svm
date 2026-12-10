"""Tes fungsi skrip visualisasi pipeline."""
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

SCRIPT_PATH = (Path(__file__).resolve().parents[1]
               / "scripts" / "visualize_pipeline.py")
_spec = importlib.util.spec_from_file_location("visualize_pipeline",
                                               SCRIPT_PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


def _write_image(path, size=48):
    image = np.full((size, size, 3), 200, dtype=np.uint8)
    image[10:30, 10:30] = (140, 180, 230)  # BGR warna kulit
    cv2.imwrite(str(path), image)


def test_pick_samples_one_per_letter_and_skip_missing():
    df = pd.DataFrame({"filepath": ["a1", "a2", "b1", "c1"],
                       "label": ["A", "A", "B", "C"]})
    rng = np.random.default_rng(0)
    samples = _mod.pick_samples(df, ["A", "B", "C", "R"], rng)
    assert sorted(samples) == ["A", "B", "C"]
    assert samples["A"]["label"] == "A"


def test_stage_images_four_stages(tmp_path):
    from utils import load_config

    image_path = tmp_path / "A_0.png"
    _write_image(image_path)
    config = load_config("configs/config.yaml")
    rgb, masked, gray, hog_image = _mod.stage_images(image_path, config, 64)

    assert rgb.shape == (64, 64, 3)
    assert masked.shape == (64, 64, 3)
    assert not np.array_equal(rgb, masked)  # area kulit ikut termask
    pipeline_size = tuple(config["preprocessing"]["img_size"])
    assert gray.shape == pipeline_size  # tahap 3 = keluaran pipeline
    assert gray.dtype == np.float32
    assert gray.min() >= 0.0 and gray.max() <= 1.0
    assert hog_image.shape == pipeline_size


def test_build_figure_one_row_per_letter():
    stages = {letter: (np.zeros((64, 64, 3), np.uint8),
                       np.zeros((64, 64, 3), np.uint8),
                       np.zeros((64, 64), np.float32),
                       np.zeros((64, 64), np.float32))
              for letter in ("A", "B")}
    fig = _mod.build_figure(stages)
    assert len(fig.axes) == 8  # 2 huruf x 4 tahap


def test_main_writes_figure(tmp_path, monkeypatch):
    from utils import load_config  # noqa: F401  (config dipakai main)

    images_dir = tmp_path / "imgs"
    images_dir.mkdir()
    _write_image(images_dir / "A_0.png")
    _write_image(images_dir / "B_0.png")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("path,label\nimgs/A_0.png,A\nimgs/B_0.png,B\n",
                        encoding="utf-8")
    output = tmp_path / "figures" / "pipeline.png"

    monkeypatch.setattr(sys, "argv", [
        "visualize_pipeline.py", "--manifest", str(manifest),
        "--letters", "A,B", "--output", str(output)])
    _mod.main()

    assert output.is_file()
    assert output.stat().st_size > 5000
