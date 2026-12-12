"""Utilitas demo webcam OpenCV lokal (ROI, progress bar, overlay)."""
import importlib.util
import os
from pathlib import Path

import numpy as np

SCRIPT = (Path(__file__).resolve().parents[1]
          / "scripts" / "webcam_tts_demo.py")


def _module():
    spec = importlib.util.spec_from_file_location("webcam_tts_demo", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_roi_box_is_centered_square():
    module = _module()
    left, top, right, bottom = module.roi_box(640, 480, 0.7)
    side = int(480 * 0.7)
    assert (right - left, bottom - top) == (side, side)
    assert left == (640 - side) // 2
    assert top == (480 - side) // 2


def test_progress_width_clamps_to_roi():
    module = _module()
    assert module.progress_width(0, 200, 0.0) == 0
    assert module.progress_width(0, 200, 0.5) == 100
    assert module.progress_width(0, 200, 1.0) == 200
    assert module.progress_width(0, 200, 1.7) == 200
    assert module.progress_width(0, 200, -1) == 0


def test_overlay_draws_roi_topk_and_status():
    module = _module()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    box = module.roi_box(320, 240)
    drawn = module.draw_overlay(
        frame, box, [("A", 0.9), ("B", 0.06), ("C", 0.04)],
        0.5, module.MODE_WORD, False, "HALO", 24.0,
    )
    assert drawn.shape == (240, 320, 3)
    assert np.count_nonzero(drawn) > 0


def test_overlay_shows_waiting_message_without_hand():
    module = _module()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    drawn = module.draw_overlay(frame, None, [], 0.0, module.MODE_WORD,
                                False, "", 30.0)
    assert drawn.shape == (240, 320, 3)
    assert np.count_nonzero(drawn) > 0


def test_resolve_model_prefers_explicit_then_newest(tmp_path, monkeypatch):
    module = _module()
    newest = tmp_path / "artifacts/models/hogsvm-b/model.joblib"
    newest.parent.mkdir(parents=True)
    newest.write_bytes(b"joblib")
    older = tmp_path / "artifacts/models/hogsvm-a/model.joblib"
    older.parent.mkdir(parents=True)
    older.write_bytes(b"joblib")
    os.utime(older, (1, 1))
    monkeypatch.chdir(tmp_path)

    chosen = module.resolve_model("artifacts/models/hogsvm-b")
    assert chosen == Path("artifacts/models/hogsvm-b/model.joblib")
    fallback = module.resolve_model("artifacts/models/tidak_ada")
    assert fallback == Path("artifacts/models/hogsvm-b/model.joblib")
    monkeypatch.chdir(tmp_path / "artifacts")
    assert module.resolve_model(str(tmp_path / "artifacts2")) is None
