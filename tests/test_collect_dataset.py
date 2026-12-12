"""Tes fungsi murni skrip perekam dataset (tanpa kamera/GUI)."""
import csv
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

SCRIPT_PATH = (Path(__file__).resolve().parents[1]
               / "scripts" / "collect_dataset.py")
_spec = importlib.util.spec_from_file_location("collect_dataset", SCRIPT_PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


def test_sanitize_token():
    assert _mod.sanitize_token("signer_01", "signer_id") == "signer_01"
    assert _mod.sanitize_token(" sibi_custom ", "dataset_name") == "sibi_custom"
    for bad in ("a b", "a/b", "../x", "", "a\nb"):
        with pytest.raises(SystemExit):
            _mod.sanitize_token(bad, "field")


def test_prepare_letter_dirs_creates_24_static_classes(tmp_path):
    dirs = _mod.prepare_letter_dirs(tmp_path, "sibi_custom", "signer_01",
                                    _mod.STATIC_CLASSES)
    assert len(dirs) == 24
    assert dirs["A"] == tmp_path / "sibi_custom" / "signer_01" / "A"
    assert all(directory.is_dir() for directory in dirs.values())
    assert "J" not in dirs and "Z" not in dirs


def test_count_images_and_sample_path(tmp_path):
    letter_dir = tmp_path / "A"
    letter_dir.mkdir()
    assert _mod.count_images(letter_dir) == 0

    first = _mod.sample_path(letter_dir, "A", "signer_01", 0)
    assert first.name == "A_signer_01_0000.png"
    cv2.imwrite(str(first), np.zeros((10, 10), dtype=np.uint8))
    assert _mod.count_images(letter_dir) == 1

    # index 0 sudah terpakai -> geser otomatis
    assert _mod.sample_path(letter_dir, "A", "signer_01", 0).name == \
        "A_signer_01_0001.png"


def test_capture_burst_saves_roi_frames(tmp_path):
    frames = [np.full((48, 48, 3), 100 + i, dtype=np.uint8) for i in range(5)]
    iterator = iter(frames)
    saved = _mod.capture_burst(
        lambda: next(iterator, None), (0, 0, 24, 24), tmp_path, "A",
        "signer_01", start_index=0, count=3, interval_ms=0)

    assert len(saved) == 3
    assert saved[0].name == "A_signer_01_0000.png"
    assert all(path.is_file() for path in saved)
    assert all(cv2.imread(str(path)) is not None for path in saved)


def test_capture_burst_stops_when_frame_missing(tmp_path):
    saved = _mod.capture_burst(lambda: None, (0, 0, 10, 10), tmp_path, "A",
                               "signer_01", start_index=0, count=5,
                               interval_ms=0)
    assert saved == []


def test_consent_log_append_and_update(tmp_path):
    log = tmp_path / "consent_log.csv"
    base = {"session_id": "s1", "start_time": "T0", "end_time": "",
            "dataset_name": "sibi_custom", "signer_id": "signer_01",
            "consent": "yes", "images_captured": 0, "storage_path": "p"}
    _mod.append_consent_row(log, base)
    _mod.append_consent_row(log, {**base, "session_id": "s2"})
    _mod.update_consent_row(log, "s1", {"images_captured": 7,
                                        "end_time": "T1"})

    with log.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert rows[0]["images_captured"] == "7"
    assert rows[0]["end_time"] == "T1"
    assert rows[1]["images_captured"] == "0"


def test_draw_hud_keeps_frame_shape():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = _mod.draw_hud(frame, (170, 90, 470, 390), "A", 12, 100,
                        "signer_01/sibi_custom", burst_progress=(3, 30))
    assert out.shape == frame.shape


def test_write_manifest_covers_signers_and_skips_dynamic_letters(tmp_path):
    root = tmp_path / "sibi_custom"
    for signer in ("signer_01", "signer_02"):
        for letter in ("A", "B", "Z"):
            letter_dir = root / signer / letter
            letter_dir.mkdir(parents=True)
            cv2.imwrite(str(letter_dir / f"{letter}_{signer}_0000.png"),
                        np.zeros((8, 8), dtype=np.uint8))
    (root / "consent_log.csv").write_text("x", encoding="utf-8")

    manifest = _mod.write_manifest(root)
    with manifest.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) == 4
    assert [row["label"] for row in rows] == ["A", "B", "A", "B"]
    assert rows[0]["signer_id"] == "signer_01"
    assert rows[2]["signer_id"] == "signer_02"
    assert rows[0]["path"] == "signer_01/A/A_signer_01_0000.png"
    assert rows[0]["dataset"] == "sibi_custom"
    assert all("Z" != row["label"] for row in rows)

