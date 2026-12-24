"""Test portabilitas scripts/demo_one.py (resolusi SIBI_DATA_ROOT)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "demo_one", Path(__file__).resolve().parents[1] / "scripts" / "demo_one.py")
demo_one = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(demo_one)


def test_resolve_sibi_root_requires_env():
    with pytest.raises(SystemExit) as exc:
        demo_one.resolve_sibi_root(None)
    assert "SIBI_DATA_ROOT" in str(exc.value)


def test_resolve_sibi_root_missing_dir(tmp_path):
    with pytest.raises(SystemExit) as exc:
        demo_one.resolve_sibi_root(str(tmp_path / "does_not_exist"))
    assert "bukan direktori" in str(exc.value)


def test_resolve_sibi_root_missing_class_folders(tmp_path):
    (tmp_path / "A").mkdir()
    with pytest.raises(SystemExit) as exc:
        demo_one.resolve_sibi_root(str(tmp_path))
    assert "folder kelas" in str(exc.value)
    assert "B" in str(exc.value)


def test_resolve_sibi_root_accepts_complete_dataset(tmp_path):
    for label in "ABCDEGHIKLMNOPRSTUVWXY":
        (tmp_path / label).mkdir()
    assert demo_one.resolve_sibi_root(str(tmp_path)) == tmp_path