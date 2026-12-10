import pandas as pd

import preprocessing.dataset_loader as loader
from preprocessing.dataset_loader import (
    load_dataset,
    load_datasets,
    save_metadata,
    validate_metadata,
)


def _make_tree(root):
    (root / "A").mkdir(parents=True)
    (root / "A" / "img1.png").write_bytes(b"fake")
    (root / "A" / "img2.png").write_bytes(b"fake")
    (root / "b").mkdir(parents=True)  # huruf kecil tetap dikenali sebagai B
    (root / "b" / "img3.png").write_bytes(b"fake")
    (root / "J").mkdir(parents=True)  # kelas dinamis, harus diabaikan
    (root / "J" / "img4.png").write_bytes(b"fake")
    (root / "D").mkdir(parents=True)
    (root / "D" / "signer1_007.png").write_bytes(b"fake")  # penutur dari nama file
    (root / "C" / "signer0").mkdir(parents=True)  # penutur dari nama folder
    (root / "C" / "signer0" / "img5.png").write_bytes(b"fake")
    (root / "notes.txt").write_text("bukan gambar")


def test_load_dataset_filters_and_normalizes(tmp_path):
    _make_tree(tmp_path)
    df = load_dataset(tmp_path, "sibi")

    assert list(df.columns) == [
        "filepath", "label", "label_idx", "dataset_source", "signer_id",
    ]
    assert len(df) == 5
    assert set(df["label"]) <= set(loader.STATIC_CLASSES)
    assert "J" not in set(df["label"]) and "Z" not in set(df["label"])
    assert set(df["dataset_source"]) == {"sibi"}

    row_b = df[df["label"] == "B"].iloc[0]
    assert row_b["label_idx"] == 1
    row_d = df[df["label"] == "D"].iloc[0]
    assert row_d["signer_id"] == "signer_1"
    row_c = df[df["label"] == "C"].iloc[0]
    assert row_c["signer_id"] == "signer_0"
    assert df[df["label"] == "A"].iloc[0]["signer_id"] == "unknown"


def test_load_dataset_missing_root_raises(tmp_path):
    import pytest

    with pytest.raises(NotADirectoryError):
        load_dataset(tmp_path / "tidak_ada", "sibi")


def test_load_dataset_reads_label_from_filename_prefix(tmp_path):
    (tmp_path / "signer_0").mkdir()
    (tmp_path / "signer_0" / "Y_007.png").write_bytes(b"fake")
    df = load_dataset(tmp_path, "surya")

    assert df["label"].tolist() == ["Y"]
    assert df["label_idx"].tolist() == [23]
    assert df["signer_id"].tolist() == ["signer_0"]


def test_load_datasets_combines_sources(tmp_path):
    for name in ("sibi", "asl"):
        (tmp_path / name / "A").mkdir(parents=True)
        (tmp_path / name / "A" / "img.png").write_bytes(b"fake")
    df = load_datasets({"sibi": tmp_path / "sibi", "asl": tmp_path / "asl"})

    assert set(df["dataset_source"]) == {"sibi", "asl"}
    assert len(df) == 2


def test_validate_and_save_metadata(tmp_path, monkeypatch):
    _make_tree(tmp_path)
    df = load_dataset(tmp_path, "sibi")
    monkeypatch.setattr(loader, "_image_ok",
                        lambda filepath: "img2" not in filepath)

    summary = validate_metadata(df, check_corrupt=True)

    assert summary["total"] == 5
    assert summary["per_class"]["A"] == 2
    assert "J" not in summary["per_class"]
    assert sum(summary["per_class"].values()) == 5
    assert summary["per_signer"]["unknown"] == 3
    assert summary["per_signer"]["signer_0"] == 1
    assert len(summary["corrupt_files"]) == 1

    out = tmp_path / "processed" / "metadata.csv"
    assert save_metadata(df, out) == out
    saved = pd.read_csv(out)
    assert list(saved.columns) == loader.METADATA_COLUMNS
    assert len(saved) == 5
    assert set(saved["label"]) == set(df["label"])
