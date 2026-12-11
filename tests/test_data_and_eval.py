"""Skenario S-01..S-04: pembacaan dan validasi manifest CSV."""
import cv2
import numpy as np
import pandas as pd
import pytest

from sibi_hogsvm.data.manifest import ManifestError, read_manifest
from sibi_hogsvm.data.splits import (
    assert_no_leakage,
    cross_dataset_split,
    loso_splits,
    random_stratified_split,
)
from sibi_hogsvm.data.validate import main as validate_main
from sibi_hogsvm.data.validate import validate_manifest

HEADER = "path,label,signer_id,dataset\n"


def _image(tmp_path, name="ok.png"):
    path = tmp_path / name
    cv2.imwrite(str(path), np.full((8, 8), 128, dtype=np.uint8))
    return path


def _manifest(tmp_path, *rows, name="manifest.csv"):
    path = tmp_path / name
    path.write_text(
        HEADER + "".join(f"{row}\n" for row in rows), encoding="utf-8"
    )
    return path


# S-01: manifest valid diterima dan kolom/nilai wajib ditegakkan.
def test_s01_valid_synthetic_manifest_is_accepted(synthetic_dataset):
    summary = validate_manifest(synthetic_dataset / "manifest_valid.csv")
    assert summary == {"images": 576, "labels": 24, "signers": 3}
    rows = read_manifest(synthetic_dataset / "manifest_valid.csv")
    assert all(row["path"] and row["label"] for row in rows)


def test_s01_required_columns_are_enforced(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "path,label,signer_id\nok.png,A,signer_0\n", encoding="utf-8"
    )
    with pytest.raises(
        ManifestError, match="Kolom manifest wajib hilang: dataset"
    ):
        read_manifest(manifest)


def test_s01_empty_path_and_label_are_rejected(tmp_path):
    _image(tmp_path)
    empty_path = _manifest(tmp_path, ",A,signer_0,synthetic", name="a.csv")
    with pytest.raises(ManifestError, match="Baris 2: path kosong"):
        read_manifest(empty_path)

    empty_label = _manifest(tmp_path, "ok.png,,signer_0,synthetic", name="b.csv")
    with pytest.raises(ManifestError, match="Baris 2: label kosong"):
        read_manifest(empty_label)


# S-02: label J, Z, dan label di luar 24 kelas ditolak dengan baris + nama.
@pytest.mark.parametrize("label", ["J", "Z", "1", "AA"])
def test_s02_forbidden_label_reports_line_and_label(tmp_path, label):
    _image(tmp_path, "ok.png")
    _image(tmp_path, "bad.png")
    manifest = _manifest(
        tmp_path,
        "ok.png,A,signer_0,synthetic",
        f"bad.png,{label},signer_0,synthetic",
    )
    with pytest.raises(ManifestError) as excinfo:
        read_manifest(manifest)
    message = str(excinfo.value)
    assert "Baris 3" in message
    assert f"label tidak valid: {label}" in message


# S-03: path ganda ditolak dan path yang terduplikasi disebutkan.
def test_s03_duplicate_path_is_reported(tmp_path):
    _image(tmp_path)
    manifest = _manifest(
        tmp_path,
        "ok.png,A,signer_0,synthetic",
        "ok.png,B,signer_0,synthetic",
    )
    with pytest.raises(
        ManifestError, match=r"Baris 3: path duplikat: ok\.png"
    ):
        read_manifest(manifest)


# S-04: file gambar yang tidak ada di disk menghentikan proses.
def test_s04_missing_file_is_reported(tmp_path):
    manifest = _manifest(tmp_path, "hilang.png,A,signer_0,synthetic")
    with pytest.raises(
        ManifestError, match=r"Baris 2: file tidak ditemukan: hilang\.png"
    ):
        read_manifest(manifest)


def test_validate_main_reports_summary_and_errors(synthetic_dataset, capsys):
    valid = synthetic_dataset / "manifest_valid.csv"
    assert validate_main([str(valid)]) == 0
    out = capsys.readouterr().out
    assert "Valid: 576 gambar" in out
    assert "Kelas: 24" in out
    assert "Penutur: 3" in out

    invalid = synthetic_dataset / "manifest_bad_label.csv"
    assert validate_main([str(invalid)]) == 2
    assert "ERROR: Baris 2: label tidak valid: J" in capsys.readouterr().err

    assert validate_main([]) == 2


def _frame(signers=("signer_0", "signer_1"), dataset="synthetic"):
    rows = []
    for signer in signers:
        for label in ("A", "B", "C"):
            for sample in range(4):
                rows.append({
                    "path": f"{dataset}/{signer}/{label}_{sample}.png",
                    "label": label,
                    "signer_id": signer,
                    "dataset": dataset,
                })
    return pd.DataFrame(rows)


# S-05: pembagian acak terstratifikasi menjaga proporsi label.
def test_s05_random_stratified_split_keeps_label_ratio():
    df = _frame()
    train, test = random_stratified_split(df, test_size=0.25, seed=42)
    assert len(train) == 18
    assert len(test) == 6
    for label in ("A", "B", "C"):
        assert (train["label"] == label).sum() == 6
        assert (test["label"] == label).sum() == 2
    assert set(train["path"]).isdisjoint(test["path"])

    again_train, again_test = random_stratified_split(
        df, test_size=0.25, seed=42
    )
    assert list(again_test["path"]) == list(test["path"])
    assert list(again_train["path"]) == list(train["path"])


# S-06: LOSO meninggalkan tepat satu penutur di sisi uji.
def test_s06_loso_splits_leave_one_signer_out():
    df = _frame(signers=("signer_0", "signer_1", "signer_2"))
    folds = list(loso_splits(df))
    assert len(folds) == 3
    seen = set()
    for train, test in folds:
        assert test["signer_id"].nunique() == 1
        signer = test["signer_id"].iloc[0]
        assert signer not in set(train["signer_id"])
        assert len(train) + len(test) == len(df)
        assert_no_leakage(train, test)
        seen.add(signer)
    assert seen == {"signer_0", "signer_1", "signer_2"}


def test_s06_loso_rejects_unknown_and_single_signer():
    unknown = _frame().assign(signer_id="unknown")
    with pytest.raises(ValueError, match="unknown"):
        list(loso_splits(unknown))

    single = _frame().assign(signer_id="signer_0")
    with pytest.raises(ValueError, match="2 signer_id"):
        list(loso_splits(single))


# S-07: latih penuh pada dataset A, uji penuh pada dataset B.
def test_s07_cross_dataset_split_separates_datasets():
    df = pd.concat(
        [_frame(dataset="asl"), _frame(dataset="sibi")], ignore_index=True
    )
    train, test = cross_dataset_split(
        df, train_dataset="asl", test_dataset="sibi"
    )
    assert set(train["dataset"]) == {"asl"}
    assert set(test["dataset"]) == {"sibi"}
    assert len(train) == len(test) == 24
    assert_no_leakage(train, test, strict_signer=False)

    with pytest.raises(ValueError, match="kosong"):
        cross_dataset_split(df, train_dataset="asl", test_dataset="tidak_ada")


# S-08: deteksi path ganda dan (opsional) signer ganda.
def test_s08_assert_no_leakage_detects_path_and_signer_overlap():
    train = _frame(signers=("signer_0",))
    test = _frame(signers=("signer_1",))
    assert_no_leakage(train, test)

    duplicated_path = test.copy()
    duplicated_path.loc[0, "path"] = train.loc[0, "path"]
    with pytest.raises(ValueError, match="path"):
        assert_no_leakage(train, duplicated_path)

    same_signer = train.copy()
    same_signer["path"] = same_signer["path"] + ".copy"
    with pytest.raises(ValueError, match="signer"):
        assert_no_leakage(train, same_signer)
    assert_no_leakage(train, same_signer, strict_signer=False)
