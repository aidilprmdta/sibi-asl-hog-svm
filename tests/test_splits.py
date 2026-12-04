import numpy as np
import pytest
import cv2

from sibi_hogsvm.data.splits import check_leakage, loso_splits
from sibi_hogsvm.data.manifest import ManifestError, read_manifest
from sibi_hogsvm.evaluate import classification_metrics


def test_loso_splits_disjoint_groups():
    y = np.array([0, 0, 1, 1, 2, 2])
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    seen = set()
    for tr, te in loso_splits(y, groups):
        assert set(groups[tr]).isdisjoint(groups[te])
        seen.add(groups[te][0])
    assert seen == {"a", "b", "c"}


def test_loso_requires_groups():
    with pytest.raises(ValueError):
        list(loso_splits(np.array([0, 1]), None))


def test_check_leakage_raises_on_overlap():
    with pytest.raises(ValueError):
        check_leakage(["a.jpg"], ["a.jpg"])


def test_check_leakage_ok_when_disjoint():
    check_leakage(["a.jpg"], ["b.jpg"])


def test_manifest_valid_and_metrics():
    y_true = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    y_pred = np.array([0, 0, 1, 1, 1, 2, 2, 0, 2])
    metrics = classification_metrics(y_true, y_pred)
    assert abs(metrics["accuracy"] - 0.777778) < 1e-5
    assert abs(metrics["macro_f1"] - 0.774603) < 1e-5
    assert metrics["confusion_matrix"] == [[2, 1, 0],
                                           [0, 2, 0],
                                           [1, 0, 3]]


def test_manifest_rejects_invalid_label(tmp_path):
    image_path = tmp_path / "a.png"
    cv2.imwrite(str(image_path), np.full((8, 8, 3), 200,
                                         dtype=np.uint8))
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "path,label,signer_id,dataset\n"
        "a.png,J,signer_1,synthetic\n",
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match="label tidak valid"):
        read_manifest(manifest)
