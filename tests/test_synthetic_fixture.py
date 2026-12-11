import cv2
import numpy as np
import pytest
from sklearn.metrics import precision_recall_fscore_support

from sibi_hogsvm.data.manifest import ManifestError, read_manifest
from sibi_hogsvm.evaluate import classification_metrics


def test_synthetic_dataset_has_576_images(synthetic_dataset):
    rows = read_manifest(synthetic_dataset / "manifest_valid.csv")
    assert len(rows) == 576
    assert len({row["label"] for row in rows}) == 24
    assert {row["signer_id"] for row in rows} == {
        "signer_0",
        "signer_1",
        "signer_2",
    }
    for signer_id in ("signer_0", "signer_1", "signer_2"):
        assert sum(row["signer_id"] == signer_id for row in rows) == 192
    image = cv2.imread(rows[0]["path"], cv2.IMREAD_UNCHANGED)
    assert image.shape == (64, 64)
    assert image.dtype == np.uint8


def test_signer_bias_shifts_brightness(synthetic_dataset):
    medians = {}
    for signer_id in ("signer_0", "signer_1", "signer_2"):
        paths = sorted((synthetic_dataset / signer_id).glob("*.png"))[:8]
        images = [cv2.imread(str(path), cv2.IMREAD_UNCHANGED) for path in paths]
        medians[signer_id] = float(np.mean([np.median(img) for img in images]))
    assert medians["signer_1"] - medians["signer_0"] == pytest.approx(20, abs=1)
    assert medians["signer_2"] - medians["signer_0"] == pytest.approx(-20, abs=1)


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("manifest_bad_label.csv", "label tidak valid"),
        ("manifest_duplicate.csv", "path duplikat"),
        ("manifest_missing_file.csv", "file tidak ditemukan"),
    ],
)
def test_negative_manifests_are_rejected(synthetic_dataset, name, message):
    with pytest.raises(ManifestError, match=message):
        read_manifest(synthetic_dataset / name)


def test_golden_metrics_match_classification_metrics(golden_metrics):
    labels = golden_metrics["labels"]
    expected = golden_metrics["expected"]
    metrics = classification_metrics(
        np.asarray(golden_metrics["y_true"]),
        np.asarray(golden_metrics["y_pred"]),
        labels=labels,
    )
    assert metrics["accuracy"] == pytest.approx(expected["accuracy"])
    assert metrics["macro_precision"] == pytest.approx(
        expected["macro_precision"]
    )
    assert metrics["macro_recall"] == pytest.approx(expected["macro_recall"])
    assert metrics["macro_f1"] == pytest.approx(expected["macro_f1"])
    assert metrics["confusion_matrix"] == expected["confusion_matrix"]

    precision, recall, f1, _ = precision_recall_fscore_support(
        golden_metrics["y_true"],
        golden_metrics["y_pred"],
        labels=labels,
        average=None,
        zero_division=0,
    )
    for index, label in enumerate(labels):
        per_class = expected["per_class"][label]
        assert precision[index] == pytest.approx(per_class["precision"])
        assert recall[index] == pytest.approx(per_class["recall"])
        assert f1[index] == pytest.approx(per_class["f1"])


def test_edge_case_images(fixture_images):
    def read(name):
        return cv2.imread(str(fixture_images / name), cv2.IMREAD_UNCHANGED)

    assert read("ok_L.png") is not None
    assert read("ok_L.jpg") is not None
    assert read("gray.png").shape == (64, 64)
    assert read("rgba.png").shape == (64, 64, 4)
    assert read("nonsquare_100x200.png").shape == (100, 200)
    assert read("tiny_8x8.png").shape == (8, 8)
    assert read("blank_white.png").min() == 255
    assert read("corrupt.png") is None
    assert (fixture_images / "not_image.txt").read_bytes().startswith(
        b"ini bukan"
    )
    assert (fixture_images / "anim.gif").read_bytes()[:6] in {
        b"GIF89a",
        b"GIF87a",
    }
def test_client_fixture_predicts_with_synthetic_model(client, fixture_images):
    body = (fixture_images / "ok_L.png").read_bytes()
    response = client.post(
        "/v1/predict",
        files={"file": ("ok_L.png", body, "image/png")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["prediction"] == payload["top_k"][0]
    assert len(payload["top_k"]) == 3


def test_mock_tts_captures_speech(mock_tts):
    import pyttsx3

    engine = pyttsx3.init()
    engine.say("halo")
    engine.runAndWait()
    assert mock_tts.spoken == ["halo"]


