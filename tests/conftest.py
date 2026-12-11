"""Fixture pytest global sesuai Scenario Fixtures v0.3."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.svm import SVC

from sibi_hogsvm.api.main import create_app
from sibi_hogsvm.config import Config
from sibi_hogsvm.data.manifest import read_manifest
from sibi_hogsvm.features import extract_hog
from sibi_hogsvm.inference import Predictor
from sibi_hogsvm.preprocess import preprocess_image

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
IMAGES_DIR = FIXTURES_DIR / "images"
GOLDEN_DIR = FIXTURES_DIR / "golden"


@pytest.fixture(scope="session")
def config() -> Config:
    return Config()


@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory) -> Path:
    """Jalankan generator deterministik sekali per sesi (576 citra)."""
    out = tmp_path_factory.mktemp("synthetic")
    subprocess.run(
        [
            sys.executable,
            str(FIXTURES_DIR / "generate_synthetic.py"),
            "--out",
            str(out),
            "--seed",
            "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return out


@pytest.fixture(scope="session")
def fixture_images() -> Path:
    return IMAGES_DIR


@pytest.fixture(scope="session")
def golden_metrics() -> dict:
    payload = (GOLDEN_DIR / "metrics_3class.json").read_text(encoding="utf-8")
    return json.loads(payload)


@pytest.fixture(scope="session")
def synthetic_model(synthetic_dataset, config) -> SVC:
    """SVC 3 kelas (A, B, C) dari citra signer_0."""
    rows = [
        row
        for row in read_manifest(synthetic_dataset / "manifest_valid.csv")
        if row["signer_id"] == "signer_0" and row["label"] in {"A", "B", "C"}
    ]
    features = np.asarray(
        [
            extract_hog(
                preprocess_image(
                    cv2.imread(row["path"], cv2.IMREAD_UNCHANGED),
                    config.preprocess,
                ),
                config.hog,
            )
            for row in rows
        ],
        dtype=np.float32,
    )
    labels = [row["label"] for row in rows]
    return SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        probability=True,
        random_state=config.seed,
    ).fit(features, labels)


class _NullTts:
    """Stub TTS untuk tes tanpa perangkat audio."""

    available = False

    def speak(self, *args, **kwargs) -> bool:
        return False

    def close(self) -> None:
        pass


@pytest.fixture
def client(synthetic_model, config, tmp_path):
    model_path = tmp_path / "model.joblib"
    joblib.dump(synthetic_model, model_path)
    predictor = Predictor(model_path, config.labels)
    app = create_app(config, predictor=predictor, tts=_NullTts())
    with TestClient(app) as test_client:
        yield test_client


class FakeTtsEngine:
    """Stub pyttsx3 agar pengujian berjalan di lingkungan headless."""

    def __init__(self) -> None:
        self.rate = 150
        self.spoken: list[str] = []

    def say(self, text: str, name: str | None = None) -> None:
        self.spoken.append(text)

    def runAndWait(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def setProperty(self, key: str, value) -> None:
        setattr(self, key, value)

    def getProperty(self, key: str):
        return getattr(self, key, None)


@pytest.fixture
def mock_tts(monkeypatch) -> FakeTtsEngine:
    pyttsx3 = pytest.importorskip("pyttsx3")
    engine = FakeTtsEngine()
    monkeypatch.setattr(pyttsx3, "init", lambda *args, **kwargs: engine)
    return engine
