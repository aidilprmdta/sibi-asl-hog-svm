import pytest
from pydantic import ValidationError

from sibi_hogsvm.config import (
    STATIC_LABELS,
    AugmentationConfig,
    Config,
    SplitConfig,
)


@pytest.mark.parametrize("test_size", [0.0, 1.0, -0.1, 1.1])
def test_split_config_rejects_invalid_test_size(test_size):
    with pytest.raises(ValidationError):
        SplitConfig(test_size=test_size)


def test_split_config_requires_at_least_two_inner_folds():
    with pytest.raises(ValidationError):
        SplitConfig(inner_cv_splits=1)


@pytest.mark.parametrize(
    "values",
    [
        {"copies": -1},
        {"max_rotation_deg": -1.0},
        {"max_translation_px": -1},
    ],
)
def test_augmentation_config_rejects_negative_values(values):
    with pytest.raises(ValidationError):
        AugmentationConfig(**values)


def test_default_labels_are_the_24_static_letters():
    labels = Config().labels
    assert labels == STATIC_LABELS
    assert len(labels) == 24
    assert "J" not in labels and "Z" not in labels


@pytest.mark.parametrize(
    "labels",
    [
        STATIC_LABELS[:23],                          # kurang satu label
        STATIC_LABELS + ["Z"],                       # 25 label
        STATIC_LABELS[:23] + ["J"],                  # J huruf dinamis
        STATIC_LABELS[:23] + ["Z"],                  # Z huruf dinamis
        STATIC_LABELS[:23] + ["A"],                  # duplikat
        ["A"],                                       # jauh dari 24
    ],
)
def test_config_rejects_invalid_label_sets(labels):
    with pytest.raises(ValidationError):
        Config(labels=labels)


def test_config_rejects_unknown_keys():
    with pytest.raises(ValidationError):
        Config(seed=42, unknown_key=1)
    with pytest.raises(ValidationError):
        Config(preprocess={"size": 64, "unknown_key": 1})


def test_default_yaml_is_valid_and_matches_spec():
    cfg = Config.from_yaml("configs/default.yaml")
    assert cfg.seed == 42
    assert cfg.preprocess.size == 64
    assert cfg.preprocess.use_hsv_skin is False
    assert cfg.preprocess.background_mode == "none"
    assert cfg.preprocess.bg_fill == 0
    assert cfg.augmentation.enabled is True
    assert cfg.augmentation.max_rotation_deg == pytest.approx(10.0)
    assert cfg.augmentation.horizontal_flip is True
    assert cfg.hog.orientations == 9
    assert cfg.hog.pixels_per_cell == [8, 8]
    assert cfg.hog.cells_per_block == [2, 2]
    assert cfg.hog.block_norm == "L2-Hys"
    assert cfg.svm.kernel == "rbf"
    assert cfg.split.test_size == 0.2
    assert cfg.split.inner_cv_splits == 4
    assert cfg.serve.max_upload_mb == 5
    assert cfg.serve.default_top_k == 3
    assert cfg.serve.confidence_threshold == pytest.approx(0.70)
    assert cfg.serve.dwell_time_sec == pytest.approx(1.2)
    assert cfg.serve.buffer_size == 15
    assert cfg.serve.tts_rate == 150


def test_env_fills_only_fields_missing_from_yaml(monkeypatch):
    monkeypatch.setenv("SIBI_SERVE__MODEL_ID", "env-model")
    monkeypatch.setenv("SIBI_SERVE__MAX_UPLOAD_MB", "9")
    cfg = Config.from_yaml("configs/default.yaml")
    assert cfg.serve.model_id == "env-model"
    assert cfg.serve.max_upload_mb == 5


def test_ablation_config_matches_default_except_hog():
    default = Config.from_yaml("configs/default.yaml")
    ablation = Config.from_yaml("configs/ablation_hog.yaml")
    assert ablation.hog.orientations == 6
    assert (
        ablation.model_dump(exclude={"hog"})
        == default.model_dump(exclude={"hog"})
    )

