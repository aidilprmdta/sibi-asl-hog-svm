import pytest
from pydantic import ValidationError

from sibi_hogsvm.config import AugmentationConfig, SplitConfig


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
