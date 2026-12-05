"""Typed configuration loading from YAML."""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class PreprocessConfig(BaseModel):
    size: int = 64
    grayscale: bool = True
    pad_to_square: bool = True


class HogConfig(BaseModel):
    orientations: int = 9
    pixels_per_cell: list[int] = [8, 8]
    cells_per_block: list[int] = [2, 2]
    block_norm: str = "L2-Hys"
    transform_sqrt: bool = False


class SvmConfig(BaseModel):
    kernel: str = "rbf"
    grid: dict[str, list[float]] = Field(
        default_factory=lambda: {"C": [0.25, 1, 4, 16, 64, 256, 1024],
                                 "gamma": [0.000244, 0.000977, 0.003906,
                                           0.015625, 0.0625, 0.25]}
    )
    class_weight: object = None


class SplitConfig(BaseModel):
    test_size: float = Field(default=0.2, gt=0.0, lt=1.0)
    inner_cv_splits: int = Field(default=4, ge=2)


class AugmentationConfig(BaseModel):
    enabled: bool = False
    copies: int = Field(default=1, ge=0)
    max_rotation_deg: float = Field(default=8.0, ge=0.0)
    max_translation_px: int = Field(default=3, ge=0)
    horizontal_flip: bool = False


class ServeConfig(BaseModel):
    max_upload_mb: int = Field(default=5, gt=0)
    default_top_k: int = Field(default=3, ge=1, le=5)
    model_id: str = "hogsvm-sibi-64-v1"
    trained_on: list[str] = ["sibi"]


class Config(BaseModel):
    seed: int = 42
    labels: list[str] = [
        "A", "B", "C", "D", "E", "F", "G", "H", "I", "K",
        "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U",
        "V", "W", "X", "Y",
    ]
    preprocess: PreprocessConfig = PreprocessConfig()
    hog: HogConfig = HogConfig()
    svm: SvmConfig = SvmConfig()
    split: SplitConfig = SplitConfig()
    augmentation: AugmentationConfig = AugmentationConfig()
    serve: ServeConfig = ServeConfig()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return cls.model_validate(data)
