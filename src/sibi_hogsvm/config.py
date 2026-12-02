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
    test_size: float = 0.2
    inner_cv_splits: int = 4


class ServeConfig(BaseModel):
    max_upload_mb: int = 5
    default_top_k: int = 3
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
    serve: ServeConfig = ServeConfig()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return cls.model_validate(data)
