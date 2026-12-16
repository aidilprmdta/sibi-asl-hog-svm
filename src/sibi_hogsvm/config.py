"""Strictly validated configuration from YAML or SIBI_* environment variables."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# 24 huruf statis SIBI/ASL: A-Z tanpa J dan Z (keduanya isyarat dinamis).
STATIC_LABELS = [
    chr(code) for code in range(ord("A"), ord("Z") + 1)
    if chr(code) not in {"J", "Z"}
]


class _StrictModel(BaseModel):
    """Tolak kunci YAML yang tidak dikenal agar typo tidak lolos diam-diam."""

    model_config = ConfigDict(extra="forbid")


class PreprocessConfig(_StrictModel):
    size: int = Field(default=64, ge=8)
    grayscale: bool = True
    pad_to_square: bool = True
    # Legacy: ekuivalen background_mode="skin_hsv" bila background_mode="none".
    use_hsv_skin: bool = False
    # none | skin_hsv | mediapipe_mask
    background_mode: Literal["none", "skin_hsv", "mediapipe_mask"] = "none"
    # Nilai pengisi latar setelah masking: 0 hitam, 255 putih.
    bg_fill: int = Field(default=0, ge=0, le=255)


class HogConfig(_StrictModel):
    orientations: int = Field(default=9, ge=1)
    pixels_per_cell: list[int] = Field(default_factory=lambda: [8, 8])
    cells_per_block: list[int] = Field(default_factory=lambda: [2, 2])
    block_norm: str = "L2-Hys"
    transform_sqrt: bool = False

    @field_validator("pixels_per_cell", "cells_per_block")
    @classmethod
    def _validate_pair(cls, value: list[int]) -> list[int]:
        if len(value) != 2 or min(value) < 1:
            raise ValueError("harus berisi dua bilangan bulat positif")
        return value


class SvmConfig(_StrictModel):
    kernel: str = "rbf"
    grid: dict[str, list[float]] = Field(
        default_factory=lambda: {"C": [0.25, 1, 4, 16, 64, 256, 1024],
                                 "gamma": [0.000244, 0.000977, 0.003906,
                                           0.015625, 0.0625, 0.25]}
    )
    class_weight: object = None


class SplitConfig(_StrictModel):
    test_size: float = Field(default=0.2, gt=0.0, lt=1.0)
    inner_cv_splits: int = Field(default=4, ge=2)


class AugmentationConfig(_StrictModel):
    enabled: bool = False
    copies: int = Field(default=1, ge=0)
    max_rotation_deg: float = Field(default=8.0, ge=0.0)
    max_translation_px: int = Field(default=3, ge=0)
    horizontal_flip: bool = False


class ServeConfig(_StrictModel):
    max_upload_mb: int = Field(default=5, gt=0)
    default_top_k: int = Field(default=3, ge=1, le=5)
    model_id: str = "hogsvm-sibi-64-v1"
    trained_on: list[str] = ["sibi"]
    confidence_threshold: float = Field(default=0.70, gt=0.0, le=1.0)
    dwell_time_sec: float = Field(default=1.2, gt=0.0)
    buffer_size: int = Field(default=15, ge=1)
    tts_rate: int = Field(default=150, gt=0)
    # Demo webcam: simpan ROI/praproses/HOG saat tombol D + tampilkan PiP.
    debug_roi: bool = False
    # Nilai latar pengganti hasil segmentasi tangan (0 hitam, 255 putih).
    hand_background: int = Field(default=0, ge=0, le=255)
    # Mesin suara: pyttsx3 offline, atau edge-tts neural (fallback otomatis).
    tts_backend: Literal["pyttsx3", "edge-tts"] = "pyttsx3"


class Config(BaseSettings):
    """Konfigurasi akar; env `SIBI_<FIELD>__<KEY>` hanya mengisi field
    yang tidak disebut di YAML (nilai YAML selalu menang)."""

    model_config = SettingsConfigDict(
        env_prefix="SIBI_",
        env_nested_delimiter="__",
        extra="forbid",
    )

    seed: int = Field(default=42, ge=0)
    labels: list[str] = Field(default_factory=lambda: list(STATIC_LABELS))
    preprocess: PreprocessConfig = PreprocessConfig()
    hog: HogConfig = HogConfig()
    svm: SvmConfig = SvmConfig()
    split: SplitConfig = SplitConfig()
    augmentation: AugmentationConfig = AugmentationConfig()
    serve: ServeConfig = ServeConfig()

    @field_validator("labels")
    @classmethod
    def _validate_labels(cls, labels: list[str]) -> list[str]:
        if len(labels) != len(STATIC_LABELS):
            raise ValueError(
                f"labels harus berisi tepat {len(STATIC_LABELS)} huruf statis"
            )
        if len(set(labels)) != len(labels):
            raise ValueError("labels tidak boleh berisi duplikat")
        invalid = [label for label in labels if label not in STATIC_LABELS]
        if invalid:
            raise ValueError(
                "labels hanya huruf statis A-Z tanpa J dan Z; "
                f"tidak valid: {invalid}"
            )
        return labels

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls(**data)
