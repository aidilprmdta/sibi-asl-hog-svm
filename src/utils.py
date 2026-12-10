"""Shared utilities: config loading, global seeding, and version logging."""
from __future__ import annotations

import importlib.metadata
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

DEFAULT_CONFIG_PATH = Path("configs/config.yaml")
DEFAULT_LOG_PATH = Path("outputs/experiment_log.txt")

# Nama distribusi PyPI per pustaka. Repo ini memakai opencv-python-headless,
# jadi nama itu dicadangkan bila "opencv-python" tidak terdaftar.
LOGGED_DISTRIBUTIONS = {
    "scikit-learn": ("scikit-learn",),
    "scikit-image": ("scikit-image",),
    "opencv-python": ("opencv-python", "opencv-python-headless"),
}


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Muat konfigurasi terpusat dari file YAML."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def set_global_seed(seed: int) -> None:
    """Set seed global (random, numpy, PYTHONHASHSEED) untuk eksperimen reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def log_library_versions(log_path: str | Path = DEFAULT_LOG_PATH) -> str:
    """Catat versi pustaka ke log eksperimen; kembalikan path log."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"timestamp: {datetime.now(timezone.utc).isoformat(timespec='seconds')}"
    ]
    lines.extend(
        f"{label}=={_distribution_version(candidates)}"
        for label, candidates in LOGGED_DISTRIBUTIONS.items()
    )
    with path.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return str(path)


def _distribution_version(candidates: tuple[str, ...]) -> str:
    for name in candidates:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "not installed"
