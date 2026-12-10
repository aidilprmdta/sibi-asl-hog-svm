"""Visualisasi 4 tahap praproses & ekstraksi HOG untuk publikasi skripsi.

Untuk setiap huruf representatif (default A, B, C, R, U) diambil satu sampel
acak, lalu disusun figure 4 kolom: citra asli RGB, segmentasi kulit HSV,
grayscale ternormalisasi, dan gradien orientasi HOG. Output:
outputs/figures/pipeline_visualization.png (300 DPI).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features.hog_extractor import extract_hog_features  # noqa: E402
from preprocessing.dataset_loader import load_dataset  # noqa: E402
from preprocessing.image_processor import apply_skin_mask, preprocess_image  # noqa: E402
from utils import load_config, set_global_seed  # noqa: E402

DEFAULT_LETTERS = "A,B,C,R,U"
DEFAULT_OUTPUT = Path("outputs/figures/pipeline_visualization.png")
DEFAULT_DISPLAY_SIZE = 256


def load_dataframe(args) -> pd.DataFrame:
    """Muat dataset dari folder (--dataset) atau CSV (--manifest)."""
    if args.manifest:
        df = pd.read_csv(args.manifest)
        if "path" in df.columns and "filepath" not in df.columns:
            df = df.rename(columns={"path": "filepath"})
        missing = {"filepath", "label"} - set(df.columns)
        if missing:
            raise SystemExit(f"Manifest kurang kolom: {sorted(missing)}")
        base = Path(args.manifest).parent
        df["filepath"] = df["filepath"].map(
            lambda p: p if Path(p).is_file() or Path(p).is_absolute()
            else str(base / p))
        return df
    df = load_dataset(Path(args.dataset), Path(args.dataset).name)
    if df.empty:
        raise SystemExit(f"Dataset kosong: {args.dataset}")
    return df


def pick_samples(df, letters, rng) -> dict:
    """Satu sampel acak per huruf yang tersedia; huruf tanpa data dilewati."""
    samples = {}
    for letter in letters:
        subset = df[df["label"] == letter]
        if len(subset):
            samples[letter] = subset.iloc[int(rng.integers(len(subset)))]
    return samples


def load_bgr(path, display_size: int) -> np.ndarray:
    """Muat gambar sebagai BGR persegi ukuran display (untuk grid figure)."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Gambar tidak dapat dibaca: {path}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.resize(image, (display_size, display_size))


def stage_images(path, config: dict, display_size: int) -> tuple:
    """Empat tahap: (rgb, masked_rgb, grayscale ternormalisasi, gambar HOG)."""
    bgr = load_bgr(path, display_size)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    masked = cv2.cvtColor(apply_skin_mask(bgr, config["preprocessing"]),
                          cv2.COLOR_BGR2RGB)
    gray = preprocess_image(bgr, config)
    _, hog_image = extract_hog_features(gray, config, visualize=True)
    return rgb, masked, gray, hog_image


def build_figure(stages: dict):
    """Susun figure baris=huruf, kolom=4 tahap; kembalikan objek Figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    letters = list(stages)
    titles = ["Asli (RGB)", "Segmentasi kulit HSV",
              "Grayscale ternormalisasi", "Gradien orientasi HOG"]
    fig, axes = plt.subplots(
        len(letters), 4, figsize=(4 * 3.2, max(3.0, len(letters) * 3.2)),
        squeeze=False)
    for row, letter in enumerate(letters):
        rgb, masked, gray, hog_image = stages[letter]
        panels = [(rgb, None), (masked, None), (gray, "gray"),
                  (hog_image, "gray")]
        for col, (image, cmap) in enumerate(panels):
            ax = axes[row][col]
            ax.imshow(image, cmap=cmap)
            ax.axis("off")
            if row == 0:
                ax.set_title(titles[col], fontsize=11)
        axes[row][0].text(-0.06, 0.5, letter,
                          transform=axes[row][0].transAxes, ha="right",
                          va="center", fontsize=18, fontweight="bold")
    return fig


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/synthetic")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--letters", default=DEFAULT_LETTERS,
                        help="Huruf representatif, dipisah koma")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--display-size", type=int,
                        default=DEFAULT_DISPLAY_SIZE)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed = config["seed"] if args.seed is None else args.seed
    set_global_seed(seed)

    df = load_dataframe(args)
    letters = [part.strip().upper() for part in args.letters.split(",")
               if part.strip()]
    rng = np.random.default_rng(seed)
    samples = pick_samples(df, letters, rng)
    if not samples:
        raise SystemExit(f"Tidak ada sampel untuk huruf: {letters}")
    skipped = [letter for letter in letters if letter not in samples]
    if skipped:
        print(f"Huruf dilewati (tidak ada di dataset): {skipped}")

    stages = {letter: stage_images(samples[letter]["filepath"], config,
                                   args.display_size)
              for letter in samples}
    fig = build_figure(stages)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"Tersimpan: {output} ({len(samples)} huruf, 300 DPI)")


if __name__ == "__main__":
    main()
