"""Download the SIBI Kaggle dataset into the local Kaggle cache.

ALTERNATIVE DOWNLOADER, NOT USED IN THE MAIN EXPERIMENTS.

The main experiment uses the Mendeley Data SIBI #2 dataset
(DOI: 10.17632/xdn2gj38xf.1, CC BY 4.0). This script targets the Kaggle
dataset ``alvinbintang/sibi-dataset`` which is a different dataset and
was NOT used for any reported experiment. Keep it only as an optional
fallback data source.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import kagglehub


DATASET = "alvinbintang/sibi-dataset"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/sibi-dataset"),
        help="Informational project path; KaggleHub keeps the downloaded cache",
    )
    args = parser.parse_args()

    print(f"Mengunduh dataset: {args.dataset}")
    try:
        path = Path(kagglehub.dataset_download(args.dataset))
    except Exception as exc:
        print(
            "Unduhan gagal. Pastikan kagglehub terinstal, koneksi tersedia, "
            "dan autentikasi Kaggle sudah dikonfigurasi."
        )
        print(f"Detail: {exc}")
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Lokasi cache Kaggle: {path}")
    print(f"Lokasi proyek yang direkomendasikan: {args.output}")
    print("Dataset tidak akan ditulis ke git.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
