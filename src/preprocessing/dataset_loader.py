"""Pemuat dataset folder-per-kelas untuk alfabet isyarat statis SIBI/ASL."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

# 24 huruf statis; J dan Z dinamis sehingga sengaja tidak ada di daftar ini.
STATIC_CLASSES = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "K",
    "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U",
    "V", "W", "X", "Y",
]
CLASS_TO_INDEX = {label: index for index, label in enumerate(STATIC_CLASSES)}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SIGNER_PATTERN = re.compile(r"signer[\s_-]?(\d+)", re.IGNORECASE)
METADATA_COLUMNS = [
    "filepath", "label", "label_idx", "dataset_source", "signer_id",
]
DEFAULT_METADATA_PATH = Path("data/processed/metadata.csv")


def _normalize_label(name: str) -> str | None:
    """Kembalikan huruf statis dari nama folder (mis. 'a' -> 'A'), selain itu None."""
    label = re.sub(r"[^A-Za-z]", "", name).upper()
    return label if label in CLASS_TO_INDEX else None


def _detect_label(path: Path, root: Path) -> str | None:
    """Deteksi label dari folder induk, folder lain di jalur, lalu awalan nama file."""
    relative = path.relative_to(root)
    if len(relative.parts) >= 2:
        label = _normalize_label(relative.parts[-2])
        if label:
            return label
    for part in relative.parts[:-1]:
        label = _normalize_label(part)
        if label:
            return label
    return _normalize_label(re.split(r"[^A-Za-z]", path.stem)[0])


def _detect_signer(path: Path, root: Path) -> str:
    """Ambil ID penutur dari nama folder/file (mis. signer0), atau 'unknown'."""
    relative = path.relative_to(root)
    for part in (*relative.parts[:-1], path.stem):
        match = SIGNER_PATTERN.search(part)
        if match:
            return f"signer_{match.group(1)}"
    return "unknown"


def load_dataset(root: str | Path, dataset_source: str) -> pd.DataFrame:
    """Pindai dataset folder-per-kelas; kembalikan metadata 24 kelas statis."""
    root_path = Path(root)
    if not root_path.is_dir():
        raise NotADirectoryError(f"Folder dataset tidak ditemukan: {root_path}")
    rows = []
    for path in sorted(root_path.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label = _detect_label(path, root_path)
        if label is None:
            continue  # folder non-huruf (mis. J, Z, atau folder lain) dilewati
        rows.append({
            "filepath": str(path),
            "label": label,
            "label_idx": CLASS_TO_INDEX[label],
            "dataset_source": dataset_source,
            "signer_id": _detect_signer(path, root_path),
        })
    return pd.DataFrame(rows, columns=METADATA_COLUMNS)


def load_datasets(sources: dict[str, str | Path]) -> pd.DataFrame:
    """Gabungkan beberapa dataset; kunci dict dipakai sebagai dataset_source."""
    frames = [
        load_dataset(root, source) for source, root in sources.items()
    ]
    if not frames:
        return pd.DataFrame(columns=METADATA_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def _image_ok(filepath: str) -> bool:
    """True bila gambar dapat didekode OpenCV (lazy import agar modul ringan)."""
    import cv2

    return cv2.imread(filepath, cv2.IMREAD_UNCHANGED) is not None


def validate_metadata(df: pd.DataFrame, check_corrupt: bool = True) -> dict:
    """Cetak ringkasan sampel per kelas/penutur dan cek file rusak."""
    per_class = df["label"].value_counts().reindex(STATIC_CLASSES, fill_value=0)
    per_signer = df["signer_id"].value_counts().sort_index()
    missing = per_class[per_class == 0].index.tolist()
    corrupt = (
        [filepath for filepath in df["filepath"] if not _image_ok(filepath)]
        if check_corrupt else []
    )

    print(f"Total sampel : {len(df)}")
    print(f"Kelas terisi : {int((per_class > 0).sum())}/24; "
          f"tanpa sampel: {missing or '-'}")
    print("Sampel per kelas:")
    for label, count in per_class.items():
        print(f"  {label}: {count}")
    print("Sampel per penutur:")
    for signer, count in per_signer.items():
        print(f"  {signer}: {count}")
    if check_corrupt:
        print(f"File rusak   : {len(corrupt)}")
        for filepath in corrupt[:10]:
            print(f"  {filepath}")
        if len(corrupt) > 10:
            print(f"  ... dan {len(corrupt) - 10} lainnya")

    return {
        "total": len(df),
        "per_class": per_class.to_dict(),
        "per_signer": per_signer.to_dict(),
        "missing_classes": missing,
        "corrupt_files": corrupt,
    }


def save_metadata(df: pd.DataFrame,
                  path: str | Path = DEFAULT_METADATA_PATH) -> Path:
    """Simpan metadata DataFrame ke CSV; kembalikan path file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    return path
