"""Pembagian dataset dan pemeriksaan kebocoran data."""
from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, train_test_split


def random_stratified_split(
    df: pd.DataFrame, test_size: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bagi acak terstratifikasi per label sebagai pembanding awal."""
    train, test = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=seed
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def loso_splits(
    df: pd.DataFrame,
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Yield (train, test) leave-one-signer-out; tolak signer palsu."""
    signers = {str(value).strip() for value in df["signer_id"]}
    if "unknown" in signers:
        raise ValueError(
            "signer_id 'unknown' tidak boleh dipakai untuk LOSO; "
            "identitas penutur asli diperlukan"
        )
    if len(signers) < 2:
        raise ValueError(
            f"LOSO memerlukan minimal 2 signer_id berbeda, ditemukan {len(signers)}"
        )
    for train_index, test_index in LeaveOneGroupOut().split(
        df, groups=df["signer_id"]
    ):
        yield (
            df.iloc[train_index].reset_index(drop=True),
            df.iloc[test_index].reset_index(drop=True),
        )


def cross_dataset_split(
    df: pd.DataFrame, train_dataset: str, test_dataset: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Latih penuh pada satu dataset, uji penuh pada dataset lain."""
    train = df[df["dataset"] == train_dataset].reset_index(drop=True)
    test = df[df["dataset"] == test_dataset].reset_index(drop=True)
    if train.empty:
        raise ValueError(f"dataset latih kosong: {train_dataset}")
    if test.empty:
        raise ValueError(f"dataset uji kosong: {test_dataset}")
    return train, test


def assert_no_leakage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    strict_signer: bool = True,
) -> None:
    """Pastikan tidak ada path (dan signer, bila strict) yang dipakai bersama."""
    shared_paths = set(train_df["path"]) & set(test_df["path"])
    if shared_paths:
        raise ValueError(
            f"Leakage: {len(shared_paths)} path dipakai di latih dan uji: "
            f"{sorted(shared_paths)[:3]}"
        )
    if strict_signer:
        shared_signers = set(train_df["signer_id"]) & set(test_df["signer_id"])
        if shared_signers:
            raise ValueError(
                "Leakage signer: signer_id muncul di latih dan uji: "
                f"{sorted(shared_signers)}"
            )


def check_leakage(train_paths, test_paths) -> None:
    """Raise if any file path appears in both folds."""
    overlap = set(train_paths) & set(test_paths)
    if overlap:
        raise ValueError(f"Leakage: {len(overlap)} path(s) shared between folds")


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_content_leakage(train_paths, test_paths) -> None:
    """Raise if identical file contents occur in train and test sets."""
    train_hashes = {file_hash(path) for path in train_paths}
    test_hashes = {file_hash(path) for path in test_paths}
    overlap = train_hashes & test_hashes
    if overlap:
        raise ValueError(
            f"Leakage: {len(overlap)} duplicate file(s) in train and test"
        )

