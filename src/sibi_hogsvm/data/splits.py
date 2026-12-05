"""Dataset splits: random, LOSO, and leakage checks."""
from __future__ import annotations

import hashlib
from pathlib import Path

from sklearn.model_selection import LeaveOneGroupOut, train_test_split


def random_split(X, y, test_size, random_state):
    return train_test_split(X, y, test_size=test_size, stratify=y,
                            random_state=random_state)


def loso_splits(y, groups):
    """Yield (train_idx, test_idx) leave-one-signer-out splits."""
    if groups is None:
        raise ValueError("groups (signer_id) required for LOSO")
    for tr, te in LeaveOneGroupOut().split(y, y, groups):
        assert set(groups[tr]).isdisjoint(groups[te]), "Signer leakage"
        yield tr, te


def check_leakage(train_paths, test_paths):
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


def check_content_leakage(train_paths, test_paths):
    """Raise if identical file contents occur in train and test sets."""
    train_hashes = {file_hash(path) for path in train_paths}
    test_hashes = {file_hash(path) for path in test_paths}
    overlap = train_hashes & test_hashes
    if overlap:
        raise ValueError(
            f"Leakage: {len(overlap)} duplicate file(s) in train and test"
        )
