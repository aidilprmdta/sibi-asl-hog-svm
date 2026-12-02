"""Dataset splits: random, LOSO, and leakage checks."""
from __future__ import annotations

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
