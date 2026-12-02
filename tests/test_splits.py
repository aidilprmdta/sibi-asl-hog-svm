import numpy as np
import pytest

from sibi_hogsvm.data.splits import check_leakage, loso_splits


def test_loso_splits_disjoint_groups():
    y = np.array([0, 0, 1, 1, 2, 2])
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    seen = set()
    for tr, te in loso_splits(y, groups):
        assert set(groups[tr]).isdisjoint(groups[te])
        seen.add(groups[te][0])
    assert seen == {"a", "b", "c"}


def test_loso_requires_groups():
    with pytest.raises(ValueError):
        list(loso_splits(np.array([0, 1]), None))


def test_check_leakage_raises_on_overlap():
    with pytest.raises(ValueError):
        check_leakage(["a.jpg"], ["a.jpg"])


def test_check_leakage_ok_when_disjoint():
    check_leakage(["a.jpg"], ["b.jpg"])
