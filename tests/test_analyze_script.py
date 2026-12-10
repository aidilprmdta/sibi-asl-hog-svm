"""Tes fungsi murni skrip analisis errors & ablasi."""
import importlib.util
from pathlib import Path

import numpy as np

SCRIPT_PATH = (Path(__file__).resolve().parents[1]
               / "scripts" / "analyze_errors_and_ablation.py")
_spec = importlib.util.spec_from_file_location("analyze_script", SCRIPT_PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


def test_confused_pairs_threshold_and_similar_group():
    cm = np.array([[8, 2, 0], [1, 7, 2], [0, 0, 10]])
    rows = _mod.confused_pairs_from_cm(cm, ["A", "E", "M"])
    # A->E: 2/10 = 20%; E->M: 2/10 = 20%; E->A: 1/10 = 10% tidak lolos threshold
    assert [(r["true"], r["predicted"]) for r in rows] == [("A", "E"), ("E", "M")]
    assert all(r["similar_group"] for r in rows)
    assert rows[0]["count"] == 2


def test_confused_pairs_empty_when_below_threshold():
    cm = np.array([[9, 1], [1, 9]])
    assert _mod.confused_pairs_from_cm(cm, ["A", "B"]) == []


def test_topk_accuracies_monotonic():
    proba = np.array([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3]])
    topk = _mod.topk_accuracies(proba, np.array(["A", "C"]),
                                np.array(["A", "B", "C"]))
    assert topk["top1_accuracy"] == 0.5
    assert topk["top2_accuracy"] == 1.0
    assert topk["top3_accuracy"] == 1.0
    assert (topk["top1_accuracy"] <= topk["top2_accuracy"]
            <= topk["top3_accuracy"])
