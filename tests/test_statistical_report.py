"""Tes modul perbandingan statistik & tabel laporan."""
import numpy as np
import pytest

from evaluation.statistical_report import (ModelEvaluation, build_report,
                                           mcnemar_test, model_size_mb,
                                           paired_score_tests,
                                           save_evaluation, load_evaluation,
                                           scores_from_predictions)


def test_mcnemar_detects_significant_difference():
    y_true = np.array(["A"] * 100)
    # both_correct=75, a_only=15, b_only=2, both_wrong=8 (discordant 17 < 25)
    pred_a = np.array(["A"] * 90 + ["B"] * 10)
    pred_b = np.array(["A"] * 75 + ["B"] * 15 + ["A"] * 2 + ["B"] * 8)

    result = mcnemar_test(y_true, pred_a, pred_b)

    assert result["both_correct"] == 75
    assert result["a_only"] == 15
    assert result["b_only"] == 2
    assert result["both_wrong"] == 8
    assert result["discordant"] == 17
    assert result["method"] == "exact_binomial"
    assert result["p_value"] < 0.05
    assert result["significant"] is True


def test_mcnemar_identical_predictions_not_significant():
    y_true = np.array(["A", "B", "C"])
    pred = np.array(["A", "B", "A"])
    result = mcnemar_test(y_true, pred, pred)
    assert result["discordant"] == 0
    assert result["p_value"] == 1.0
    assert result["significant"] is False


def test_mcnemar_uses_chi2_for_large_sample():
    y_true = np.array(["A"] * 200)
    # both_correct=100, a_only=40, b_only=20, both_wrong=40 -> discordant 60
    pred_a = np.array(["A"] * 140 + ["B"] * 60)
    pred_b = np.array(["A"] * 100 + ["B"] * 40 + ["A"] * 20 + ["B"] * 40)
    result = mcnemar_test(y_true, pred_a, pred_b)
    assert result["both_correct"] == 100
    assert result["a_only"] == 40
    assert result["b_only"] == 20
    assert result["both_wrong"] == 40
    assert result["discordant"] == 60
    assert result["method"] == "chi2_continuity"
    assert result["p_value"] < 0.05


def test_paired_tests_significant_t():
    baseline = [0.90, 0.92, 0.88, 0.91]
    knn = [0.60, 0.62, 0.58, 0.61]
    result = paired_score_tests(baseline, knn)
    assert result["n"] == 4
    assert result["t_p_value"] < 0.05
    assert result["significant_t"] is True
    # Wilcoxon dengan n=4 semua beda searah: p = 0.125 -> tidak signifikan
    assert result["wilcoxon_p_value"] > 0.05
    assert result["significant_wilcoxon"] is False


def test_paired_tests_identical_scores():
    result = paired_score_tests([0.8, 0.9], [0.8, 0.9])
    assert result["t_p_value"] == 1.0
    assert result["wilcoxon_p_value"] == 1.0
    assert result["significant_t"] is False


def test_paired_tests_require_matching_length():
    with pytest.raises(ValueError):
        paired_score_tests([0.8], [0.8, 0.9])


def test_scores_from_predictions_top3():
    scores = scores_from_predictions(
        ["A", "B"], ["A", "C"],
        y_proba=[[0.5, 0.3, 0.2], [0.1, 0.6, 0.3]],
        classes=["A", "B", "C"])
    assert scores["accuracy"] == 0.5
    assert scores["top3_accuracy"] == 1.0


def test_model_size_mb(tmp_path):
    path = tmp_path / "model.bin"
    path.write_bytes(b"\x00" * 1000)
    assert model_size_mb(path) == pytest.approx(1000 / (1024 * 1024))
    assert model_size_mb(tmp_path / "tidak_ada.bin") == 0.0


def test_save_load_roundtrip(tmp_path):
    evaluation = ModelEvaluation(
        name="HOG+SVM", y_true=["A", "B"], y_pred=["A", "A"],
        accuracies=[0.9], macro_f1s=[0.89], top3_accuracies=[1.0],
        inference_ms=[4.2], model_size_mb=1.5,
        per_signer_accuracy={"signer_1": 0.9})
    path = save_evaluation(evaluation, tmp_path / "eval.json")
    assert load_evaluation(path) == evaluation


def test_build_report_writes_markdown_and_latex(tmp_path):
    baseline = ModelEvaluation(
        name="HOG+SVM", y_true=list("AAAAAABBBBCC"),
        y_pred=list("AAAAAABBBBCC"), accuracies=[0.90, 0.92],
        macro_f1s=[0.89, 0.91], top3_accuracies=[1.0, 1.0],
        inference_ms=[4.0, 4.2], model_size_mb=2.5,
        per_signer_accuracy={"signer_1": 0.90, "signer_2": 0.92})
    knn = ModelEvaluation(
        name="HOG+KNN", y_true=list("AAAAAABBBBCC"),
        y_pred=list("AAAXAABBBBCC"), accuracies=[0.70, 0.72],
        macro_f1s=[0.69, 0.71], top3_accuracies=[0.9, 0.9],
        inference_ms=[8.0, 8.4], model_size_mb=12.0,
        per_signer_accuracy={"signer_1": 0.70, "signer_2": 0.72})

    report = build_report([baseline, knn], baseline_name="HOG+SVM",
                          out_dir=tmp_path)

    markdown = (tmp_path / "summary_tables.md").read_text(encoding="utf-8")
    latex = (tmp_path / "summary_tables.tex").read_text(encoding="utf-8")

    assert report["markdown"].endswith("summary_tables.md")
    assert len(report["summary"]) == 2
    assert "HOG+SVM" in markdown and "HOG+KNN" in markdown
    assert "±" in markdown and "p-value" in markdown
    assert "| 91.00 ± 1.41 |" in markdown  # accuracy mean dari 90/92

    assert r"\begin{table}" in latex and r"\end{tabular}" in latex
    assert r"$\pm$" in latex                      # ± jadi LaTeX
    assert r"HOG+SVM" in latex
    assert "Paired t-test" in latex and "McNemar" in latex
