"""Perbandingan statistik antar model + tabel siap-pakai (Markdown/LaTeX)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, chi2, ttest_rel, wilcoxon
from sklearn.metrics import accuracy_score, f1_score

DEFAULT_REPORT_DIR = Path("outputs/reports")
ALPHA = 0.05
EXACT_MCNEMAR_LIMIT = 25


@dataclass
class ModelEvaluation:
    """Hasil satu model: prediksi per sampel + skor lintas fold/penutur."""
    name: str
    y_true: list = field(default_factory=list)
    y_pred: list = field(default_factory=list)
    accuracies: list = field(default_factory=list)
    macro_f1s: list = field(default_factory=list)
    top3_accuracies: list = field(default_factory=list)
    inference_ms: list = field(default_factory=list)
    model_size_mb: float = 0.0
    per_signer_accuracy: dict = field(default_factory=dict)


def scores_from_predictions(y_true, y_pred, y_proba=None, classes=None) -> dict:
    """Hitung accuracy, macro-F1, dan top-3 dari prediksi per sampel."""
    y_true = np.asarray(y_true)
    scores = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro",
                                   zero_division=0)),
    }
    if y_proba is not None:
        label_list = (list(classes) if classes is not None
                      else sorted({str(label) for label in y_true}
                                  | {str(label) for label in y_pred}))
        proba = np.asarray(y_proba)
        top = np.argsort(proba, axis=1)[:, -3:][:, ::-1]
        scores["top3_accuracy"] = float(np.mean([
            str(y_true[i]) in {str(label_list[j]) for j in top[i]}
            for i in range(len(y_true))
        ]))
    return scores


def model_size_mb(path) -> float:
    """Ukuran file model dalam MB (0.0 bila file tidak ada)."""
    path = Path(path)
    return path.stat().st_size / (1024 * 1024) if path.is_file() else 0.0


def save_evaluation(evaluation: ModelEvaluation, path) -> Path:
    """Simpan hasil evaluasi ke JSON agar bisa dibaca ulang untuk laporan."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        asdict(evaluation), ensure_ascii=False, indent=2,
        default=lambda value: value.tolist() if hasattr(value, "tolist")
        else float(value))
    path.write_text(payload, encoding="utf-8")
    return path


def load_evaluation(path) -> ModelEvaluation:
    """Muat hasil evaluasi dari JSON."""
    return ModelEvaluation(**json.loads(Path(path).read_text(encoding="utf-8")))


def mcnemar_test(y_true, y_pred_a, y_pred_b) -> dict:
    """McNemar berpasangan: apakah akurasi A vs B berbeda signifikan.

    Kedua model wajib memprediksi data uji yang sama. Sampel discordant < 25
    memakai uji binomial eksak; selain itu chi-square dengan koreksi kontinuitas.
    """
    y_true = np.asarray(y_true)
    correct_a = np.asarray(y_pred_a) == y_true
    correct_b = np.asarray(y_pred_b) == y_true
    counts = {
        "both_correct": int(np.sum(correct_a & correct_b)),
        "a_only": int(np.sum(correct_a & ~correct_b)),
        "b_only": int(np.sum(~correct_a & correct_b)),
        "both_wrong": int(np.sum(~correct_a & ~correct_b)),
    }
    discordant = counts["a_only"] + counts["b_only"]
    counts.update({"discordant": discordant, "statistic": 0.0,
                   "p_value": 1.0, "method": "none",
                   "significant": False})
    if discordant == 0:
        return counts
    if discordant < EXACT_MCNEMAR_LIMIT:
        p_value = float(binomtest(min(counts["a_only"], counts["b_only"]),
                                  discordant, 0.5).pvalue)
        counts.update({"p_value": p_value, "method": "exact_binomial"})
    else:
        statistic = (abs(counts["a_only"] - counts["b_only"]) - 1) ** 2 / discordant
        p_value = float(chi2.sf(statistic, df=1))
        counts.update({"statistic": float(statistic), "p_value": p_value,
                       "method": "chi2_continuity"})
    counts["significant"] = bool(counts["p_value"] < ALPHA)
    return counts


def paired_score_tests(scores_a, scores_b) -> dict:
    """t-test berpasangan + Wilcoxon signed-rank pada skor per penutur/fold."""
    scores_a = np.asarray(scores_a, dtype=float)
    scores_b = np.asarray(scores_b, dtype=float)
    if scores_a.shape != scores_b.shape or scores_a.ndim != 1 or len(scores_a) < 2:
        raise ValueError(
            "Skor berpasangan wajib 1D, panjang sama, dan minimal 2 titik.")
    if np.allclose(scores_a, scores_b):
        return {"n": len(scores_a), "t_statistic": 0.0, "t_p_value": 1.0,
                "wilcoxon_statistic": 0.0, "wilcoxon_p_value": 1.0,
                "significant_t": False, "significant_wilcoxon": False}
    t_stat, t_p = ttest_rel(scores_a, scores_b)
    try:
        w_stat, w_p = wilcoxon(scores_a, scores_b)
    except ValueError:
        w_stat, w_p = 0.0, 1.0
    return {
        "n": len(scores_a),
        "t_statistic": float(t_stat), "t_p_value": float(t_p),
        "wilcoxon_statistic": float(w_stat), "wilcoxon_p_value": float(w_p),
        "significant_t": bool(t_p < ALPHA),
        "significant_wilcoxon": bool(w_p < ALPHA),
    }


def compare_models(evaluations: list, baseline_name: str = "HOG+SVM") -> list:
    """Bandingkan tiap pembanding dengan baseline (McNemar + uji skor)."""
    baseline = next((item for item in evaluations
                     if item.name == baseline_name), None)
    if baseline is None:
        raise ValueError(f"Baseline tidak ditemukan: {baseline_name}")
    comparisons = []
    for evaluation in evaluations:
        if evaluation.name == baseline_name:
            continue
        row = {"comparison": f"{baseline_name} vs {evaluation.name}"}
        if (baseline.y_true and evaluation.y_true
                and len(baseline.y_true) == len(evaluation.y_true)):
            row["mcnemar"] = mcnemar_test(baseline.y_true, baseline.y_pred,
                                          evaluation.y_pred)
        if baseline.per_signer_accuracy and evaluation.per_signer_accuracy:
            common = sorted(set(baseline.per_signer_accuracy)
                            & set(evaluation.per_signer_accuracy))
            if len(common) >= 2:
                row["paired"] = paired_score_tests(
                    [baseline.per_signer_accuracy[signer] for signer in common],
                    [evaluation.per_signer_accuracy[signer] for signer in common])
                row["paired"]["signers"] = common
        comparisons.append(row)
    return comparisons


def _escape_latex(text) -> str:
    """Escape karakter khusus LaTeX; ± ditulis sebagai $\\pm$."""
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%",
                    "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
                    "}": r"\}", "±": r"$\pm$"}
    return "".join(replacements.get(char, char) for char in str(text))


def _mean_std(values, scale: float = 1.0, digits: int = 2) -> str:
    """Format mean ± std; '- ' bila tidak ada data."""
    if not values:
        return "-"
    arr = np.asarray(values, dtype=float) * scale
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return f"{arr.mean():.{digits}f} ± {std:.{digits}f}"


def summary_table(evaluations: list) -> list:
    """Baris ringkasan metrik per model dalam bentuk mean ± std."""
    rows = []
    for evaluation in evaluations:
        rows.append({
            "model": evaluation.name,
            "accuracy": _mean_std(evaluation.accuracies, scale=100.0),
            "macro_f1": _mean_std(evaluation.macro_f1s, scale=100.0),
            "top3_accuracy": _mean_std(evaluation.top3_accuracies, scale=100.0),
            "inference_ms": _mean_std(evaluation.inference_ms),
            "model_size_mb": f"{evaluation.model_size_mb:.2f}",
        })
    return rows


def write_markdown(evaluations: list, comparisons: list, path) -> Path:
    """Tulis ringkasan metrik + uji signifikansi ke file Markdown."""
    lines = [
        "# Ringkasan Perbandingan Model",
        "",
        "Metrik accuracy/F1 disajikan dalam persen (mean ± std lintas "
        "seed/fold/penutur).",
        "",
        "## Tabel 1. Metrik utama",
        "",
        "| Model | Accuracy (%) | Macro-F1 (%) | Top-3 Acc (%) | "
        "Inferensi (ms) | Ukuran Model (MB) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary_table(evaluations):
        lines.append(
            f"| {row['model']} | {row['accuracy']} | {row['macro_f1']} | "
            f"{row['top3_accuracy']} | {row['inference_ms']} | "
            f"{row['model_size_mb']} |")
    lines += [
        "",
        "## Tabel 2. Uji signifikansi berpasangan (α = 0,05)",
        "",
        "| Perbandingan | Uji | Statistik | p-value | Signifikan |",
        "| --- | --- | --- | --- | --- |",
    ]
    for comparison in comparisons:
        mcnemar = comparison.get("mcnemar")
        if mcnemar:
            lines.append(
                f"| {comparison['comparison']} | "
                f"McNemar ({mcnemar['method']}) | "
                f"{mcnemar['statistic']:.4f} | {mcnemar['p_value']:.6f} | "
                f"{'ya' if mcnemar['significant'] else 'tidak'} |")
        paired = comparison.get("paired")
        if paired:
            lines.append(
                f"| {comparison['comparison']} | Paired t-test | "
                f"{paired['t_statistic']:.4f} | {paired['t_p_value']:.6f} | "
                f"{'ya' if paired['significant_t'] else 'tidak'} |")
            lines.append(
                f"| {comparison['comparison']} | Wilcoxon signed-rank | "
                f"{paired['wilcoxon_statistic']:.4f} | "
                f"{paired['wilcoxon_p_value']:.6f} | "
                f"{'ya' if paired['significant_wilcoxon'] else 'tidak'} |")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_latex(evaluations: list, comparisons: list, path) -> Path:
    """Tulis ringkasan metrik + uji signifikansi ke tabel LaTeX (booktabs)."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Perbandingan performa model (mean $\pm$ std)}",
        r"\label{tab:perbandingan-model}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Model & Accuracy (\%) & Macro-F1 (\%) & Top-3 (\%) & "
        r"Inferensi (ms) & Ukuran (MB) \\",
        r"\midrule",
    ]
    for row in summary_table(evaluations):
        values = " & ".join(
            _escape_latex(row[key]) for key in
            ("model", "accuracy", "macro_f1", "top3_accuracy",
             "inference_ms", "model_size_mb"))
        lines.append(values + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    lines += [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Uji signifikansi berpasangan ($\alpha = 0.05$)}",
        r"\label{tab:uji-signifikansi}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Perbandingan & Uji & Statistik & p-value & Signifikan \\",
        r"\midrule",
    ]
    for comparison in comparisons:
        mcnemar = comparison.get("mcnemar")
        if mcnemar:
            cells = " & ".join([
                _escape_latex(comparison["comparison"]),
                f"McNemar ({mcnemar['method']})",
                f"{mcnemar['statistic']:.4f}",
                f"{mcnemar['p_value']:.6f}",
                "ya" if mcnemar["significant"] else "tidak",
            ])
            lines.append(cells + r" \\")
        paired = comparison.get("paired")
        if paired:
            for test_name, stat_key, p_key, sig_key in (
                    ("Paired t-test", "t_statistic", "t_p_value",
                     "significant_t"),
                    ("Wilcoxon", "wilcoxon_statistic",
                     "wilcoxon_p_value", "significant_wilcoxon")):
                cells = " & ".join([
                    _escape_latex(comparison["comparison"]), test_name,
                    f"{paired[stat_key]:.4f}", f"{paired[p_key]:.6f}",
                    "ya" if paired[sig_key] else "tidak",
                ])
                lines.append(cells + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def build_report(evaluations: list, baseline_name: str = "HOG+SVM",
                 out_dir=DEFAULT_REPORT_DIR) -> dict:
    """Bandingkan model lalu tulis summary_tables.md dan summary_tables.tex."""
    comparisons = compare_models(evaluations, baseline_name)
    out_dir = Path(out_dir)
    markdown = write_markdown(evaluations, comparisons,
                              out_dir / "summary_tables.md")
    latex = write_latex(evaluations, comparisons,
                        out_dir / "summary_tables.tex")
    return {
        "summary": summary_table(evaluations),
        "comparisons": comparisons,
        "markdown": str(markdown),
        "latex": str(latex),
    }

