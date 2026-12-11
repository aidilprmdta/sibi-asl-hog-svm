"""Ringkasan lintas eksperimen (mean ± std) dan heatmap confusion matrix."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

METRIC_COLUMNS = ("accuracy", "macro_f1", "top3_accuracy", "mean_ms", "p95_ms")
RESULT_COLUMNS = [
    "run_id", "dataset", "scenario", "config_hash", "accuracy",
    "macro_f1", "top3_accuracy", "mean_ms", "p95_ms", "seed",
]
SUMMARY_RUN_ID = "summary"


def summarize_results(results_path: str | Path) -> pd.DataFrame:
    """Rata-rata dan simpangan baku per dataset+scenario (mean ± std)."""
    frame = pd.read_csv(results_path)
    frame = frame[frame["run_id"].astype(str) != SUMMARY_RUN_ID]
    rows = []
    for (dataset, scenario), group in frame.groupby(
        ["dataset", "scenario"], sort=False
    ):
        row = {
            "dataset": dataset,
            "scenario": scenario,
            "n_runs": len(group),
        }
        for column in METRIC_COLUMNS:
            values = pd.to_numeric(group[column], errors="coerce").dropna()
            if values.empty:
                row[column] = ""
                continue
            std = values.std(ddof=1) if len(values) > 1 else 0.0
            row[column] = f"{values.mean():.4f} ± {std:.4f}"
        rows.append(row)
    return pd.DataFrame(rows)


def write_summary(results_path: str | Path) -> Path:
    """Tulis ulang results.csv dengan baris ringkasan mean ± std di akhir."""
    path = Path(results_path)
    summary = summarize_results(path)
    existing = pd.read_csv(path)
    existing = existing[existing["run_id"].astype(str) != SUMMARY_RUN_ID]

    rows = []
    for record in summary.to_dict("records"):
        row = {column: "" for column in RESULT_COLUMNS}
        row.update({
            "run_id": SUMMARY_RUN_ID,
            "dataset": record["dataset"],
            "scenario": f"{record['scenario']} (n={record['n_runs']})",
        })
        for column in METRIC_COLUMNS:
            row[column] = record[column]
        rows.append(row)
    combined = pd.concat(
        [existing, pd.DataFrame(rows, columns=RESULT_COLUMNS)],
        ignore_index=True,
    )
    combined.to_csv(path, index=False)
    return path


def confusion_heatmap(
    matrix,
    labels: list[str],
    path: str | Path,
    *,
    title: str = "Confusion Matrix",
    normalised: bool = False,
) -> Path:
    """Simpan heatmap confusion matrix sebagai PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    values = np.asarray(matrix)
    if normalised:
        values = values.astype(float)
        totals = values.sum(axis=1, keepdims=True)
        values = np.divide(
            values, totals,
            out=np.zeros_like(values), where=totals != 0,
        )
    side = max(6.0, len(labels) * 0.45)
    figure, axes = plt.subplots(figsize=(side, max(5.0, side * 0.85)))
    sns.heatmap(
        values,
        annot=len(labels) <= 12,
        fmt=".2f" if normalised else "d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=axes,
    )
    axes.set_xlabel("Prediksi")
    axes.set_ylabel("Aktual")
    axes.set_title(title)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(out, dpi=150)
    plt.close(figure)
    return out


def render_model_confusion(
    model_dir: str | Path,
    labels: list[str],
    path: str | Path,
    *,
    split: str = "random_split",
) -> Path:
    """Render heatmap dari metrics.json model hasil training."""
    metrics_path = Path(model_dir) / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    matrix = metrics.get(split, {}).get("confusion_matrix")
    if not matrix:
        raise ValueError(f"confusion_matrix tidak ditemukan di {metrics_path}")
    return confusion_heatmap(matrix, labels, path)
