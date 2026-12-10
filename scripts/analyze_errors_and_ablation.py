"""Analisis huruf mirip & top-k (R11) dan ablasi parameter HOG (R8).

Contoh:
    python scripts/analyze_errors_and_ablation.py --dataset data/synthetic
    python scripts/analyze_errors_and_ablation.py \
        --manifest data/processed/metadata.csv --skip-ablation
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features.hog_extractor import extract_hog_features  # noqa: E402
from models.svm_trainer import train_svm  # noqa: E402
from preprocessing.dataset_loader import load_dataset  # noqa: E402
from preprocessing.image_processor import preprocess_image  # noqa: E402
from utils import load_config, set_global_seed  # noqa: E402

SIMILAR_GROUPS = (frozenset("AEMNST"), frozenset("RU"))
ERROR_RATE_THRESHOLD = 0.10
TOP_K_VALUES = (1, 2, 3)
PAIR_COLUMNS = ["true", "predicted", "count", "error_rate", "similar_group"]


def load_dataframe(args) -> pd.DataFrame:
    """Muat dataset dari folder (--dataset) atau CSV (--manifest)."""
    if args.manifest:
        df = pd.read_csv(args.manifest)
        if "path" in df.columns and "filepath" not in df.columns:
            df = df.rename(columns={"path": "filepath"})
        missing = {"filepath", "label"} - set(df.columns)
        if missing:
            raise SystemExit(f"Manifest kurang kolom: {sorted(missing)}")
        base = Path(args.manifest).parent
        df["filepath"] = df["filepath"].map(
            lambda p: p if Path(p).is_file() or Path(p).is_absolute()
            else str(base / p))
        return df
    df = load_dataset(Path(args.dataset), Path(args.dataset).name)
    if df.empty:
        raise SystemExit(f"Dataset kosong: {args.dataset}")
    return df


def split_data(df, test_size: float, seed: int):
    n_test = int(np.ceil(len(df) * test_size))
    n_classes = df["label"].nunique()
    if n_test < n_classes:
        raise SystemExit(
            f"test_size={n_test} lebih kecil dari jumlah kelas={n_classes}; "
            "tambah data atau perbesar --test-size")
    return train_test_split(df, test_size=test_size, stratify=df["label"],
                            random_state=seed)


def signer_column(df):
    if "signer_id" in df.columns and df["signer_id"].nunique() > 1:
        return df["signer_id"].to_numpy()
    return None


def build_features(filepaths, config) -> tuple:
    """Ekstraksi HOG untuk semua gambar; kembalikan (X, total_detik)."""
    start = time.perf_counter()
    features = []
    for path in filepaths:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Gambar tidak dapat dibaca: {path}")
        features.append(extract_hog_features(
            preprocess_image(image, config), config))
    return np.asarray(features, dtype=np.float32), time.perf_counter() - start


def confused_pairs_from_cm(cm, classes, threshold: float = ERROR_RATE_THRESHOLD):
    """Pasangan true->pred dengan error rate per kelas sebenarnya > threshold."""
    row_sums = cm.sum(axis=1, keepdims=True)
    rates = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float),
                      where=row_sums > 0)
    pairs = []
    for i, true_label in enumerate(classes):
        for j, pred_label in enumerate(classes):
            if i != j and rates[i, j] > threshold:
                pairs.append({
                    "true": str(true_label),
                    "predicted": str(pred_label),
                    "count": int(cm[i, j]),
                    "error_rate": round(float(rates[i, j]), 4),
                    "similar_group": any(
                        str(true_label) in group and str(pred_label) in group
                        for group in SIMILAR_GROUPS),
                })
    return sorted(pairs, key=lambda row: row["error_rate"], reverse=True)


def topk_accuracies(proba, y_true, classes, ks=TOP_K_VALUES) -> dict:
    """Akurasi top-k dari probabilitas; monoton naik terhadap k."""
    result = {}
    for k in ks:
        k_eff = min(k, proba.shape[1])
        top = np.argsort(proba, axis=1)[:, -k_eff:][:, ::-1]
        result[f"top{k}_accuracy"] = float(np.mean([
            str(y_true[i]) in {str(classes[j]) for j in top[i]}
            for i in range(len(y_true))]))
    return result


def plot_topk(topk: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"Top-{k}" for k in TOP_K_VALUES]
    values = [topk[f"top{k}_accuracy"] for k in TOP_K_VALUES]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, values, color="#4878CF")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Akurasi")
    ax.set_title("Top-1 vs Top-2 vs Top-3 Accuracy")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02,
                f"{value:.3f}", ha="center", va="bottom", fontsize=10)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_heatmap(cm, classes, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    size = max(8.0, len(classes) * 0.45)
    fig, ax = plt.subplots(figsize=(size, size))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label sebenarnya")
    ax.set_title("Confusion Matrix")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def analyze_errors(y_true, y_pred, proba, classes, best_params, cv_score,
                   results_dir: Path) -> dict:
    """Simpan confusion matrix, pasangan tertukar, dan analisis top-k."""
    results_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(
        results_dir / "confusion_matrix.csv", index_label="true_pred")

    pairs = confused_pairs_from_cm(cm, classes)
    pd.DataFrame(pairs, columns=PAIR_COLUMNS).to_csv(
        results_dir / "confused_pairs.csv", index=False)

    topk = topk_accuracies(proba, y_true, classes)
    pd.DataFrame([{"metric": key, "accuracy": value}
                  for key, value in topk.items()]).to_csv(
        results_dir / "topk_accuracy.csv", index=False)
    plot_topk(topk, results_dir / "topk_accuracy.png")
    plot_confusion_heatmap(cm, classes, results_dir / "confusion_matrix.png")

    summary = {
        "n_test": int(len(y_true)),
        "n_classes": len(classes),
        "topk_accuracy": topk,
        "best_params": best_params,
        "cv_score": cv_score,
        "confused_pairs": pairs,
        "similar_group_pairs": [pair for pair in pairs
                                if pair["similar_group"]],
    }
    (results_dir / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Top-1/Top-2/Top-3: {topk['top1_accuracy']:.4f} / "
          f"{topk['top2_accuracy']:.4f} / {topk['top3_accuracy']:.4f}")
    if pairs:
        print(f"Pasangan tertukar (error rate > {ERROR_RATE_THRESHOLD:.0%}):")
        for pair in pairs[:10]:
            marker = " [kelompok mirip]" if pair["similar_group"] else ""
            print(f"  {pair['true']} -> {pair['predicted']}: "
                  f"{pair['count']} frame, rate "
                  f"{pair['error_rate']:.1%}{marker}")
    else:
        print("Tidak ada pasangan dengan error rate > "
              f"{ERROR_RATE_THRESHOLD:.0%}")
    return summary


ABLATION_VARIANTS = {
    "pixels_per_cell": [(4, 4), (8, 8), (16, 16)],
    "orientations": [6, 9, 12],
    "block_norm": ["L2", "L2-Hys"],
}


def run_ablation(train_df, test_df, config, csv_path: Path) -> pd.DataFrame:
    """Ablasi satu parameter HOG pada satu waktu; hasil dicatat ke CSV."""
    signer_ids = signer_column(train_df)
    y_train = train_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()
    n_frames = len(train_df) + len(test_df)

    rows = []
    for param, values in ABLATION_VARIANTS.items():
        for value in values:
            variant = copy.deepcopy(config)
            variant["hog"][param] = value
            X_train, train_seconds = build_features(
                train_df["filepath"], variant)
            X_test, test_seconds = build_features(test_df["filepath"], variant)
            with tempfile.TemporaryDirectory() as tmp_dir:
                result = train_svm(X_train, y_train, variant,
                                   signer_ids=signer_ids,
                                   model_dir=tmp_dir)
            model = result["model"]
            durations = []
            for i in range(len(X_test)):
                start = time.perf_counter()
                model.predict(X_test[i:i + 1])
                durations.append((time.perf_counter() - start) * 1000.0)
            y_pred = model.predict(X_test)
            rows.append({
                "parameter": param,
                "value": str(value),
                "feature_dim": int(X_train.shape[1]),
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "macro_f1": round(float(f1_score(
                    y_test, y_pred, average="macro", zero_division=0)), 4),
                "extraction_ms_per_frame": round(
                    (train_seconds + test_seconds) / n_frames * 1000, 2),
                "inference_ms_per_frame": round(float(np.mean(durations)), 2),
                "cv_score": round(float(result["cv_score"]), 4),
                "best_params": str(result["best_params"]),
                "n_train": int(len(X_train)),
                "n_test": int(len(X_test)),
            })
            print(f"  {param}={value}: dim={rows[-1]['feature_dim']}, "
                  f"acc={rows[-1]['accuracy']}, extract="
                  f"{rows[-1]['extraction_ms_per_frame']} ms/frame, infer="
                  f"{rows[-1]['inference_ms_per_frame']} ms/frame")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analisis huruf mirip/top-k (R11) dan ablasi HOG (R8)")
    parser.add_argument("--dataset", default="data/synthetic")
    parser.add_argument("--manifest", default=None,
                        help="CSV dengan kolom filepath,label[,signer_id]")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-per-class", type=int, default=None,
                        help="Batasi gambar per kelas untuk uji cepat")
    parser.add_argument("--results-dir", default="outputs/metrics")
    parser.add_argument("--ablation-csv",
                        default="outputs/ablation_results.csv")
    parser.add_argument("--skip-analysis", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = config["seed"] if args.seed is None else args.seed
    set_global_seed(seed)

    df = load_dataframe(args)
    if args.max_per_class:
        group_keys = (["label", "signer_id"]
                      if "signer_id" in df.columns else "label")
        df = (df.groupby(group_keys, group_keys=False)
                .head(args.max_per_class).reset_index(drop=True))
    train_df, test_df = split_data(df, args.test_size, seed)
    print(f"Data: {len(train_df)} train / {len(test_df)} test, "
          f"{df['label'].nunique()} kelas, seed {seed}")

    if not args.skip_analysis:
        X_train, _ = build_features(train_df["filepath"], config)
        X_test, _ = build_features(test_df["filepath"], config)
        result = train_svm(X_train, train_df["label"].to_numpy(), config,
                           signer_ids=signer_column(train_df))
        model = result["model"]
        print(f"Model: best_params={result['best_params']}, "
              f"cv_score={result['cv_score']:.4f}")
        analyze_errors(test_df["label"].to_numpy(), model.predict(X_test),
                       model.predict_proba(X_test), list(model.classes_),
                       result["best_params"], result["cv_score"],
                       Path(args.results_dir))

    if not args.skip_ablation:
        print("Ablasi HOG (satu parameter diganti pada satu waktu):")
        run_ablation(train_df, test_df, config, Path(args.ablation_csv))
        print(f"Hasil ablasi disimpan: {args.ablation_csv}")


if __name__ == "__main__":
    main()
