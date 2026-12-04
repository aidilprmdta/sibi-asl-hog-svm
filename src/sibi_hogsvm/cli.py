"""Command-line entry points for manifest validation and HOG-SVM training."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.model_selection import LeaveOneGroupOut

from .config import Config
from .data.manifest import ManifestError, read_manifest
from .evaluate import classification_metrics
from .features import extract_hog
from .preprocess import to_gray_square
from .train import fit_with_grid


def _load_features(rows: list[dict[str, str]], cfg: Config):
    X_rows = []
    y_rows = []
    groups = []
    for row in rows:
        image = cv2.imread(row["path"], cv2.IMREAD_UNCHANGED)
        gray = to_gray_square(image, cfg.preprocess.size)
        X_rows.append(extract_hog(gray, cfg.hog))
        y_rows.append(row["label"])
        groups.append(row["signer_id"])
    return (np.asarray(X_rows, dtype=np.float32),
            np.asarray(y_rows),
            np.asarray(groups))


def _command_ingest(args: argparse.Namespace) -> int:
    try:
        rows = read_manifest(args.manifest)
    except ManifestError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    counts = Counter(row["label"] for row in rows)
    signers = Counter(row["signer_id"] for row in rows)
    print(f"Valid: {len(rows)} gambar")
    print(f"Kelas: {len(counts)}")
    print(f"Penutur: {len(signers)}")
    return 0


def _command_train(args: argparse.Namespace) -> int:
    cfg = Config.from_yaml(args.config)
    try:
        rows = read_manifest(args.manifest)
    except ManifestError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.cache:
        cache_dir = Path(args.cache)
        x_files = sorted(cache_dir.glob("*_X.npy"))
        if not x_files:
            print(f"ERROR: cache HOG tidak ditemukan di {cache_dir}",
                  file=sys.stderr)
            return 2
        stem = x_files[-1].name[:-6]
        X = np.load(x_files[-1])
        y = np.load(cache_dir / f"{stem}_y.npy")
        groups = np.load(cache_dir / f"{stem}_groups.npy")
    else:
        X, y, groups = _load_features(rows, cfg)
    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=cfg.split.test_size,
        stratify=y, random_state=cfg.seed,
    )
    model, best_params, cv_score = fit_with_grid(
        X[train_idx], y[train_idx], groups[train_idx],
        cfg.svm.grid, cfg.split.inner_cv_splits, cfg.seed,
        cfg.svm.class_weight,
    )
    pred = model.predict(X[test_idx])
    metrics = classification_metrics(y[test_idx], pred)
    metrics["random_split_cv_macro_f1"] = float(cv_score)

    loso_scores = []
    unique_groups = np.unique(groups)
    if len(unique_groups) >= 2:
        for train_idx_loso, test_idx_loso in LeaveOneGroupOut().split(
                X, y, groups):
            loso_model, _, loso_cv_score = fit_with_grid(
                X[train_idx_loso], y[train_idx_loso],
                groups[train_idx_loso], cfg.svm.grid,
                cfg.split.inner_cv_splits, cfg.seed, cfg.svm.class_weight,
            )
            loso_pred = loso_model.predict(X[test_idx_loso])
            loso_metrics = classification_metrics(
                y[test_idx_loso], loso_pred
            )
            loso_scores.append({
                "accuracy": loso_metrics["accuracy"],
                "macro_f1": loso_metrics["macro_f1"],
                "cv_macro_f1": float(loso_cv_score),
                "test_signer_ids": sorted(set(groups[test_idx_loso].tolist())),
            })

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output / "model.joblib")
    config_payload = {
        "model_id": cfg.serve.model_id,
        "seed": cfg.seed,
        "labels": cfg.labels,
        "preprocess": cfg.preprocess.model_dump(),
        "hog": cfg.hog.model_dump(),
        "svm": {
            "kernel": cfg.svm.kernel,
            "best_params": best_params,
            "class_weight": cfg.svm.class_weight,
        },
    }
    (output / "config.json").write_text(
        json.dumps(config_payload, indent=2), encoding="utf-8"
    )
    (output / "metrics.json").write_text(
        json.dumps({
            "random_split": metrics,
            "leave_one_signer_out_accuracy": (
                float(np.mean([fold["accuracy"] for fold in loso_scores]))
                if loso_scores else None
            ),
            "leave_one_signer_out": loso_scores,
            "trained_samples": len(train_idx),
            "test_samples": len(test_idx),
        }, indent=2), encoding="utf-8"
    )
    print(f"Model disimpan: {output / 'model.joblib'}")
    print(json.dumps(metrics, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sibi-hogsvm")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Validasi manifest dataset")
    ingest.add_argument("manifest")
    ingest.set_defaults(func=_command_ingest)

    train = sub.add_parser("train", help="Latih model HOG-SVM")
    train.add_argument("--manifest", required=True)
    train.add_argument("--config", default="configs/default.yaml")
    train.add_argument("--output", default="artifacts/models/hogsvm-sibi-64-v1")
    train.add_argument("--cache", default=None,
                       help="Folder cache HOG (.npy)")
    train.set_defaults(func=_command_train)

    api = sub.add_parser("api", help="Jalankan API FastAPI")
    api.add_argument("--host", default="127.0.0.1")
    api.add_argument("--port", type=int, default=8000)
    api.add_argument("--reload", action="store_true")
    api.add_argument("--model", default="artifacts/models/hogsvm-sibi-64-v1/model.joblib")
    api.add_argument("--config", default="configs/default.yaml")
    api.set_defaults(func=_command_api)
    return parser


def _command_api(args: argparse.Namespace) -> int:
    import uvicorn
    from .api.main import create_app
    from .inference import Predictor

    cfg = Config.from_yaml(args.config)
    model_path = Path(args.model)
    predictor = Predictor(model_path, cfg.labels) if model_path.is_file() else None
    uvicorn.run(create_app(cfg, predictor=predictor),
                host=args.host, port=args.port, reload=args.reload)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
