"""Command-line entry points for manifest validation and HOG-SVM training."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import typer
from sklearn.model_selection import LeaveOneGroupOut, train_test_split

from .augmentation import augment_image
from .config import Config
from .data import validate
from .data.manifest import (
    ManifestError,
    manifest_fingerprint,
    read_manifest,
)
from .data.splits import check_content_leakage, check_leakage
from .evaluate import (
    classification_metrics,
    similar_sign_mistakes,
    topk_label_accuracy,
)
from .experiments import append_results_row, cross_dataset_metrics
from .features import extract_hog
from .preprocess import preprocess_image
from .train import fit_with_grid, make_knn_pipeline, save_artifacts


def _load_features(rows: list[dict[str, str]], cfg: Config):
    X_rows = []
    y_rows = []
    groups = []
    for row in rows:
        image = cv2.imread(row["path"], cv2.IMREAD_UNCHANGED)
        gray = preprocess_image(image, cfg.preprocess)
        X_rows.append(extract_hog(gray, cfg.hog))
        y_rows.append(row["label"])
        groups.append(row["signer_id"])
    return (np.asarray(X_rows, dtype=np.float32),
            np.asarray(y_rows),
            np.asarray(groups))


def _training_data(rows, cfg, X, y, groups, indices):
    train_X = X[indices]
    train_y = y[indices]
    train_groups = groups[indices]
    if not cfg.augmentation.enabled:
        return train_X, train_y, train_groups

    augmented_X = []
    augmented_y = []
    augmented_groups = []
    for index in indices:
        image = cv2.imread(rows[int(index)]["path"], cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(
                f"Gambar tidak dapat dibaca: {rows[int(index)]['path']}"
            )
        for copy_index in range(cfg.augmentation.copies):
            seed = cfg.seed + int(index) * 1000 + copy_index
            augmented = augment_image(
                image,
                seed,
                cfg.augmentation.max_rotation_deg,
                cfg.augmentation.max_translation_px,
                cfg.augmentation.horizontal_flip,
            )
            gray = preprocess_image(augmented, cfg.preprocess)
            augmented_X.append(extract_hog(gray, cfg.hog))
            augmented_y.append(y[int(index)])
            augmented_groups.append(groups[int(index)])
    if augmented_X:
        train_X = np.concatenate(
            (train_X, np.asarray(augmented_X, dtype=np.float32))
        )
        train_y = np.concatenate((train_y, np.asarray(augmented_y)))
        train_groups = np.concatenate(
            (train_groups, np.asarray(augmented_groups))
        )
    return train_X, train_y, train_groups


def _validate_label_coverage(rows, cfg, description):
    observed = {row["label"] for row in rows}
    missing = sorted(set(cfg.labels) - observed)
    if missing:
        raise ValueError(
            f"{description} tidak mencakup semua 24 label; "
            f"label hilang: {', '.join(missing)}"
        )


def _check_disjoint_manifests(train_rows, test_rows):
    train_paths = [row["path"] for row in train_rows]
    test_paths = [row["path"] for row in test_rows]
    check_leakage(train_paths, test_paths)
    check_content_leakage(train_paths, test_paths)


def _benchmark_rows(model, rows, cfg):
    durations = []
    for row in rows:
        start = time.perf_counter()
        image = cv2.imread(row["path"], cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Gambar tidak dapat dibaca: {row['path']}")
        gray = preprocess_image(image, cfg.preprocess)
        feature = extract_hog(gray, cfg.hog).reshape(1, -1)
        model.predict(feature)
        durations.append((time.perf_counter() - start) * 1000.0)
    ordered = sorted(durations)
    p95_index = min(len(ordered) - 1, int(np.ceil(0.95 * len(ordered))) - 1)
    return {
        "mean_ms": float(np.mean(ordered)),
        "p95_ms": float(ordered[p95_index]),
    }


def _command_ingest(args: argparse.Namespace) -> int:
    return validate.main([args.manifest])


def _command_train(args: argparse.Namespace) -> int:
    cfg = Config.from_yaml(args.config)
    try:
        rows = read_manifest(args.manifest)
    except ManifestError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    _validate_label_coverage(rows, cfg, "Manifest training")
    # Provenance: config.json mencatat dataset asal manifest, bukan default.
    cfg.serve.trained_on = sorted({row["dataset"] for row in rows})

    if args.cache:
        cache_dir = Path(args.cache)
        hog_payload = json.dumps({
            "preprocess": cfg.preprocess.model_dump(),
            "hog": cfg.hog.model_dump(),
        }, sort_keys=True)
        config_hash = hashlib.sha256(
            hog_payload.encode("utf-8")
        ).hexdigest()[:12]
        stem = f"hog_{cfg.preprocess.size}_{config_hash}"
        x_path = cache_dir / f"{stem}_X.npy"
        y_path = cache_dir / f"{stem}_y.npy"
        groups_path = cache_dir / f"{stem}_groups.npy"
        metadata_path = cache_dir / f"{stem}_config.json"
        if not all(path.is_file() for path in (
            x_path, y_path, groups_path, metadata_path
        )):
            print(f"ERROR: cache HOG tidak ditemukan di {cache_dir}",
                  file=sys.stderr)
            return 2
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            metadata.get("config_hash") != config_hash
            or metadata.get("manifest_hash") != manifest_fingerprint(rows)
            or metadata.get("rows") != len(rows)
        ):
            print(
                "ERROR: cache HOG tidak cocok dengan manifest/config saat ini",
                file=sys.stderr,
            )
            return 2
        X = np.load(x_path, allow_pickle=False)
        y = np.load(y_path, allow_pickle=False)
        groups = np.load(groups_path, allow_pickle=False)
        if len(X) != len(rows) or len(y) != len(rows) or len(groups) != len(rows):
            print("ERROR: jumlah baris cache HOG tidak valid", file=sys.stderr)
            return 2
    else:
        X, y, groups = _load_features(rows, cfg)
    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=cfg.split.test_size,
        stratify=y, random_state=cfg.seed,
    )
    train_X, train_y, train_groups = _training_data(
        rows, cfg, X, y, groups, train_idx
    )
    model, best_params, cv_score = fit_with_grid(
        train_X, train_y, train_groups,
        cfg.svm.grid, cfg.split.inner_cv_splits, cfg.seed,
        cfg.svm.class_weight, kernel=cfg.svm.kernel,
    )
    pred = model.predict(X[test_idx])
    metrics = classification_metrics(y[test_idx], pred, labels=cfg.labels)
    metrics["random_split_cv_macro_f1"] = float(cv_score)
    scores = model.predict_proba(X[test_idx])
    metrics["top3_accuracy"] = topk_label_accuracy(
        scores, y[test_idx], model.classes_, k=3
    )
    metrics["similar_sign_mistakes"] = similar_sign_mistakes(
        y[test_idx], pred
    )
    benchmark = _benchmark_rows(
        model, [rows[int(index)] for index in test_idx], cfg
    )

    loso_scores = []
    unique_groups = np.unique(groups)
    if len(unique_groups) >= 2:
        for train_idx_loso, test_idx_loso in LeaveOneGroupOut().split(
                X, y, groups):
            _check_disjoint_manifests(
                [rows[int(index)] for index in train_idx_loso],
                [rows[int(index)] for index in test_idx_loso],
            )
            loso_model, _, loso_cv_score = fit_with_grid(
                *_training_data(
                    rows, cfg, X, y, groups, train_idx_loso
                ),
                cfg.svm.grid,
                cfg.split.inner_cv_splits, cfg.seed, cfg.svm.class_weight,
                kernel=cfg.svm.kernel,
            )
            loso_pred = loso_model.predict(X[test_idx_loso])
            loso_metrics = classification_metrics(
                y[test_idx_loso], loso_pred, labels=cfg.labels
            )
            loso_scores_data = loso_model.predict_proba(
                X[test_idx_loso]
            )
            loso_metrics["top3_accuracy"] = topk_label_accuracy(
                loso_scores_data,
                y[test_idx_loso],
                loso_model.classes_,
                k=3,
            )
            loso_metrics["similar_sign_mistakes"] = similar_sign_mistakes(
                y[test_idx_loso], loso_pred
            )
            loso_benchmark = _benchmark_rows(
                loso_model,
                [rows[int(index)] for index in test_idx_loso],
                cfg,
            )
            loso_scores.append({
                "metrics": loso_metrics,
                "accuracy": loso_metrics["accuracy"],
                "macro_f1": loso_metrics["macro_f1"],
                "top3_accuracy": loso_metrics["top3_accuracy"],
                "cv_macro_f1": float(loso_cv_score),
                "benchmark": loso_benchmark,
                "test_signer_ids": sorted(set(groups[test_idx_loso].tolist())),
            })

    output = Path(args.output)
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
    output = save_artifacts(output, model, cfg, best_params, {
        "random_split": metrics,
        "trained_on": sorted({str(row["dataset"]) for row in rows}),
        "manifest": str(Path(args.manifest).resolve()),
        "trained_samples": len(train_idx),
        "test_samples": len(test_idx),
        "cv_macro_f1": float(cv_score),
        "best_params": best_params,
        "augmentation": cfg.augmentation.model_dump(),
        "leave_one_signer_out_accuracy": (
            float(np.mean([fold["accuracy"] for fold in loso_scores]))
            if loso_scores else None
        ),
        "leave_one_signer_out_top3_accuracy": (
            float(np.mean([fold["top3_accuracy"] for fold in loso_scores]))
            if loso_scores else None
        ),
        "leave_one_signer_out_accuracy_std": (
            float(np.std([fold["accuracy"] for fold in loso_scores]))
            if loso_scores else None
        ),
        "leave_one_signer_out_macro_f1_std": (
            float(np.std([fold["macro_f1"] for fold in loso_scores]))
            if loso_scores else None
        ),
        "leave_one_signer_out_top3_accuracy_std": (
            float(np.std([
                fold["top3_accuracy"] for fold in loso_scores
            ]))
            if loso_scores else None
        ),
        "benchmark": benchmark,
        "loso_available": bool(loso_scores),
        "loso_unavailable_reason": (
            None if loso_scores else
            "Tidak ada setidaknya dua signer_id berbeda."
        ),
        "leave_one_signer_out": loso_scores,
        "trained_samples": len(train_idx),
        "test_samples": len(test_idx),
    })
    append_results_row(
        "artifacts/reports/results.csv",
        dataset=",".join(sorted(set(str(row["dataset"]) for row in rows))),
        scenario="random",
        config=config_payload,
        accuracy=metrics["accuracy"],
        macro_f1=metrics["macro_f1"],
        top3_accuracy=metrics["top3_accuracy"],
        mean_ms=benchmark["mean_ms"],
        p95_ms=benchmark["p95_ms"],
        seed=cfg.seed,
    )
    if loso_scores:
        append_results_row(
            "artifacts/reports/results.csv",
            dataset=",".join(sorted(set(str(row["dataset"]) for row in rows))),
            scenario="loso",
            config=config_payload,
            accuracy=float(np.mean([fold["accuracy"] for fold in loso_scores]),
                           ),
            macro_f1=float(np.mean([fold["macro_f1"] for fold in loso_scores]),
                           ),
            top3_accuracy=float(
                np.mean([fold["top3_accuracy"] for fold in loso_scores])
            ),
            mean_ms=float(np.mean([
                fold["benchmark"]["mean_ms"] for fold in loso_scores
            ])),
            p95_ms=float(np.mean([
                fold["benchmark"]["p95_ms"] for fold in loso_scores
            ])),
            seed=cfg.seed,
        )
    print(f"Model disimpan: {output / 'model.joblib'}")
    print(json.dumps(metrics, indent=2))
    return 0


def _run(handler, **kwargs) -> None:
    raise typer.Exit(handler(argparse.Namespace(**kwargs)))


app = typer.Typer(add_completion=False, help="SIBI/ASL HOG-SVM CLI")


@app.command()
def ingest(manifest: Path) -> None:
    """Validasi manifest dataset."""
    raise typer.Exit(validate.main([str(manifest)]))


@app.command()
def train(
    manifest: Path = typer.Option(..., "--manifest"),
    config: Path = typer.Option(Path("configs/default.yaml"), "--config"),
    output: Path = typer.Option(
        Path("artifacts/models/hogsvm-sibi-64-v1"), "--output"
    ),
    cache: str = typer.Option(None, "--cache", help="Folder cache HOG (.npy)"),
) -> None:
    """Latih model HOG-SVM."""
    _run(
        _command_train,
        manifest=str(manifest),
        config=str(config),
        output=str(output),
        cache=cache,
    )


def _evaluate(manifest: Path, config: Path, dataset: str, seeds: str,
              results: Path) -> None:
    _run(
        _command_evaluate,
        manifest=str(manifest),
        config=str(config),
        dataset=dataset,
        seeds=[int(value) for value in seeds.replace(",", " ").split()],
        results=str(results),
    )


@app.command("eval")
def eval_command(
    manifest: Path = typer.Option(..., "--manifest"),
    config: Path = typer.Option(Path("configs/default.yaml"), "--config"),
    dataset: str = typer.Option("dataset", "--dataset"),
    seeds: str = typer.Option("42 43 44", "--seeds"),
    results: Path = typer.Option(
        Path("artifacts/reports/results.csv"), "--results"
    ),
) -> None:
    """Evaluasi random/LOSO berulang dengan beberapa seed."""
    _evaluate(manifest, config, dataset, seeds, results)


@app.command("evaluate")
def evaluate_command(
    manifest: Path = typer.Option(..., "--manifest"),
    config: Path = typer.Option(Path("configs/default.yaml"), "--config"),
    dataset: str = typer.Option("dataset", "--dataset"),
    seeds: str = typer.Option("42 43 44", "--seeds"),
    results: Path = typer.Option(
        Path("artifacts/reports/results.csv"), "--results"
    ),
) -> None:
    """Alias `eval` (kompatibel dengan Makefile/README)."""
    _evaluate(manifest, config, dataset, seeds, results)


@app.command()
def report(
    results: Path = typer.Option(
        Path("artifacts/reports/results.csv"), "--results"
    ),
    model_dir: Path = typer.Option(
        Path("artifacts/models/hogsvm-sibi-64-v1"), "--model-dir"
    ),
    config: Path = typer.Option(Path("configs/default.yaml"), "--config"),
    output: Path = typer.Option(
        Path("artifacts/reports/confusion_matrix.png"), "--output"
    ),
) -> None:
    """Tulis ringkasan mean ± std dan heatmap confusion matrix."""
    from . import report as report_module

    cfg = Config.from_yaml(config)
    written = []
    if (model_dir / "metrics.json").is_file():
        written.append(
            report_module.render_model_confusion(model_dir, cfg.labels, output)
        )
    if results.is_file():
        written.append(report_module.write_summary(results))
    if not written:
        typer.echo("Tidak ada artefak untuk dilaporkan.", err=True)
        raise typer.Exit(2)
    for path in written:
        typer.echo(f"Ditulis: {path}")


@app.command()
def api(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
    reload: bool = typer.Option(False, "--reload"),
    model: Path = typer.Option(
        Path("artifacts/models/hogsvm-sibi-64-v1/model.joblib"), "--model"
    ),
    config: Path = typer.Option(Path("configs/default.yaml"), "--config"),
) -> None:
    """Jalankan API FastAPI."""
    _run(
        _command_api,
        host=host,
        port=port,
        reload=reload,
        model=str(model),
        config=str(config),
    )


@app.command()
def baseline_knn(
    train_manifest: Path = typer.Option(..., "--train-manifest"),
    test_manifest: Path = typer.Option(..., "--test-manifest"),
    config: Path = typer.Option(Path("configs/default.yaml"), "--config"),
    dataset: str = typer.Option("cross", "--dataset"),
    neighbors: int = typer.Option(5, "--neighbors"),
    results: Path = typer.Option(
        Path("artifacts/reports/results.csv"), "--results"
    ),
) -> None:
    """Evaluasi baseline HOG+KNN lintas dataset."""
    _run(
        _command_baseline,
        train_manifest=str(train_manifest),
        test_manifest=str(test_manifest),
        config=str(config),
        dataset=dataset,
        neighbors=neighbors,
        results=str(results),
    )


@app.command()
def cross(
    train_manifest: Path = typer.Option(..., "--train-manifest"),
    test_manifest: Path = typer.Option(..., "--test-manifest"),
    train_dataset: str = typer.Option("train", "--train-dataset"),
    test_dataset: str = typer.Option("test", "--test-dataset"),
    config: Path = typer.Option(Path("configs/default.yaml"), "--config"),
    results: Path = typer.Option(
        Path("artifacts/reports/results.csv"), "--results"
    ),
) -> None:
    """Evaluasi transfer HOG-SVM antar dataset."""
    _run(
        _command_cross,
        train_manifest=str(train_manifest),
        test_manifest=str(test_manifest),
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        config=str(config),
        results=str(results),
    )


@app.command()
def ablate(
    manifest: Path = typer.Option(..., "--manifest"),
    config: Path = typer.Option(Path("configs/default.yaml"), "--config"),
    dataset: str = typer.Option("synthetic", "--dataset"),
    results: Path = typer.Option(
        Path("artifacts/reports/results.csv"), "--results"
    ),
) -> None:
    """Jalankan ablasi parameter HOG."""
    _run(
        _command_ablate,
        manifest=str(manifest),
        config=str(config),
        dataset=dataset,
        results=str(results),
    )


@app.command()
def baseline_cnn(
    train_manifest: Path = typer.Option(..., "--train-manifest"),
    test_manifest: Path = typer.Option(..., "--test-manifest"),
    train_dataset: str = typer.Option("train", "--train-dataset"),
    test_dataset: str = typer.Option("test", "--test-dataset"),
    config: Path = typer.Option(Path("configs/default.yaml"), "--config"),
    architecture: str = typer.Option("alexnet", "--architecture"),
    epochs: int = typer.Option(10, "--epochs"),
    results: Path = typer.Option(
        Path("artifacts/reports/results.csv"), "--results"
    ),
) -> None:
    """Fine-tuning VGG-16/AlexNet sebagai pembanding (opsional)."""
    _run(
        _command_baseline_cnn,
        train_manifest=str(train_manifest),
        test_manifest=str(test_manifest),
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        config=str(config),
        architecture=architecture,
        epochs=epochs,
        results=str(results),
    )


def _command_api(args: argparse.Namespace) -> int:
    import uvicorn

    from .api.main import create_app
    from .inference import Predictor

    cfg = Config.from_yaml(args.config)
    model_path = Path(args.model)
    predictor = None
    if model_path.is_file():
        try:
            predictor = Predictor(model_path, cfg.labels)
        except Exception as exc:
            print(
                f"PERINGATAN: model tidak dapat dimuat ({type(exc).__name__}); "
                "API berjalan tanpa model.",
                file=sys.stderr,
            )
    else:
        print(
            f"PERINGATAN: file model tidak ditemukan: {model_path}",
            file=sys.stderr,
        )
    uvicorn.run(create_app(cfg, predictor=predictor),
                host=args.host, port=args.port, reload=args.reload)
    return 0


def _command_baseline(args: argparse.Namespace) -> int:
    cfg = Config.from_yaml(args.config)
    try:
        train_rows = read_manifest(args.train_manifest)
        test_rows = read_manifest(args.test_manifest)
    except ManifestError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    _validate_label_coverage(train_rows, cfg, "Manifest train")
    _validate_label_coverage(test_rows, cfg, "Manifest test")
    _check_disjoint_manifests(train_rows, test_rows)
    train_X, train_y, train_groups = _load_features(train_rows, cfg)
    test_X, test_y, _ = _load_features(test_rows, cfg)
    train_X, train_y, _ = _training_data(
        train_rows, cfg, train_X, train_y, train_groups,
        np.arange(len(train_y)),
    )
    model = make_knn_pipeline(args.neighbors)
    model.fit(train_X, train_y)
    pred = model.predict(test_X)
    metrics = classification_metrics(test_y, pred, labels=cfg.labels)
    metrics["similar_sign_mistakes"] = similar_sign_mistakes(test_y, pred)
    knn_scores = model.predict_proba(test_X)
    top3 = topk_label_accuracy(knn_scores, test_y, model.classes_, k=3)
    benchmark = _benchmark_rows(model, test_rows, cfg)
    output = append_results_row(
        args.results,
        dataset=args.dataset,
        scenario="cross",
        config={
            "baseline": "hog_knn",
            "neighbors": args.neighbors,
            "hog": cfg.hog.model_dump(),
        },
        accuracy=metrics["accuracy"],
        macro_f1=metrics["macro_f1"],
        top3_accuracy=top3,
        mean_ms=benchmark["mean_ms"],
        p95_ms=benchmark["p95_ms"],
        seed=cfg.seed,
    )
    print(json.dumps({"run_id": output, "metrics": metrics}, indent=2))
    return 0


def _command_cross(args: argparse.Namespace) -> int:
    cfg = Config.from_yaml(args.config)
    try:
        train_rows = read_manifest(args.train_manifest)
        test_rows = read_manifest(args.test_manifest)
    except ManifestError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    _validate_label_coverage(train_rows, cfg, "Manifest train")
    _validate_label_coverage(test_rows, cfg, "Manifest test")
    _check_disjoint_manifests(train_rows, test_rows)
    train_X, train_y, train_groups = _load_features(train_rows, cfg)
    test_X, test_y, _ = _load_features(test_rows, cfg)
    train_X, train_y, train_groups = _training_data(
        train_rows, cfg, train_X, train_y, train_groups,
        np.arange(len(train_y)),
    )
    model, best_params, cv_score = fit_with_grid(
        train_X, train_y, train_groups, cfg.svm.grid,
        cfg.split.inner_cv_splits, cfg.seed, cfg.svm.class_weight,
        kernel=cfg.svm.kernel,
    )
    metrics = cross_dataset_metrics(
        model, train_X, train_y, test_X, test_y, cfg.labels, fit=False
    )
    metrics["similar_sign_mistakes"] = similar_sign_mistakes(
        test_y, model.predict(test_X)
    )
    benchmark = _benchmark_rows(model, test_rows, cfg)
    run_id = append_results_row(
        args.results,
        dataset=f"{args.train_dataset}->{args.test_dataset}",
        scenario="cross",
        config={
            "hog": cfg.hog.model_dump(),
            "svm": {"kernel": cfg.svm.kernel, "best_params": best_params},
        },
        accuracy=metrics["accuracy"],
        macro_f1=metrics["macro_f1"],
        top3_accuracy=metrics["top3_accuracy"],
        mean_ms=benchmark["mean_ms"],
        p95_ms=benchmark["p95_ms"],
        seed=cfg.seed,
    )
    metrics["cv_macro_f1"] = float(cv_score)
    print(json.dumps({"run_id": run_id, "metrics": metrics}, indent=2))
    return 0


def _command_ablate(args: argparse.Namespace) -> int:
    cfg = Config.from_yaml(args.config)
    try:
        rows = read_manifest(args.manifest)
    except ManifestError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    _validate_label_coverage(rows, cfg, "Manifest ablasi")

    variants = [
        ("orientations_12", {"orientations": 12}),
        ("pixels_per_cell_4", {"pixels_per_cell": [4, 4]}),
        ("pixels_per_cell_16", {"pixels_per_cell": [16, 16]}),
        ("cells_per_block_1", {"cells_per_block": [1, 1]}),
        ("block_norm_l1", {"block_norm": "L1"}),
    ]
    experiment_rows = []
    for name, changes in variants:
        variant_cfg = cfg.model_copy(deep=True)
        for key, value in changes.items():
            setattr(variant_cfg.hog, key, value)
        X, y, groups = _load_features(rows, variant_cfg)
        train_idx, test_idx = train_test_split(
            np.arange(len(y)), test_size=cfg.split.test_size,
            stratify=y, random_state=cfg.seed,
        )
        train_X, train_y, train_groups = _training_data(
            rows, variant_cfg, X, y, groups, train_idx
        )
        model, best_params, cv_score = fit_with_grid(
            train_X, train_y, train_groups,
            cfg.svm.grid, cfg.split.inner_cv_splits, cfg.seed,
            cfg.svm.class_weight, kernel=cfg.svm.kernel,
        )
        pred = model.predict(X[test_idx])
        metrics = classification_metrics(
            y[test_idx], pred, labels=cfg.labels
        )
        scores = model.predict_proba(X[test_idx])
        top3 = topk_label_accuracy(
            scores, y[test_idx], model.classes_, k=3
        )
        benchmark = _benchmark_rows(
            model, [rows[int(index)] for index in test_idx], variant_cfg
        )
        run_id = append_results_row(
            args.results,
            dataset=args.dataset,
            scenario=f"ablation_{name}",
            config={
                "hog": variant_cfg.hog.model_dump(),
                "svm": {"kernel": cfg.svm.kernel, "best_params": best_params},
            },
            accuracy=metrics["accuracy"],
            macro_f1=metrics["macro_f1"],
            top3_accuracy=top3,
            mean_ms=benchmark["mean_ms"],
            p95_ms=benchmark["p95_ms"],
            seed=cfg.seed,
        )
        experiment_rows.append({
            "run_id": run_id,
            "variant": name,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "top3_accuracy": top3,
            "cv_macro_f1": float(cv_score),
            "similar_sign_mistakes": similar_sign_mistakes(
                y[test_idx], pred
            ),
        })
    print(json.dumps(experiment_rows, indent=2))
    return 0


def _command_baseline_cnn(args: argparse.Namespace) -> int:
    cfg = Config.from_yaml(args.config)
    try:
        train_rows = read_manifest(args.train_manifest)
        test_rows = read_manifest(args.test_manifest)
    except ManifestError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    _validate_label_coverage(train_rows, cfg, "Manifest train")
    _validate_label_coverage(test_rows, cfg, "Manifest test")
    _check_disjoint_manifests(train_rows, test_rows)
    from .cnn_baseline import train_cnn_baseline

    try:
        result = train_cnn_baseline(
            [row["path"] for row in train_rows],
            [row["label"] for row in train_rows],
            [row["path"] for row in test_rows],
            [row["label"] for row in test_rows],
            cfg.labels,
            image_size=cfg.preprocess.size,
            architecture=args.architecture,
            epochs=args.epochs,
            seed=cfg.seed,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    run_id = append_results_row(
        args.results,
        dataset=f"{args.train_dataset}->{args.test_dataset}",
        scenario="cross",
        config={"baseline": "small_cnn", "epochs": args.epochs},
        accuracy=result.accuracy,
        macro_f1=result.macro_f1,
        top3_accuracy=result.top3_accuracy,
        mean_ms=result.mean_ms,
        p95_ms=result.p95_ms,
        seed=cfg.seed,
    )
    cnn_metrics = classification_metrics(
        np.asarray([row["label"] for row in test_rows]),
        np.asarray(result.top1_predictions),
        labels=cfg.labels,
    )
    print(json.dumps({
        "run_id": run_id,
        "metrics": cnn_metrics,
        "top3_accuracy": result.top3_accuracy,
        "top3_accuracy": result.top3_accuracy,
        "mean_ms": result.mean_ms,
        "p95_ms": result.p95_ms,
        "architecture": result.architecture,
        "epochs": result.epochs,
        "device": result.device,
    }, indent=2))
    return 0


def _evaluate_model(model, X, y, rows, cfg):
    prediction = model.predict(X)
    metrics = classification_metrics(y, prediction, labels=cfg.labels)
    scores = model.predict_proba(X)
    metrics["top3_accuracy"] = topk_label_accuracy(
        scores, y, model.classes_, k=3
    )
    metrics["similar_sign_mistakes"] = similar_sign_mistakes(y, prediction)
    metrics["benchmark"] = _benchmark_rows(model, rows, cfg)
    return metrics


def _summarize(values):
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
    }


def _command_evaluate(args: argparse.Namespace) -> int:
    cfg = Config.from_yaml(args.config)
    try:
        rows = read_manifest(args.manifest)
    except ManifestError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    _validate_label_coverage(rows, cfg, "Manifest evaluasi")
    X, y, groups = _load_features(rows, cfg)
    report = {"random": [], "loso": []}

    for seed in args.seeds:
        seed_cfg = cfg.model_copy(deep=True)
        seed_cfg.seed = seed
        train_idx, test_idx = train_test_split(
            np.arange(len(y)),
            test_size=cfg.split.test_size,
            stratify=y,
            random_state=seed,
        )
        train_X, train_y, train_groups = _training_data(
            rows, seed_cfg, X, y, groups, train_idx
        )
        model, best_params, cv_score = fit_with_grid(
            train_X,
            train_y,
            train_groups,
            cfg.svm.grid,
            cfg.split.inner_cv_splits,
            seed,
            cfg.svm.class_weight,
            kernel=cfg.svm.kernel,
        )
        random_metrics = _evaluate_model(
            model,
            X[test_idx],
            y[test_idx],
            [rows[int(index)] for index in test_idx],
            cfg,
        )
        random_metrics["cv_macro_f1"] = float(cv_score)
        random_metrics["seed"] = seed
        report["random"].append(random_metrics)
        append_results_row(
            args.results,
            dataset=(
                args.dataset if args.dataset != "dataset"
                else ",".join(sorted({row["dataset"] for row in rows}))
            ),
            scenario="random",
            config={
                "hog": cfg.hog.model_dump(),
                "svm": {"kernel": cfg.svm.kernel, "best_params": best_params},
            },
            accuracy=random_metrics["accuracy"],
            macro_f1=random_metrics["macro_f1"],
            top3_accuracy=random_metrics["top3_accuracy"],
            mean_ms=random_metrics["benchmark"]["mean_ms"],
            p95_ms=random_metrics["benchmark"]["p95_ms"],
            seed=seed,
        )

        fold_metrics = []
        if len(np.unique(groups)) >= 2:
            for fold_train, fold_test in LeaveOneGroupOut().split(X, y, groups):
                train_signers = set(groups[fold_train])
                test_signers = set(groups[fold_test])
                if not train_signers.isdisjoint(test_signers):
                    raise ValueError("Signer leakage terdeteksi pada fold LOSO")
                _check_disjoint_manifests(
                    [rows[int(index)] for index in fold_train],
                    [rows[int(index)] for index in fold_test],
                )
                fold_model_X, fold_model_y, fold_model_groups = _training_data(
                    rows, seed_cfg, X, y, groups, fold_train
                )
                fold_model, fold_params, fold_cv = fit_with_grid(
                    fold_model_X,
                    fold_model_y,
                    fold_model_groups,
                    cfg.svm.grid,
                    cfg.split.inner_cv_splits,
                    seed,
                    cfg.svm.class_weight,
                    kernel=cfg.svm.kernel,
                )
                metrics = _evaluate_model(
                    fold_model,
                    X[fold_test],
                    y[fold_test],
                    [rows[int(index)] for index in fold_test],
                    cfg,
                )
                metrics["test_signer_ids"] = sorted(test_signers)
                metrics["cv_macro_f1"] = float(fold_cv)
                fold_metrics.append(metrics)
                report["loso"].append({
                    "seed": seed,
                    **metrics,
                    "best_params": fold_params,
                })

            loso_seed = {
                "accuracy": float(np.mean([
                    fold["accuracy"] for fold in fold_metrics
                ])),
                "macro_f1": float(np.mean([
                    fold["macro_f1"] for fold in fold_metrics
                ])),
                "top3_accuracy": float(np.mean([
                    fold["top3_accuracy"] for fold in fold_metrics
                ])),
                "mean_ms": float(np.mean([
                    fold["benchmark"]["mean_ms"] for fold in fold_metrics
                ])),
                "p95_ms": float(np.mean([
                    fold["benchmark"]["p95_ms"] for fold in fold_metrics
                ])),
            }
            append_results_row(
                args.results,
                dataset=(
                    args.dataset if args.dataset != "dataset"
                    else ",".join(sorted({row["dataset"] for row in rows}))
                ),
                scenario="loso",
                config={
                    "hog": cfg.hog.model_dump(),
                    "svm": {"kernel": cfg.svm.kernel},
                },
                accuracy=loso_seed["accuracy"],
                macro_f1=loso_seed["macro_f1"],
                top3_accuracy=loso_seed["top3_accuracy"],
                mean_ms=loso_seed["mean_ms"],
                p95_ms=loso_seed["p95_ms"],
                seed=seed,
            )
        else:
            report["loso_unavailable_reason"] = (
                "LOSO memerlukan setidaknya dua signer_id berbeda; "
                "manifest saat ini tidak memilikinya."
            )

    report["summary"] = {
        "random": {
            metric: _summarize([run[metric] for run in report["random"]])
            for metric in ("accuracy", "macro_f1", "top3_accuracy")
        },
        "loso": (
            {
                metric: _summarize([
                    run[metric] for run in report["loso"]
                ])
                for metric in ("accuracy", "macro_f1", "top3_accuracy")
            }
            if report["loso"] else None
        ),
    }
    report["summary"]["random"]["mean_ms"] = _summarize([
        run["benchmark"]["mean_ms"] for run in report["random"]
    ])
    report["summary"]["random"]["p95_ms"] = _summarize([
        run["benchmark"]["p95_ms"] for run in report["random"]
    ])
    if report["loso"]:
        report["summary"]["loso"]["mean_ms"] = _summarize([
            run["benchmark"]["mean_ms"] for run in report["loso"]
        ])
        report["summary"]["loso"]["p95_ms"] = _summarize([
            run["benchmark"]["p95_ms"] for run in report["loso"]
        ])
    print(json.dumps(report, indent=2))
    return 0


def main() -> None:
    app()


if __name__ == "__main__":
    main()
