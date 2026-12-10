"""Model pembanding: HOG+KNN dan CNN transfer learning (VGG16/MobileNetV2)."""
from __future__ import annotations

import time

import cv2
import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import (GridSearchCV, GroupKFold, StratifiedKFold,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features.hog_extractor import extract_features_batch, extract_hog_features
from preprocessing.image_processor import preprocess_image

N_SPLITS = 5
INFERENCE_TARGET_MS = 50.0
MAX_TIMING_FRAMES = 30
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def train_and_eval_knn(train_df, test_df, config: dict) -> dict:
    """Baseline 1: fitur HOG sama + StandardScaler + KNN dengan GridSearchCV.

    Menerima DataFrame split yang sama dengan evaluasi HOG-SVM (kolom
    filepath, label, signer_id). CV memakai GroupKFold per penutur bila
    tersedia >=2 penutur unik, selain itu StratifiedKFold.
    """
    X_train = extract_features_batch(train_df["filepath"].tolist(), config)
    X_test = extract_features_batch(test_df["filepath"].tolist(), config)
    y_train = train_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()

    groups = None
    if "signer_id" in train_df.columns:
        candidate = train_df["signer_id"].to_numpy()
        if len(np.unique(candidate)) >= 2:
            groups = candidate
    if groups is not None:
        cv = GroupKFold(n_splits=min(N_SPLITS, len(np.unique(groups))))
        fit_kwargs = {"groups": groups}
    else:
        cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                             random_state=int(config.get("seed", 42)))
        fit_kwargs = {}

    knn_cfg = config.get("knn", {})
    grid = GridSearchCV(
        Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier()),
        ]),
        param_grid={
            "knn__n_neighbors": list(knn_cfg.get("n_neighbors", [3, 5, 7])),
            "knn__metric": list(knn_cfg.get("metrics", ["euclidean", "manhattan"])),
        },
        cv=cv,
        scoring="f1_macro",
    )
    grid.fit(X_train, y_train, **fit_kwargs)
    model = grid.best_estimator_

    y_pred = model.predict(X_test)
    scores = model.predict_proba(X_test)
    metrics = _classification_metrics(y_test, y_pred, scores, model.classes_)
    timing = _measure_frame_ms(
        test_df["filepath"].tolist(), config,
        lambda features: model.predict(features),
    )
    return {
        "baseline": "hog_knn",
        "model": model,
        "y_true": [str(label) for label in y_test],
        "y_pred": [str(label) for label in y_pred],
        "y_proba": np.asarray(scores).tolist(),
        "best_params": grid.best_params_,
        "cv_score": float(grid.best_score_),
        "metrics": metrics,
        "inference": timing,
    }


def _classification_metrics(y_true, y_pred, scores, classes) -> dict:
    top3 = float(np.mean([
        y_true[i] in classes[np.argsort(scores[i])[-3:][::-1]]
        for i in range(len(y_true))
    ]))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "top3_accuracy": top3,
    }


def _measure_frame_ms(paths, config, predict_one) -> dict:
    """Waktu per frame di CPU: baca -> praproses -> HOG -> predict."""
    sample = [str(path) for path in paths[:MAX_TIMING_FRAMES]]
    if not sample:
        raise ValueError("Test set kosong, tidak ada yang bisa diukur")
    durations = []
    for path in sample:
        start = time.perf_counter()
        image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Gambar tidak dapat dibaca: {path}")
        features = extract_hog_features(
            preprocess_image(image, config), config)
        predict_one(features.reshape(1, -1))
        durations.append((time.perf_counter() - start) * 1000.0)
    return _timing_summary(durations)


def _timing_summary(durations) -> dict:
    values = np.asarray(durations)
    return {
        "n_frames": len(values),
        "mean_ms": float(values.mean()),
        "p95_ms": float(np.percentile(values, 95)),
        "max_ms": float(values.max()),
        "target_50ms_met": bool(values.mean() < INFERENCE_TARGET_MS),
    }


def train_and_eval_cnn(train_df, test_df, config: dict) -> dict:
    """Baseline 2: fine-tune MobileNetV2/VGG16 (RGB 224x224) + early stopping.

    Menerima DataFrame split yang sama dengan HOG-SVM. Waktu inferensi diukur
    per frame (baca gambar -> praproses -> forward) di CPU atau GPU sesuai
    ketersediaan, setara dengan pengukuran HOG-SVM.
    """
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise RuntimeError(
            "CNN baseline membutuhkan PyTorch: pip install torch torchvision"
        ) from exc

    cnn_cfg = config.get("cnn", {})
    architecture = cnn_cfg.get("architecture", "mobilenetv2")
    image_size = int(cnn_cfg.get("image_size", 224))
    epochs = int(cnn_cfg.get("epochs", 20))
    batch_size = int(cnn_cfg.get("batch_size", 32))
    learning_rate = float(cnn_cfg.get("learning_rate", 1e-4))
    patience = int(cnn_cfg.get("patience", 3))
    pretrained = bool(cnn_cfg.get("pretrained", True))
    seed = int(config.get("seed", 42))

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    classes = list(config["classes"])
    X_train, y_train = _build_cnn_tensors(train_df, image_size, classes)
    X_test, y_test = _build_cnn_tensors(test_df, image_size, classes)

    # Validasi internal untuk early stopping; test_df tidak pernah disentuh.
    stratify = y_train if np.min(np.bincount(y_train)) >= 2 else None
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=seed,
        stratify=stratify,
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(y_fit)),
        batch_size=batch_size, shuffle=True, generator=generator,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=batch_size,
    )

    model = _build_cnn_model(architecture, len(classes), pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_state = None
    patience_left = patience
    epochs_trained = 0
    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += loss_fn(model(xb), yb).item() * len(yb)
        val_loss /= max(len(val_loader.dataset), 1)
        epochs_trained += 1
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {key: value.detach().clone()
                          for key, value in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    logits = _forward_batches(model, X_test, batch_size, device)
    probabilities = _softmax(logits)
    y_pred = np.asarray([classes[i] for i in probabilities.argmax(axis=1)])
    y_true = np.asarray([classes[i] for i in y_test])
    metrics = _classification_metrics(y_true, y_pred, probabilities,
                                      np.asarray(classes))
    timing = _measure_cnn_frame_ms(test_df["filepath"].tolist(), model,
                                   device, image_size)
    return {
        "baseline": f"cnn_{architecture}",
        "y_true": [str(label) for label in y_true],
        "y_pred": [str(label) for label in y_pred],
        "y_proba": probabilities.tolist(),
        "metrics": metrics,
        "inference": timing,
        "device": str(device),
        "epochs_trained": epochs_trained,
        "best_val_loss": best_val_loss,
    }


def _load_rgb_array(path, size: int) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Gambar tidak dapat dibaca: {path}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return cv2.resize(image, (size, size)).astype(np.float32) / 255.0


def _build_cnn_tensors(df, image_size: int, classes: list) -> tuple:
    arrays = [(_load_rgb_array(path, image_size) - IMAGENET_MEAN) / IMAGENET_STD
              for path in df["filepath"]]
    X = np.stack(arrays).transpose(0, 3, 1, 2)  # NHWC -> NCHW
    if "label_idx" in df.columns:
        y = df["label_idx"].to_numpy().astype(np.int64)
    else:
        y = np.asarray([classes.index(label) for label in df["label"]],
                       dtype=np.int64)
    return X, y


def _build_cnn_model(architecture: str, n_classes: int, pretrained: bool):
    from torch import nn
    from torchvision import models

    if architecture == "mobilenetv2":
        weights = (models.MobileNetV2_Weights.IMAGENET1K_V2
                   if pretrained else None)
        net = models.mobilenet_v2(weights=weights)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, n_classes)
    elif architecture == "vgg16":
        weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.vgg16(weights=weights)
        net.classifier[6] = nn.Linear(net.classifier[6].in_features, n_classes)
    else:
        raise ValueError("architecture harus 'mobilenetv2' atau 'vgg16'")
    return net


def _forward_batches(model, X: np.ndarray, batch_size: int, device) -> np.ndarray:
    import torch

    outputs = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(X[start:start + batch_size]).to(device)
            outputs.append(model(batch).cpu().numpy())
    return np.concatenate(outputs) if outputs else np.zeros((0,))


def _softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def _measure_cnn_frame_ms(paths, model, device, image_size) -> dict:
    """Waktu per frame: baca -> resize RGB -> normalisasi -> forward."""
    import torch

    model.eval()
    sample = [str(path) for path in paths[:MAX_TIMING_FRAMES]]
    if not sample:
        raise ValueError("Test set kosong, tidak ada yang bisa diukur")
    durations = []
    with torch.no_grad():
        for path in sample:
            start = time.perf_counter()
            array = (_load_rgb_array(path, image_size)
                     - IMAGENET_MEAN) / IMAGENET_STD
            tensor = torch.from_numpy(
                array.transpose(2, 0, 1)).unsqueeze(0).to(device)
            model(tensor)
            durations.append((time.perf_counter() - start) * 1000.0)
    return _timing_summary(durations)
