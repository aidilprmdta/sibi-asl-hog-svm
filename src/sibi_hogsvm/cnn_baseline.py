"""Optional AlexNet/VGG-16 baselines for sign alphabet experiments."""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from .config import PreprocessConfig
from .preprocess import preprocess_image


@dataclass
class CnnResult:
    accuracy: float
    macro_f1: float
    top1_predictions: list[str]
    top3_accuracy: float
    mean_ms: float
    p95_ms: float
    architecture: str
    epochs: int
    device: str


def train_cnn_baseline_df(
    train_df, test_df, labels: list[str], **kwargs,
) -> CnnResult:
    """Fine-tuning VGG-16/AlexNet dari DataFrame split (kolom path,label)."""
    return train_cnn_baseline(
        train_df["path"].astype(str).tolist(),
        train_df["label"].tolist(),
        test_df["path"].astype(str).tolist(),
        test_df["label"].tolist(),
        labels,
        **kwargs,
    )


def train_cnn_baseline(
    train_paths: list[str],
    train_labels: list[str],
    test_paths: list[str],
    test_labels: list[str],
    labels: list[str],
    *,
    image_size: int = 64,
    architecture: str = "alexnet",
    epochs: int = 10,
    seed: int = 42,
) -> CnnResult:
    if epochs < 1:
        raise ValueError("epochs harus minimal 1")
    if architecture not in {"alexnet", "vgg16"}:
        raise ValueError("architecture harus 'alexnet' atau 'vgg16'")
    if not train_paths or not test_paths:
        raise ValueError("Manifest train dan test harus berisi gambar")
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise RuntimeError(
            "CNN baseline membutuhkan dependensi opsional: "
            "pip install -e \".[cnn]\""
        ) from exc

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def load(paths: list[str]) -> np.ndarray:
        arrays = []
        for path in paths:
            image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"Gambar tidak dapat dibaca: {path}")
            image = preprocess_image(image, PreprocessConfig(size=image_size))
            arrays.append(image.astype(np.float32) / 255.0)
        return np.asarray(arrays)[:, None, :, :]

    train_X = load(train_paths)
    test_X = load(test_paths)
    label_to_index = {label: i for i, label in enumerate(labels)}
    train_y = np.asarray([label_to_index[label] for label in train_labels])
    test_y = np.asarray([label_to_index[label] for label in test_labels])

    class SignCnn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            if architecture == "alexnet":
                self.features = nn.Sequential(
                    nn.Conv2d(1, 64, 11, stride=4, padding=2),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(3, stride=2),
                    nn.Conv2d(64, 192, 5, padding=2),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(3, stride=2),
                    nn.Conv2d(192, 384, 3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(384, 256, 3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(256, 256, 3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.AdaptiveAvgPool2d((2, 2)),
                )
                feature_size = 256 * 2 * 2
                hidden_size = 1024
            else:
                layers = []
                in_channels = 1
                for out_channels, repeats in (
                    (64, 2), (128, 2), (256, 3), (512, 3), (512, 3)
                ):
                    for _ in range(repeats):
                        layers.extend([
                            nn.Conv2d(in_channels, out_channels, 3, padding=1),
                            nn.ReLU(inplace=True),
                        ])
                        in_channels = out_channels
                    layers.append(nn.MaxPool2d(2, stride=2))
                self.features = nn.Sequential(*layers)
                feature_size = 512 * 2 * 2
                hidden_size = 512
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(feature_size, hidden_size),
                nn.ReLU(inplace=True),
                nn.Dropout(0.25),
                nn.Linear(hidden_size, len(labels)),
            )

        def forward(self, x):
            return self.classifier(self.features(x))

    model = SignCnn().to(device)
    train_tensor = torch.from_numpy(train_X).to(device)
    train_target = torch.from_numpy(train_y.astype(np.int64)).to(device)
    test_tensor = torch.from_numpy(test_X).to(device)
    test_target = torch.from_numpy(test_y.astype(np.int64)).to(device)
    loader = DataLoader(
        TensorDataset(train_tensor, train_target),
        batch_size=32,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch_X), batch_y)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(test_tensor)
        prediction = logits.argmax(dim=1)
        top3_indices = logits.topk(min(3, len(labels)), dim=1).indices
    accuracy = float((prediction == test_target).float().mean().item())
    from sklearn.metrics import f1_score

    predicted_labels = [
        labels[index] for index in prediction.cpu().numpy().tolist()
    ]
    top3_labels = [
        {labels[index] for index in row}
        for row in top3_indices.cpu().numpy().tolist()
    ]
    top3_accuracy = float(np.mean([
        test_labels[index] in top3_labels[index]
        for index in range(len(test_labels))
    ]))
    macro_f1 = float(
        f1_score(test_labels, predicted_labels, average="macro", zero_division=0)
    )
    durations = []
    with torch.no_grad():
        for path in test_paths:
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"Gambar tidak dapat dibaca: {path}")
            gray = preprocess_image(image, PreprocessConfig(size=image_size))
            sample = torch.from_numpy(
                (gray.astype(np.float32) / 255.0)[None, None, :, :]
            ).to(device)
            model(sample)
            if device == "cuda":
                torch.cuda.synchronize()
            durations.append((time.perf_counter() - start) * 1000)
    ordered = sorted(durations)
    p95_index = min(len(ordered) - 1, int(np.ceil(0.95 * len(ordered))) - 1)
    return CnnResult(
        accuracy=accuracy,
        macro_f1=macro_f1,
        top1_predictions=predicted_labels,
        top3_accuracy=top3_accuracy,
        mean_ms=float(np.mean(ordered)),
        p95_ms=float(ordered[p95_index]),
        architecture=architecture,
        epochs=epochs,
        device=device,
    )
