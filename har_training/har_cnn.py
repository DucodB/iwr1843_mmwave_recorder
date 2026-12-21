"""Train a temporal point-cloud CNN from labeled radar recordings.

Store each recording session as its own ``.npz`` file (produced by
``record_radar.py``). The activity label is read from the archive ``label``
entry:

    data/
      session_01/radar.npz
      session_02/radar.npz

Each ``.npz`` file must contain ``label``, ``frame_numbers``, ``points``, and
``point_offsets``. The train/validation split is stratified 80/20 by whole
recording file, and the complete session is one model example.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


@dataclass
class Recording:
    path: Path
    label: str
    frames: list[np.ndarray]
    frame_numbers: np.ndarray


def load_recording(path: Path, require_label: bool = True) -> Recording:
    """Load an ``.npz`` recording as a sequence of variable-sized point clouds."""
    required_keys = {"frame_numbers", "points", "point_offsets", "label"}
    with np.load(path, allow_pickle=False) as data:
        missing = sorted(required_keys - set(data.files))
        if missing:
            raise ValueError(
                f"{path} is missing required .npz field(s): {', '.join(missing)}."
            )
        label = str(data["label"].item()).strip()
        frame_numbers = np.asarray(data["frame_numbers"], dtype=np.int64)
        all_points = np.asarray(data["points"], dtype=np.float32)
        point_offsets = np.asarray(data["point_offsets"], dtype=np.int64)

    if require_label and not label:
        raise ValueError(
            f"{path} contains an empty activity label. Re-record it with --label."
        )
    if len(frame_numbers) == 0:
        raise ValueError(f"No frames found in {path}")
    if len(point_offsets) != len(frame_numbers) + 1:
        raise ValueError(
            f"Expected point_offsets length {len(frame_numbers) + 1} in {path}, "
            f"got {len(point_offsets)}."
        )
    if all_points.size == 0:
        all_points = np.empty((0, 4), dtype=np.float32)
    elif all_points.ndim != 2 or all_points.shape[1] != 4:
        raise ValueError(
            f"Expected points of shape (N, 4) (x, y, z, doppler) in {path}."
        )
    if (
        point_offsets[0] < 0
        or point_offsets[-1] > len(all_points)
        or np.any(np.diff(point_offsets) < 0)
    ):
        raise ValueError(f"Invalid point_offsets bounds in {path}.")

    frames = [
        all_points[int(point_offsets[i]) : int(point_offsets[i + 1])].copy()
        for i in range(len(frame_numbers))
    ]
    if len(frames) < 2:
        raise ValueError(f"{path} must contain at least two frames.")
    return Recording(path, label, frames, frame_numbers)


def discover_recordings(data_root: Path) -> tuple[list[Recording], list[str]]:
    """Find ``.npz`` sessions and collect their class names from the ``label`` entry."""
    paths = sorted(data_root.rglob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No .npz files found under {data_root}.")

    recordings = [load_recording(path, require_label=True) for path in paths]
    labels = sorted({recording.label for recording in recordings})
    if len(labels) < 2:
        raise ValueError("At least two distinct activity labels are required.")
    return recordings, labels


def split_recordings(
    recordings: list[Recording], fraction: float, seed: int
) -> tuple[list[Recording], list[Recording]]:
    """Split whole session files so frames from one session cannot leak between sets."""
    if not 0.0 < fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")

    grouped: dict[str, list[Recording]] = {}
    for recording in recordings:
        grouped.setdefault(recording.label, []).append(recording)

    rng = random.Random(seed)
    train_records = []
    validation_records = []
    for label, recordings_for_class in sorted(grouped.items()):
        if len(recordings_for_class) < 2:
            raise ValueError(
                f"Activity '{label}' has only "
                "one recording. Provide at least two independent recordings "
                "for each activity to create a recording-level validation split."
            )
        rng.shuffle(recordings_for_class)
        # Round per class so validation contains every activity when possible.
        validation_count = max(1, round(len(recordings_for_class) * fraction))
        validation_count = min(validation_count, len(recordings_for_class) - 1)
        validation_records.extend(recordings_for_class[:validation_count])
        train_records.extend(recordings_for_class[validation_count:])
    return train_records, validation_records


def fit_normalization(recordings: list[Recording]) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-feature normalization on training points only."""
    total = np.zeros(4, dtype=np.float64)
    total_squared = np.zeros(4, dtype=np.float64)
    count = 0
    for recording in recordings:
        for points in recording.frames:
            if len(points):
                points64 = points.astype(np.float64, copy=False)
                total += points64.sum(axis=0)
                total_squared += np.square(points64).sum(axis=0)
                count += len(points)

    if count == 0:
        return np.zeros(4, dtype=np.float32), np.ones(4, dtype=np.float32)
    mean = total / count
    variance = np.maximum(total_squared / count - np.square(mean), 0.0)
    std = np.sqrt(variance)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def make_session(
    recording: Recording,
    max_points: int,
    mean: np.ndarray,
    std: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pad/sample each frame while preserving the complete recording sequence."""
    frame_count = len(recording.frames)
    points_session = np.zeros((frame_count, max_points, 4), dtype=np.float32)
    point_mask = np.zeros((frame_count, max_points), dtype=np.bool_)
    for frame_index, points in enumerate(recording.frames):
        if not len(points):
            continue
        if len(points) > max_points:
            rng = np.random.default_rng(seed + frame_index)
            points = points[rng.choice(len(points), max_points, replace=False)]
        count = len(points)
        points_session[frame_index, :count] = (points - mean) / std
        point_mask[frame_index, :count] = True
    return points_session, point_mask


class RadarSessionDataset(Dataset):
    def __init__(
        self,
        recordings: list[Recording],
        max_points: int,
        mean: np.ndarray,
        std: np.ndarray,
        seed: int,
        label_ids: dict[str, int],
    ):
        self.recordings = recordings
        self.max_points = max_points
        self.mean = mean
        self.std = std
        self.seed = seed
        self.label_ids = label_ids

    def __len__(self) -> int:
        return len(self.recordings)

    def __getitem__(self, index: int):
        recording = self.recordings[index]
        points, mask = make_session(
            recording,
            self.max_points,
            self.mean,
            self.std,
            self.seed + index * 1_000_003,
        )
        return (
            torch.from_numpy(points),
            torch.from_numpy(mask),
            torch.tensor(self.label_ids[recording.label], dtype=torch.long),
        )


class PointCloudHAR(nn.Module):
    """Encode points per frame, then learn temporal patterns with 1D convolutions."""

    def __init__(self, class_count: int):
        super().__init__()
        self.point_encoder = nn.Sequential(
            nn.Conv1d(4, 32, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, 1),
            nn.ReLU(inplace=True),
        )
        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(64, class_count)

    def forward(self, points: torch.Tensor, point_mask: torch.Tensor) -> torch.Tensor:
        batch, frames, point_count, _ = points.shape
        x = points.reshape(batch * frames, point_count, 4).transpose(1, 2)
        x = self.point_encoder(x)

        mask = point_mask.reshape(batch * frames, point_count)
        x = x.masked_fill(~mask.unsqueeze(1), float("-inf")).amax(dim=2)
        x = torch.where(mask.any(dim=1, keepdim=True), x, torch.zeros_like(x))

        x = x.reshape(batch, frames, 64).transpose(1, 2)
        x = self.temporal_encoder(x).squeeze(-1)
        return self.classifier(x)


def run_epoch(
    model: PointCloudHAR,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    loss_total = 0.0
    correct = 0
    sample_count = 0
    for points, mask, labels in loader:
        points, mask, labels = points.to(device), mask.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(points, mask)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        batch_size = labels.size(0)
        loss_total += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        sample_count += batch_size
    return loss_total / sample_count, correct / sample_count


def evaluate_metrics(
    model: PointCloudHAR,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    labels: list[str],
    split_name: str,
) -> dict:
    """Calculate split metrics and class-wise confusion counts."""
    model.eval()
    confusion = np.zeros((len(labels), len(labels)), dtype=np.int64)
    loss_total = 0.0
    sample_count = 0
    with torch.inference_mode():
        for points, mask, targets in loader:
            points, mask, targets = (
                points.to(device),
                mask.to(device),
                targets.to(device),
            )
            logits = model(points, mask)
            loss_total += loss_fn(logits, targets).item() * targets.size(0)
            predictions = logits.argmax(dim=1)
            for actual, predicted in zip(
                targets.cpu().tolist(), predictions.cpu().tolist(), strict=True
            ):
                confusion[actual, predicted] += 1
            sample_count += targets.size(0)

    support = confusion.sum(axis=1)
    predicted_count = confusion.sum(axis=0)
    true_positive = np.diag(confusion)
    precision = np.divide(
        true_positive,
        predicted_count,
        out=np.zeros(len(labels), dtype=float),
        where=predicted_count != 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros(len(labels), dtype=float),
        where=support != 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(len(labels), dtype=float),
        where=(precision + recall) != 0,
    )

    def weighted_average(values: np.ndarray) -> float:
        return float(np.average(values, weights=support))

    return {
        f"{split_name}_samples": sample_count,
        "loss": loss_total / sample_count,
        "accuracy": float(true_positive.sum() / sample_count),
        "macro_avg": {
            "precision": float(precision.mean()),
            "recall": float(recall.mean()),
            "f1": float(f1.mean()),
        },
        "weighted_avg": {
            "precision": weighted_average(precision),
            "recall": weighted_average(recall),
            "f1": weighted_average(f1),
        },
        "per_class": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(labels)
        },
        "confusion_matrix": {
            "labels": labels,
            "rows": confusion.tolist(),
            "orientation": "rows are actual labels; columns are predicted labels",
        },
    }


def choose_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(name)


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    recordings, labels = discover_recordings(args.data_dir)
    train_records, validation_records = split_recordings(recordings, 0.2, args.seed)
    mean, std = fit_normalization(train_records)
    label_ids = {name: index for index, name in enumerate(labels)}
    train_data = RadarSessionDataset(
        train_records, args.max_points, mean, std, args.seed, label_ids
    )
    validation_data = RadarSessionDataset(
        validation_records, args.max_points, mean, std, args.seed, label_ids
    )
    train_loader = DataLoader(train_data, batch_size=1, shuffle=True, num_workers=0)
    train_evaluation_loader = DataLoader(
        train_data, batch_size=1, shuffle=False, num_workers=0
    )
    validation_loader = DataLoader(
        validation_data, batch_size=1, shuffle=False, num_workers=0
    )

    device = choose_device(args.device)
    model = PointCloudHAR(len(labels)).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    best_accuracy = -1.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model, train_loader, loss_fn, device, optimizer
        )
        val_loss, val_accuracy = run_epoch(model, validation_loader, loss_fn, device)
        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.3f} "
            f"val_loss={val_loss:.4f} val_acc={val_accuracy:.3f}"
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "labels": labels,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "max_points": args.max_points,
        },
        args.output,
    )
    for split_name, loader in (
        ("train", train_evaluation_loader),
        ("validation", validation_loader),
    ):
        metrics = evaluate_metrics(model, loader, loss_fn, device, labels, split_name)
        suffix = ".train.metrics.json" if split_name == "train" else ".metrics.json"
        metrics_path = args.output.with_suffix(suffix)
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {split_name} metrics: {metrics_path}")
    print(
        f"Saved best checkpoint (validation accuracy {best_accuracy:.3f}): {args.output}"
    )


def predict(args: argparse.Namespace) -> None:
    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    labels = checkpoint["labels"]
    mean = np.asarray(checkpoint["mean"], dtype=np.float32)
    std = np.asarray(checkpoint["std"], dtype=np.float32)
    max_points = int(checkpoint["max_points"])
    recording = load_recording(args.recording, require_label=False)
    if len(recording.frames) < 2:
        raise ValueError(f"{args.recording} must contain at least two frames.")

    model = PointCloudHAR(len(labels)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    points, mask = make_session(recording, max_points, mean, std, seed=0)
    with torch.inference_mode():
        logits = model(
            torch.from_numpy(points).unsqueeze(0).to(device),
            torch.from_numpy(mask).unsqueeze(0).to(device),
        )
        probabilities = torch.softmax(logits, dim=1)[0]
    predicted = int(probabilities.argmax().item())
    actual = recording.label
    if actual:
        suffix = "; correct" if actual == labels[predicted] else f"; actual {actual}"
    else:
        suffix = ""
    print(
        "------------------------------------------------------------------------------------------\n"
        f"{args.recording}: predicted {labels[predicted]} "
        f"(confidence {probabilities[predicted].item():.3f}{suffix})"
        "\n------------------------------------------------------------------------------------------"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train or run a CNN on radar point-cloud activity recordings."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train from labeled recordings.")
    train_parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "dataset",
        help="Root containing one or more session folders with .npz recording files.",
    )
    train_parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "har_model.pt",
    )
    train_parser.add_argument("--max-points", type=int, default=128)
    train_parser.add_argument("--epochs", type=int, default=40)
    train_parser.add_argument("--learning-rate", type=float, default=1e-3)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    train_parser.set_defaults(func=train)

    predict_parser = subparsers.add_parser(
        "predict", help="Classify one activity session in an .npz recording file."
    )
    predict_parser.add_argument("checkpoint", type=Path)
    predict_parser.add_argument("recording", type=Path)
    predict_parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    predict_parser.set_defaults(func=predict)
    return parser


if __name__ == "__main__":
    parsed_args = build_parser().parse_args()
    parsed_args.func(parsed_args)
