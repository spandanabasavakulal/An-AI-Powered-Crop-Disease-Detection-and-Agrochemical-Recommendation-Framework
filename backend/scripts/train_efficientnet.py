"""Deadline-aware, two-stage EfficientNet-B0 training for remote CUDA runtimes.

Only train.csv and validation.csv are opened by this script. Test evaluation is
implemented separately in evaluate_test.py and is never part of training.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
import sys
import tempfile
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import EfficientNet_B0_Weights


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "datasets" / "plantvillage" / "PlantVillage-Dataset"
DEFAULT_SPLIT_DIR = PROJECT_ROOT / "datasets" / "plantvillage" / "splits"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "remote_training"
IMAGE_SIZE = 224
MAX_DEADLINE_MINUTES = 30
NORMALIZATION_MEAN = (0.485, 0.456, 0.406)
NORMALIZATION_STD = (0.229, 0.224, 0.225)


class DatasetIntegrityError(RuntimeError):
    """Raised when remote transfer or prepared CSV integrity checks fail."""


class DeadlineReached(RuntimeError):
    """Internal signal for a graceful, budget-aware stop."""


def set_torch_hub_cache() -> Path:
    """Use writable remote storage for Torchvision's pretrained checkpoint."""
    configured = os.environ.get("AGRODISEASE_TORCH_HUB_DIR")
    cache_dir = Path(configured) if configured else PROJECT_ROOT / ".cache" / "torch" / "hub"
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(cache_dir))
    return cache_dir


class PlantVillageCsvDataset(Dataset):
    """Load exactly the rows in a supplied CSV; image errors are never skipped."""

    def __init__(self, csv_path: Path, dataset_root: Path, transform: transforms.Compose):
        self.csv_path = csv_path
        with csv_path.open("r", newline="", encoding="utf-8") as csv_file:
            self.rows = list(csv.DictReader(csv_file))
        if not self.rows:
            raise ValueError(f"Split is empty: {csv_path}")
        self.dataset_root = dataset_root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        image_path = self.dataset_root / Path(row["image_path"])
        try:
            with Image.open(image_path) as image:
                rgb_image = image.convert("RGB")
            return self.transform(rgb_image), int(row["label"])
        except Exception as exc:
            raise RuntimeError(f"Dataset image failed to load (not skipped): {image_path}: {exc}") from exc


def make_transforms(weights: EfficientNet_B0_Weights) -> tuple[transforms.Compose, transforms.Compose]:
    weight_transforms = weights.transforms()
    mean = tuple(weight_transforms.mean)
    std = tuple(weight_transforms.std)
    normalize = transforms.Normalize(mean=mean, std=std)
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ToTensor(),
            normalize,
        ]
    )
    evaluation_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform, evaluation_transform


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    set_torch_hub_cache()
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def seed_everything(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temp_path = Path(stream.name)
        json.dump(payload, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp_path, path)


def _atomic_csv(path: Path, records: list[dict[str, Any]]) -> None:
    fields = [
        "epoch", "stage", "training_complete", "validation_complete",
        "train_loss", "train_accuracy", "train_precision_macro", "train_recall_macro", "train_f1_macro",
        "train_precision_weighted", "train_recall_weighted", "train_f1_weighted",
        "validation_loss", "validation_accuracy", "validation_precision_macro", "validation_recall_macro",
        "validation_f1_macro", "validation_precision_weighted", "validation_recall_weighted",
        "validation_f1_weighted", "train_classwise", "validation_classwise",
        "train_samples_processed", "train_dataset_fraction",
        "epoch_duration_seconds", "training_seconds", "validation_seconds",
    ]
    with tempfile.NamedTemporaryFile("w", newline="", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temp_path = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            row = {key: record.get(key) for key in fields}
            train_metrics = record.get("train_metrics") or {}
            validation_metrics = record.get("validation_metrics") or {}
            for prefix, metrics in (("train", train_metrics), ("validation", validation_metrics)):
                for metric in (
                    "accuracy", "precision_macro", "recall_macro", "f1_macro",
                    "precision_weighted", "recall_weighted", "f1_weighted",
                ):
                    row[f"{prefix}_{metric}"] = metrics.get(metric)
                row[f"{prefix}_classwise"] = json.dumps(metrics.get("classwise", {}), ensure_ascii=False)
            writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp_path, path)


def _save_checkpoint(path: Path, payload: dict[str, Any]) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        temp_path = Path(stream.name)
    try:
        torch.save(payload, temp_path)
        with temp_path.open("r+b") as checkpoint_file:
            os.fsync(checkpoint_file.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return time.monotonic() - start


def load_class_mapping(path: Path) -> tuple[list[str], dict[str, int]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    class_names = payload.get("class_names")
    class_to_index = payload.get("class_to_index")
    if not isinstance(class_names, list) or len(class_names) != 38:
        raise ValueError(f"Expected a 38-class class_names.json at {path}")
    expected = {name: index for index, name in enumerate(class_names)}
    if class_to_index != expected:
        raise ValueError(f"class_to_index does not match class_names order in {path}")
    return class_names, expected


def validate_prepared_data(
    split_dir: Path,
    dataset_root: Path,
    class_names: list[str],
    class_to_index: dict[str, int],
    output_dir: Path,
) -> dict[str, Any]:
    """Verify train and validation only; never open or enumerate test.csv."""
    report: dict[str, Any] = {
        "checked_splits": ["train.csv", "validation.csv"],
        "test_csv_accessed": False,
        "class_count": len(class_names),
        "missing_paths": [],
        "corrupted_images": [],
        "unreadable_images": [],
        "label_errors": [],
        "duplicate_group_overlap": [],
        "split_rows": {},
    }
    seen_groups: dict[str, str] = {}
    for split_name in ("train", "validation"):
        csv_path = split_dir / f"{split_name}.csv"
        if not csv_path.is_file():
            report["missing_paths"].append(str(csv_path))
            report["split_rows"][split_name] = 0
            continue
        with csv_path.open("r", newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            required = {"image_path", "class_name", "label", "duplicate_group_id"}
            if not required.issubset(reader.fieldnames or []):
                raise DatasetIntegrityError(f"Missing required columns in {csv_path}")
            count = 0
            for row_number, row in enumerate(reader, start=2):
                count += 1
                image_rel = Path(row["image_path"])
                image_path = (dataset_root / image_rel).resolve()
                if not image_path.is_relative_to(dataset_root.resolve()):
                    report["missing_paths"].append({"split": split_name, "row": row_number, "path": row["image_path"], "reason": "path escapes dataset root"})
                    continue
                class_name = row["class_name"]
                try:
                    label = int(row["label"])
                except (TypeError, ValueError):
                    label = -1
                if class_name not in class_to_index or class_to_index.get(class_name) != label:
                    report["label_errors"].append(
                        {"split": split_name, "row": row_number, "path": row["image_path"], "class_name": class_name, "label": label}
                    )
                group_id = row["duplicate_group_id"]
                previous = seen_groups.get(group_id)
                if previous is not None and previous != split_name:
                    report["duplicate_group_overlap"].append(
                        {"group_id": group_id, "splits": [previous, split_name]}
                    )
                seen_groups[group_id] = split_name
                if not image_path.is_file():
                    report["missing_paths"].append({"split": split_name, "row": row_number, "path": row["image_path"]})
                    continue
                try:
                    with Image.open(image_path) as image:
                        image.verify()
                except FileNotFoundError:
                    report["missing_paths"].append({"split": split_name, "row": row_number, "path": row["image_path"]})
                except UnidentifiedImageError as exc:
                    report["unreadable_images"].append(
                        {"split": split_name, "row": row_number, "path": row["image_path"], "error": str(exc)}
                    )
                except (OSError, ValueError) as exc:
                    report["corrupted_images"].append(
                        {"split": split_name, "row": row_number, "path": row["image_path"], "error": str(exc)}
                    )
            report["split_rows"][split_name] = count

    report["valid"] = not any(
        report[key]
        for key in ("missing_paths", "corrupted_images", "unreadable_images", "label_errors", "duplicate_group_overlap")
    ) and all(report["split_rows"].values())
    _atomic_json(output_dir / "dataset_validation.json", report)
    if not report["valid"]:
        raise DatasetIntegrityError(
            "Dataset preflight failed; no images were dropped. See dataset_validation.json for separate missing, "
            "corrupted, unreadable, label, and overlap details."
        )
    return report


def make_data_loaders(
    split_dir: Path,
    dataset_root: Path,
    weights: EfficientNet_B0_Weights,
    batch_size: int,
    num_workers: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[DataLoader, DataLoader]:
    train_transform, validation_transform = make_transforms(weights)
    train_dataset = PlantVillageCsvDataset(split_dir / "train.csv", dataset_root, train_transform)
    validation_dataset = PlantVillageCsvDataset(split_dir / "validation.csv", dataset_root, validation_transform)
    loader_args: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        loader_args["persistent_workers"] = True
        loader_args["prefetch_factor"] = 2
    train_loader = DataLoader(
        train_dataset, shuffle=True, generator=generator, **loader_args
    )
    validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_args)
    return train_loader, validation_loader


def _scaler_for(device: torch.device, enabled: bool) -> Any:
    if not enabled or device.type != "cuda":
        return None
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=True)


def _autocast(device: torch.device, enabled: bool):
    if device.type == "cuda" and enabled:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _metric_bundle(labels: list[int], predictions: list[int], class_names: list[str]) -> dict[str, Any]:
    ids = list(range(len(class_names)))
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        labels, predictions, labels=ids, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        labels, predictions, labels=ids, average="weighted", zero_division=0
    )
    report = classification_report(
        labels,
        predictions,
        labels=ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        "classwise": {
            name: {key: report[name][key] for key in ("precision", "recall", "f1-score", "support")}
            for name in class_names
        },
    }


class RuntimeBudget:
    """Hard deadline measured from immediately before the first optimizer step."""

    def __init__(self, limit_seconds: float):
        self.limit_seconds = limit_seconds
        self.started_at: float | None = None
        self.first_batch_pre_step_seconds = 0.0
        self.deadline_at: float | None = None

    def start_before_first_step(self, pre_step_seconds: float) -> None:
        if self.started_at is None:
            self.first_batch_pre_step_seconds = pre_step_seconds
            self.started_at = time.monotonic()
            # Reserve the initial forward/backward and input preparation against
            # the allowance so total work remains inside the requested limit.
            remaining_limit = max(0.0, self.limit_seconds - pre_step_seconds)
            self.deadline_at = self.started_at + remaining_limit

    def elapsed(self) -> float:
        if self.started_at is None:
            return 0.0
        return self.first_batch_pre_step_seconds + (time.monotonic() - self.started_at)

    def remaining(self) -> float:
        if self.started_at is None:
            return self.limit_seconds
        return max(0.0, self.limit_seconds - self.elapsed())


class TrainingRun:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.end_to_end_started_at = time.monotonic()
        self.run_started_utc = datetime.now(timezone.utc).isoformat()
        self.output_dir = args.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.best_path = self.output_dir / "best_model.pth"
        self.latest_path = self.output_dir / "latest_checkpoint.pth"
        self.history_json_path = self.output_dir / "training_history.json"
        self.history_csv_path = self.output_dir / "training_history.csv"
        self.report_path = self.output_dir / "training_report.md"
        self.history: list[dict[str, Any]] = []
        self.best_validation_loss = math.inf
        self.best_validation_accuracy = -math.inf
        self.best_epoch: int | None = None
        self.best_stage: str | None = None
        self.completed_epochs = 0
        self.completed_batches = 0
        self.total_samples_processed = 0
        self.current_epoch_samples = 0
        self.current_epoch = 0
        self.current_stage = "initializing"
        self.partial_epoch: dict[str, Any] | None = None
        self.training_seconds = 0.0
        self.validation_seconds = 0.0
        self.checkpoint_seconds = 0.0
        self.stop_reason: str | None = None
        self.validation_seconds_per_batch = args.validation_seconds_per_batch
        self.train_seconds_per_batch_samples: list[float] = []
        self.validation_seconds_per_batch_samples: list[float] = []
        self.budget = RuntimeBudget(args.deadline_minutes * 60)
        self.stage_records: list[dict[str, Any]] = []
        self.integrity_report: dict[str, Any] | None = None
        self.gpu_info = detect_gpu()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.amp_enabled = self.device.type == "cuda" and not args.no_amp
        self.peak_gpu_memory_bytes = 0
        self.class_names: list[str] = []
        self.weights = EfficientNet_B0_Weights.DEFAULT
        self.model: nn.Module | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.scaler: Any = None
        self.config: dict[str, Any] = {}

    def elapsed_end_to_end(self) -> float:
        return time.monotonic() - self.end_to_end_started_at

    def remaining(self) -> float:
        return self.budget.remaining()

    def estimated_train_batch_seconds(self) -> float:
        if self.train_seconds_per_batch_samples:
            return statistics.median(self.train_seconds_per_batch_samples[-20:])
        return 0.0

    def estimated_validation_batch_seconds(self) -> float:
        if self.validation_seconds_per_batch and self.validation_seconds_per_batch > 0:
            return self.validation_seconds_per_batch
        if self.validation_seconds_per_batch_samples:
            return statistics.median(self.validation_seconds_per_batch_samples[-20:])
        # Training batches include backward, so using their duration is a safe,
        # deliberately conservative first-epoch estimate for validation.
        return self.estimated_train_batch_seconds()

    def estimated_epoch_seconds(self, train_loader: DataLoader, validation_loader: DataLoader) -> float:
        train_step = self.estimated_train_batch_seconds()
        validation_step = self.estimated_validation_batch_seconds()
        if train_step <= 0:
            return 0.0
        if validation_step <= 0:
            validation_step = train_step
        return len(train_loader) * train_step + len(validation_loader) * validation_step + 30.0

    def save_history(self, in_progress: dict[str, Any] | None = None) -> None:
        payload = {
            "run_started_utc": self.run_started_utc,
            "budget_seconds": self.budget.limit_seconds,
            "budget_elapsed_seconds": self.budget.elapsed(),
            "completed_epochs": self.completed_epochs,
            "completed_batches": self.completed_batches,
            "best_epoch": self.best_epoch,
            "best_stage": self.best_stage,
            "epochs": self.history,
            "in_progress": in_progress,
        }
        _atomic_json(self.history_json_path, payload)
        _atomic_csv(self.history_csv_path, self.history)

    def checkpoint_payload(self, include_optimizer: bool) -> dict[str, Any]:
        assert self.model is not None
        payload: dict[str, Any] = {
            "model_state_dict": self.model.state_dict(),
            "architecture": "efficientnet_b0",
            "class_names": self.class_names,
            "num_classes": len(self.class_names),
            "image_size": [IMAGE_SIZE, IMAGE_SIZE],
            "normalization": {"mean": list(NORMALIZATION_MEAN), "std": list(NORMALIZATION_STD)},
            "weights_enum": self.weights.name,
            "training_stage": self.current_stage,
            "training_config": self.config,
            "completed_epochs": self.completed_epochs,
            "completed_batches": self.completed_batches,
            "best_validation_loss": None if math.isinf(self.best_validation_loss) else self.best_validation_loss,
            "best_validation_accuracy": None if math.isinf(self.best_validation_accuracy) else self.best_validation_accuracy,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if include_optimizer and self.optimizer is not None:
            payload["optimizer_state_dict"] = self.optimizer.state_dict()
            if self.scaler is not None:
                payload["grad_scaler_state_dict"] = self.scaler.state_dict()
            payload["rng_state"] = torch.get_rng_state()
            payload["numpy_rng_state"] = np.random.get_state()
            payload["python_rng_state"] = random.getstate()
        return payload

    def save_latest(self) -> None:
        if self.model is None:
            return
        self.checkpoint_seconds += _save_checkpoint(
            self.latest_path, self.checkpoint_payload(include_optimizer=True)
        )

    def save_best(self, metrics: dict[str, Any], epoch: int, stage: str) -> None:
        if self.model is None:
            return
        payload = self.checkpoint_payload(include_optimizer=False)
        payload.update({"epoch": epoch, "stage": stage, "validation_metrics": metrics})
        self.checkpoint_seconds += _save_checkpoint(self.best_path, payload)
        self.best_validation_loss = metrics["loss"]
        self.best_validation_accuracy = metrics["accuracy"]
        self.best_epoch = epoch
        self.best_stage = stage

    def initialize(self) -> tuple[DataLoader, DataLoader, torch.Generator]:
        dataset_start = time.monotonic()
        self.class_names, class_to_index = load_class_mapping(self.args.split_dir / "class_names.json")
        try:
            self.integrity_report = validate_prepared_data(
                self.args.split_dir,
                self.args.dataset_root,
                self.class_names,
                class_to_index,
                self.output_dir,
            )
        except DatasetIntegrityError:
            report_path = self.output_dir / "dataset_validation.json"
            if report_path.is_file():
                self.integrity_report = json.loads(report_path.read_text(encoding="utf-8"))
            self.dataset_preparation_seconds = time.monotonic() - dataset_start
            raise
        generator = seed_everything(self.args.seed)
        setup_workers = self.args.num_workers
        if setup_workers is None:
            setup_workers = min(8, max(0, (os.cpu_count() or 2) // 2)) if self.device.type == "cuda" else 0
        self.args.num_workers = setup_workers
        train_loader, validation_loader = make_data_loaders(
            self.args.split_dir,
            self.args.dataset_root,
            self.weights,
            self.args.batch_size,
            setup_workers,
            generator,
            self.device,
        )
        self.dataset_preparation_seconds = time.monotonic() - dataset_start

        model_start = time.monotonic()
        self.model = build_model(len(self.class_names), pretrained=True).to(self.device)
        self.optimizer = make_stage_optimizer(self.model, "feature_extraction", self.args)
        self.scaler = _scaler_for(self.device, self.amp_enabled)
        self.model_initialization_seconds = time.monotonic() - model_start
        self.config = make_config(self.args, self.class_names, self.device, self.amp_enabled, self.gpu_info)
        _atomic_json(self.output_dir / "class_names.json", {"class_names": self.class_names, "class_to_index": {n: i for i, n in enumerate(self.class_names)}})
        _atomic_json(self.output_dir / "training_config.json", self.config)
        return train_loader, validation_loader, generator

    def train_epoch(self, loader: DataLoader, criterion: nn.Module, epoch: int, stage: str) -> dict[str, Any]:
        assert self.model is not None and self.optimizer is not None
        self.model.train()
        loss_sum = torch.zeros((), device=self.device, dtype=torch.float32)
        observed_labels: list[torch.Tensor] = []
        predicted_labels: list[torch.Tensor] = []
        sample_count = 0
        epoch_train_seconds = 0.0
        batch_durations: list[float] = []
        self.current_epoch = epoch
        self.current_stage = stage
        self.current_epoch_samples = 0

        iterator = iter(loader)
        for batch_index in range(len(loader)):
            expected_step = self.estimated_train_batch_seconds()
            if self.budget.started_at is not None and self.remaining() <= max(2.0, expected_step * 1.25):
                self.stop_reason = "runtime budget too low to safely start another training batch"
                break
            batch_started = time.monotonic()
            try:
                images, labels = next(iterator)
            except Exception as exc:
                raise RuntimeError(f"Training loader failed at epoch {epoch}, batch {batch_index + 1}; no samples were skipped: {exc}") from exc

            images = images.to(self.device, non_blocking=self.device.type == "cuda")
            labels = labels.to(self.device, non_blocking=self.device.type == "cuda")
            self.optimizer.zero_grad(set_to_none=True)
            with _autocast(self.device, self.amp_enabled):
                logits = self.model(images)
                loss = criterion(logits, labels)
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            pre_step_seconds = time.monotonic() - batch_started
            if self.budget.started_at is None:
                # This is intentionally immediately before the first optimizer
                # step. The first batch setup/forward/backward is reserved from
                # the budget so total training work still stays within 30 min.
                self.budget.start_before_first_step(pre_step_seconds)
            expected_step = self.estimated_train_batch_seconds()
            if self.remaining() <= max(0.25, expected_step * 1.1):
                self.optimizer.zero_grad(set_to_none=True)
                self.stop_reason = "runtime deadline reached before optimizer update"
                break

            step_started = time.monotonic()
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            batch_finished = time.monotonic()
            batch_duration = batch_finished - batch_started
            batch_durations.append(batch_duration)
            self.train_seconds_per_batch_samples.append(batch_duration)
            epoch_train_seconds += batch_duration
            self.training_seconds += batch_duration

            batch_size = int(labels.shape[0])
            sample_count += batch_size
            self.current_epoch_samples += batch_size
            self.total_samples_processed += batch_size
            self.completed_batches += 1
            loss_sum += loss.detach().float() * batch_size
            observed_labels.append(labels.detach())
            predicted_labels.append(logits.detach().argmax(dim=1))

            if self.device.type == "cuda":
                self.peak_gpu_memory_bytes = max(
                    self.peak_gpu_memory_bytes, torch.cuda.max_memory_allocated(self.device)
                )
            if self.completed_batches % self.args.checkpoint_every_batches == 0:
                self.save_latest()
            if self.completed_batches % 25 == 0:
                print(
                    f"stage={stage} epoch={epoch} batch={batch_index + 1}/{len(loader)} "
                    f"samples={self.current_epoch_samples}/{len(loader.dataset)} "
                    f"remaining={self.remaining():.1f}s",
                    flush=True,
                )

        completed = sample_count == len(loader.dataset)
        self.partial_epoch = {
            "epoch": epoch,
            "stage": stage,
            "training_complete": completed,
            "batches_completed": len(batch_durations),
            "samples_processed": sample_count,
            "dataset_fraction": sample_count / len(loader.dataset),
            "training_seconds": epoch_train_seconds,
        }
        if sample_count == 0:
            return {**self.partial_epoch, "metrics": None}
        labels_all = torch.cat(observed_labels).cpu().tolist()
        predictions_all = torch.cat(predicted_labels).cpu().tolist()
        metrics = _metric_bundle(labels_all, predictions_all, self.class_names)
        metrics["loss"] = float((loss_sum / sample_count).item())
        return {**self.partial_epoch, "metrics": metrics}

    def validate_epoch(
        self, loader: DataLoader, criterion: nn.Module
    ) -> tuple[dict[str, Any] | None, bool, float, str | None]:
        assert self.model is not None
        predicted: list[torch.Tensor] = []
        observed: list[torch.Tensor] = []
        loss_total = torch.zeros((), device=self.device, dtype=torch.float32)
        total = 0
        validation_batches: list[float] = []
        validation_start = time.monotonic()
        expected_per_batch = self.estimated_validation_batch_seconds()
        expected_total = len(loader) * expected_per_batch if expected_per_batch > 0 else 0.0
        safety_seconds = max(20.0, expected_total * 0.15)
        if self.budget.started_at is not None and expected_total + safety_seconds > self.remaining():
            return None, False, 0.0, "validation pass estimated to exceed remaining runtime budget"

        self.model.eval()
        iterator = iter(loader)
        with torch.inference_mode():
            for batch_index in range(len(loader)):
                if self.budget.started_at is not None:
                    remaining_batches = len(loader) - batch_index
                    estimate = statistics.median(validation_batches[-10:]) if validation_batches else expected_per_batch
                    if estimate > 0 and remaining_batches * estimate + max(10.0, estimate * 2) > self.remaining():
                        elapsed = time.monotonic() - validation_start
                        return None, False, elapsed, "validation pass stopped before deadline; partial validation not used for selection"
                batch_started = time.monotonic()
                try:
                    images, labels = next(iterator)
                except Exception as exc:
                    raise RuntimeError(f"Validation loader failed; no samples were skipped: {exc}") from exc
                images = images.to(self.device, non_blocking=self.device.type == "cuda")
                labels = labels.to(self.device, non_blocking=self.device.type == "cuda")
                with _autocast(self.device, self.amp_enabled):
                    logits = self.model(images)
                    loss = criterion(logits, labels)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                validation_batches.append(time.monotonic() - batch_started)
                self.validation_seconds_per_batch_samples.append(validation_batches[-1])
                size = int(labels.shape[0])
                total += size
                loss_total += loss.float() * size
                observed.append(labels.detach())
                predicted.append(logits.detach().argmax(dim=1))
                if batch_index % 50 == 0:
                    print(f"validation batch={batch_index + 1}/{len(loader)} remaining={self.remaining():.1f}s", flush=True)

        elapsed = time.monotonic() - validation_start
        if total != len(loader.dataset):
            raise RuntimeError(f"Validation processed {total} of {len(loader.dataset)} rows")
        metrics = _metric_bundle(torch.cat(observed).cpu().tolist(), torch.cat(predicted).cpu().tolist(), self.class_names)
        metrics["loss"] = float((loss_total / total).item())
        return metrics, True, elapsed, None

    def write_plots(self) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        completed = [record for record in self.history if record.get("train_loss") is not None]
        if not completed:
            return
        epochs = [record["epoch"] for record in completed]
        train_loss = [record.get("train_loss") for record in completed]
        validation_loss = [record.get("validation_loss") for record in completed]
        train_accuracy = [record.get("train_accuracy") for record in completed]
        validation_accuracy = [record.get("validation_accuracy") for record in completed]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, train_loss, label="Training")
        ax.plot(epochs, validation_loss, label="Validation")
        ax.set(title="Loss by completed epoch", xlabel="Epoch", ylabel="Loss")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(self.output_dir / "training_loss.png", dpi=150)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, train_accuracy, label="Training")
        ax.plot(epochs, validation_accuracy, label="Validation")
        ax.set(title="Accuracy by completed epoch", xlabel="Epoch", ylabel="Accuracy")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(self.output_dir / "training_accuracy.png", dpi=150)
        plt.close(fig)

    def write_report(self, status: str) -> None:
        end_to_end_seconds = self.elapsed_end_to_end()
        gpu_peak_mib = self.peak_gpu_memory_bytes / (1024**2) if self.peak_gpu_memory_bytes else None
        current_fraction = (
            self.current_epoch_samples / self.integrity_report["split_rows"]["train"]
            if self.integrity_report and self.integrity_report["split_rows"].get("train")
            else 0.0
        )
        lines = [
            "# AgroDisease AI remote training report",
            "",
            f"- Status: **{status}**",
            f"- Started (UTC): {self.run_started_utc}",
            f"- Architecture: EfficientNet-B0; classes: {len(self.class_names)}",
            f"- GPU: {self.gpu_info.get('name', 'CPU')} (CUDA: {self.gpu_info.get('cuda_available', False)})",
            f"- Batch size: {self.args.batch_size}; image size: {IMAGE_SIZE} × {IMAGE_SIZE}; AMP: {self.amp_enabled}",
            f"- Deadline: {self.args.deadline_minutes} minutes; measured budget elapsed: {self.budget.elapsed():.1f} seconds",
            f"- Dataset preparation: {getattr(self, 'dataset_preparation_seconds', 0.0):.1f} seconds",
            f"- Model initialization and pretrained-weight loading: {getattr(self, 'model_initialization_seconds', 0.0):.1f} seconds",
            f"- Training compute time: {self.training_seconds:.1f} seconds",
            f"- Validation time: {self.validation_seconds:.1f} seconds",
            f"- Checkpoint saving time: {self.checkpoint_seconds:.1f} seconds",
            f"- Total end-to-end script time: {end_to_end_seconds:.1f} seconds",
            f"- Completed epochs: {self.completed_epochs}; optimizer batches: {self.completed_batches}",
            f"- Samples processed in current epoch: {self.current_epoch_samples}/{self.integrity_report['split_rows']['train'] if self.integrity_report else 'unknown'} ({current_fraction:.2%})",
            f"- Total sample exposures: {self.total_samples_processed}",
            f"- Best validation checkpoint: {self.best_path if self.best_path.is_file() else 'not created; no complete validation pass selected a checkpoint'}",
            f"- Latest checkpoint: {self.latest_path if self.latest_path.is_file() else 'not yet saved'}",
            f"- Peak GPU memory allocated: {gpu_peak_mib:.1f} MiB" if gpu_peak_mib is not None else "- Peak GPU memory allocated: N/A (no CUDA training device)",
            f"- Test CSV accessed by this run: **No**",
            f"- Stop reason: {self.stop_reason or 'completed configured stage limits'}",
            "",
            "## Completed epoch records",
            "",
        ]
        if not self.history:
            lines.append("No epoch completed with a full train and validation pass; no validation metrics are reported.")
        else:
            lines += [
                "| Epoch | Stage | Train loss | Train acc | Val loss | Val acc | Macro F1 | Weighted F1 |",
                "|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
            for record in self.history:
                tm = record.get("train_metrics") or {}
                vm = record.get("validation_metrics") or {}
                def fmt(value: Any) -> str:
                    return f"{value:.4f}" if isinstance(value, (int, float)) else "—"
                lines.append(
                    f"| {record['epoch']} | {record['stage']} | {fmt(record.get('train_loss'))} | {fmt(tm.get('accuracy'))} | "
                    f"{fmt(record.get('validation_loss'))} | {fmt(vm.get('accuracy'))} | {fmt(vm.get('f1_macro'))} | {fmt(vm.get('f1_weighted'))} |"
                )
        if self.partial_epoch:
            lines += [
                "",
                "## Partial epoch",
                "",
                f"- Stage {self.partial_epoch['stage']}, epoch {self.partial_epoch['epoch']}: "
                f"{self.partial_epoch['samples_processed']} training images ({self.partial_epoch['dataset_fraction']:.2%} of one epoch); "
                f"{self.partial_epoch['batches_completed']} optimizer batches completed.",
                "- Partial epoch and validation data were not used to select a best checkpoint.",
            ]
        lines += [
            "",
            "## Data integrity",
            "",
            f"- Train rows checked: {self.integrity_report['split_rows']['train'] if self.integrity_report else 0}",
            f"- Validation rows checked: {self.integrity_report['split_rows']['validation'] if self.integrity_report else 0}",
            f"- Missing images: {len(self.integrity_report['missing_paths']) if self.integrity_report else 'not checked'}",
            f"- Corrupted images: {len(self.integrity_report['corrupted_images']) if self.integrity_report else 'not checked'}",
            f"- Unreadable images: {len(self.integrity_report['unreadable_images']) if self.integrity_report else 'not checked'}",
            "- Invalid images are reported and cause preflight to stop; no rows are silently skipped.",
            "",
            "Full training and final test evaluation are separate; no test metrics are present in this report.",
        ]
        self.report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def detect_gpu() -> dict[str, Any]:
    details: dict[str, Any] = {"cuda_available": torch.cuda.is_available(), "name": "CPU", "total_vram_bytes": None}
    if torch.cuda.is_available():
        device_index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device_index)
        free, total = torch.cuda.mem_get_info(device_index)
        details.update(
            {
                "name": props.name,
                "device_index": device_index,
                "total_vram_bytes": total,
                "free_vram_bytes": free,
                "total_vram_gib": total / 2**30,
                "free_vram_gib": free / 2**30,
            }
        )
    return details


def _classification_metric_fields(metrics: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {
        f"{prefix}_accuracy": metrics.get("accuracy"),
        f"{prefix}_precision_macro": metrics.get("precision_macro"),
        f"{prefix}_recall_macro": metrics.get("recall_macro"),
        f"{prefix}_f1_macro": metrics.get("f1_macro"),
        f"{prefix}_precision_weighted": metrics.get("precision_weighted"),
        f"{prefix}_recall_weighted": metrics.get("recall_weighted"),
        f"{prefix}_f1_weighted": metrics.get("f1_weighted"),
    }


def make_stage_optimizer(model: nn.Module, stage: str, args: argparse.Namespace) -> torch.optim.Optimizer:
    if stage == "feature_extraction":
        for parameter in model.features.parameters():
            parameter.requires_grad = False
        for parameter in model.classifier.parameters():
            parameter.requires_grad = True
        groups = [{"params": model.classifier.parameters(), "lr": args.head_learning_rate}]
    elif stage == "fine_tuning":
        for parameter in model.features.parameters():
            parameter.requires_grad = False
        for block in list(model.features.children())[-args.unfreeze_final_blocks :]:
            for parameter in block.parameters():
                parameter.requires_grad = True
        for parameter in model.classifier.parameters():
            parameter.requires_grad = True
        feature_parameters = [parameter for parameter in model.features.parameters() if parameter.requires_grad]
        groups = [
            {"params": feature_parameters, "lr": args.fine_tune_learning_rate},
            {"params": model.classifier.parameters(), "lr": args.head_learning_rate},
        ]
    else:
        raise ValueError(f"Unknown training stage: {stage}")
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def make_config(
    args: argparse.Namespace,
    class_names: list[str],
    device: torch.device,
    amp_enabled: bool,
    gpu_info: dict[str, Any],
) -> dict[str, Any]:
    return {
        "architecture": "EfficientNet-B0",
        "weights": EfficientNet_B0_Weights.DEFAULT.name,
        "num_classes": len(class_names),
        "class_names": class_names,
        "dataset_root": str(args.dataset_root),
        "split_dir": str(args.split_dir),
        "input_size": [IMAGE_SIZE, IMAGE_SIZE],
        "normalization_mean": list(NORMALIZATION_MEAN),
        "normalization_std": list(NORMALIZATION_STD),
        "training_augmentation": ["RandomResizedCrop(224, scale=(0.8, 1.0))", "RandomHorizontalFlip(0.5)", "RandomRotation(15)"],
        "validation_transform": "Resize(224,224), ToTensor, ImageNet Normalize; no augmentation",
        "stages": {
            "feature_extraction": {"features_trainable": False, "classifier_trainable": True, "head_learning_rate": args.head_learning_rate},
            "fine_tuning": {"unfrozen_final_feature_blocks": args.unfreeze_final_blocks, "feature_learning_rate": args.fine_tune_learning_rate, "head_learning_rate": args.head_learning_rate},
        },
        "optimizer": "AdamW",
        "weight_decay": args.weight_decay,
        "loss": "CrossEntropyLoss",
        "batch_size": args.batch_size,
        "max_epochs_per_stage": args.max_epochs_per_stage,
        "early_stopping_patience": args.patience,
        "deadline_minutes": args.deadline_minutes,
        "checkpoint_every_batches": args.checkpoint_every_batches,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "automatic_mixed_precision": amp_enabled,
        "seed": args.seed,
        "deterministic_algorithms": True,
        "device": str(device),
        "gpu": gpu_info,
        "test_csv_used": False,
    }


def _write_plots(output_dir: Path, history: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not history:
        return
    epochs = [record["epoch"] for record in history]
    plots = (
        ("train_loss", "validation_loss", "Loss", "training_loss.png"),
        ("train_accuracy", "validation_accuracy", "Accuracy", "training_accuracy.png"),
    )
    for train_key, validation_key, title, filename in plots:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, [r.get(train_key) for r in history], label="Training")
        ax.plot(epochs, [r.get(validation_key) for r in history], label="Validation")
        ax.set(title=f"{title} by epoch", xlabel="Epoch", ylabel=title)
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=150)
        plt.close(fig)


def _can_start_stage2(run: TrainingRun, train_loader: DataLoader, validation_loader: DataLoader) -> bool:
    if run.remaining() < run.args.stage2_min_remaining_seconds:
        return False
    estimate = run.estimated_epoch_seconds(train_loader, validation_loader)
    return estimate > 0 and run.remaining() >= estimate + run.args.stage2_safety_seconds


def run_training(args: argparse.Namespace) -> TrainingRun:
    run = TrainingRun(args)
    status = "failed"
    try:
        train_loader, validation_loader, _generator = run.initialize()
        assert run.model is not None
        criterion = nn.CrossEntropyLoss()
        if run.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(run.device)

        stages = ["feature_extraction"]
        stage_stale_epochs: dict[str, int] = {"feature_extraction": 0, "fine_tuning": 0}
        global_epoch = 0
        for stage in stages:
            run.current_stage = stage
            run.optimizer = make_stage_optimizer(run.model, stage, args)
            run.scaler = _scaler_for(run.device, run.amp_enabled)
            stage_start = time.monotonic()
            stage_completed = 0
            for stage_epoch in range(1, args.max_epochs_per_stage + 1):
                predicted_epoch = run.estimated_epoch_seconds(train_loader, validation_loader)
                if predicted_epoch > 0 and run.budget.started_at is not None and run.remaining() < predicted_epoch + args.epoch_safety_seconds:
                    run.stop_reason = "remaining budget is insufficient for another estimated full epoch and validation"
                    break
                global_epoch += 1
                epoch_start = time.monotonic()
                train_result = run.train_epoch(train_loader, criterion, global_epoch, stage)
                if not train_result["training_complete"]:
                    run.partial_epoch = train_result
                    run.save_latest()
                    run.save_history(in_progress=train_result)
                    break

                validation_estimate = run.estimated_validation_batch_seconds()
                if validation_estimate <= 0:
                    validation_estimate = run.estimated_train_batch_seconds()
                if validation_estimate > 0:
                    run.validation_seconds_per_batch = validation_estimate
                validation_metrics, validation_complete, val_elapsed, val_reason = run.validate_epoch(
                    validation_loader, criterion
                )
                run.validation_seconds += val_elapsed
                record = {
                    "epoch": global_epoch,
                    "stage_epoch": stage_epoch,
                    "stage": stage,
                    "training_complete": True,
                    "validation_complete": validation_complete,
                    "train_loss": train_result["metrics"]["loss"],
                    "train_metrics": train_result["metrics"],
                    "validation_loss": validation_metrics["loss"] if validation_complete and validation_metrics else None,
                    "validation_metrics": validation_metrics,
                    "train_samples_processed": train_result["samples_processed"],
                    "train_dataset_fraction": train_result["dataset_fraction"],
                    "train_batches_completed": train_result["batches_completed"],
                    "training_seconds": train_result["training_seconds"],
                    "validation_seconds": val_elapsed,
                    "epoch_duration_seconds": time.monotonic() - epoch_start,
                    "gpu_peak_memory_mib": run.peak_gpu_memory_bytes / (1024**2) if run.peak_gpu_memory_bytes else None,
                }
                run.history.append(record)
                run.completed_epochs += 1
                stage_completed += 1
                run.partial_epoch = None

                if validation_complete and validation_metrics:
                    loss = validation_metrics["loss"]
                    accuracy = validation_metrics["accuracy"]
                    improved = loss < run.best_validation_loss or (
                        loss == run.best_validation_loss and accuracy > run.best_validation_accuracy
                    )
                    if improved:
                        run.save_best(validation_metrics, global_epoch, stage)
                        stage_stale_epochs[stage] = 0
                    else:
                        stage_stale_epochs[stage] += 1
                if run.device.type == "cuda":
                    run.peak_gpu_memory_bytes = max(
                        run.peak_gpu_memory_bytes, torch.cuda.max_memory_allocated(run.device)
                    )
                run.save_latest()
                run.save_history()
                _write_plots(run.output_dir, run.history)
                print(
                    json.dumps(
                        {
                            "epoch": global_epoch,
                            "stage": stage,
                            "train_loss": record["train_loss"],
                            "train_accuracy": record["train_metrics"]["accuracy"],
                            "validation_complete": validation_complete,
                            "validation_loss": record["validation_loss"],
                            "validation_accuracy": validation_metrics.get("accuracy") if validation_metrics else None,
                            "remaining_budget_seconds": run.remaining(),
                            "stop_reason": val_reason,
                        }
                    ),
                    flush=True,
                )
                if not validation_complete:
                    run.stop_reason = val_reason
                    break
                if stage_stale_epochs[stage] >= args.patience:
                    run.stop_reason = f"early stopping patience reached in {stage}"
                    break
                if run.remaining() <= 0:
                    run.stop_reason = "runtime deadline reached after validation"
                    break
            run.stage_records.append(
                {"stage": stage, "completed_epochs": stage_completed, "duration_seconds": time.monotonic() - stage_start}
            )
            run.save_latest()
            run.save_history(in_progress=run.partial_epoch)

            stage_ended_by_patience = run.stop_reason == f"early stopping patience reached in {stage}"
            if stage == "feature_extraction" and (run.stop_reason is None or stage_ended_by_patience):
                if _can_start_stage2(run, train_loader, validation_loader):
                    run.stop_reason = None
                    stages.append("fine_tuning")
                else:
                    if stage_ended_by_patience:
                        run.stop_reason = "fine-tuning stage skipped because remaining runtime cannot safely cover an epoch and validation"
                    else:
                        run.stop_reason = "fine-tuning stage skipped because remaining runtime cannot safely cover an epoch and validation"
            if run.stop_reason is not None:
                break

        if run.stop_reason and run.remaining() <= 0:
            status = "stopped_at_runtime_deadline"
        elif run.best_path.is_file():
            status = "completed_or_stopped_with_validation_checkpoint"
        else:
            status = "stopped_without_complete_validation_checkpoint"
    except DatasetIntegrityError:
        run.stop_reason = "dataset integrity preflight failed; see dataset_validation.json"
        status = "aborted_dataset_integrity_failure"
        raise
    finally:
        if run.model is not None:
            try:
                run.save_latest()
            except Exception as exc:
                run.stop_reason = f"latest checkpoint save failed: {exc}"
                status = "checkpoint_save_error"
        try:
            run.save_history(in_progress=run.partial_epoch)
            run.write_plots()
            run.write_report(status)
        except Exception:
            if status != "aborted_dataset_integrity_failure":
                raise
    return run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--head-learning-rate", type=float, default=1e-3)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-epochs-per-stage", type=int, default=30)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--deadline-minutes", type=float, default=30.0)
    parser.add_argument("--stage2-min-remaining-seconds", type=float, default=300.0)
    parser.add_argument("--stage2-safety-seconds", type=float, default=90.0)
    parser.add_argument("--epoch-safety-seconds", type=float, default=30.0)
    parser.add_argument("--checkpoint-every-batches", type=int, default=50)
    parser.add_argument("--unfreeze-final-blocks", type=int, default=2)
    parser.add_argument("--validation-seconds-per-batch", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA automatic mixed precision")
    parser.add_argument("--allow-cpu", action="store_true", help="Explicitly allow slow CPU training; remote pipeline normally requires CUDA")
    args = parser.parse_args()
    if args.output_dir is None:
        run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        args.output_dir = DEFAULT_OUTPUT_ROOT / run_name
    if not 0 < args.deadline_minutes <= MAX_DEADLINE_MINUTES:
        parser.error("--deadline-minutes must be greater than zero and no more than 30")
    if min(args.batch_size, args.max_epochs_per_stage, args.patience, args.checkpoint_every_batches, args.unfreeze_final_blocks) < 1:
        parser.error("batch size, epochs, patience, checkpoint interval, and unfreeze block count must be positive")
    if args.head_learning_rate <= 0 or args.fine_tune_learning_rate <= 0 or args.weight_decay < 0:
        parser.error("learning rates must be positive and weight decay non-negative")
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("num-workers cannot be negative")
    if args.validation_seconds_per_batch is not None and args.validation_seconds_per_batch <= 0:
        parser.error("validation-seconds-per-batch must be positive")
    if not torch.cuda.is_available() and not args.allow_cpu:
        parser.error("CUDA is required for the remote runtime-limited pipeline; use --allow-cpu only for an intentional local run")
    return args


def main() -> None:
    args = parse_args()
    protected = [
        args.output_dir / "best_model.pth",
        args.output_dir / "latest_checkpoint.pth",
        args.output_dir / "efficientnet_b0.pth",
        args.output_dir / "class_names.json",
        args.output_dir / "training_config.json",
        args.output_dir / "training_history.json",
    ]
    if any(path.exists() for path in protected):
        raise FileExistsError(
            f"Training artifacts already exist in {args.output_dir}; choose a new remote run directory. "
            "Existing local model artifacts will not be overwritten."
        )
    if not torch.cuda.is_available():
        print("CUDA is unavailable; this script will run on CPU only if explicitly launched. No training was started by setup scripts.", flush=True)
    run = run_training(args)
    print(
        json.dumps(
            {
                "status": "training_pipeline_finished",
                "output_dir": str(run.output_dir),
                "completed_epochs": run.completed_epochs,
                "completed_batches": run.completed_batches,
                "current_epoch_training_fraction": (
                    run.current_epoch_samples / run.integrity_report["split_rows"]["train"]
                    if run.integrity_report and run.integrity_report["split_rows"]["train"]
                    else 0
                ),
                "best_checkpoint": str(run.best_path) if run.best_path.is_file() else None,
                "stop_reason": run.stop_reason,
                "test_csv_accessed": False,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
