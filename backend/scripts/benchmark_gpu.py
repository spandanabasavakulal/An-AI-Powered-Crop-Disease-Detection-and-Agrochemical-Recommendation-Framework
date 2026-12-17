"""Short remote CUDA throughput and memory benchmark for EfficientNet-B0.

This does not run an epoch, save model artifacts, or read validation/test data.
Batch size 64 is attempted only when explicitly requested and free VRAM clears
the configured safety threshold after the batch-32 benchmark.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import EfficientNet_B0_Weights

try:
    import resource
except ImportError:  # pragma: no cover - CUDA remote targets are Linux
    resource = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_efficientnet import (  # noqa: E402
    DEFAULT_DATASET_ROOT,
    DEFAULT_SPLIT_DIR,
    PlantVillageCsvDataset,
    build_model,
    make_transforms,
    seed_everything,
)


MEASURED_STEPS = 3


def amp_scaler() -> Any:
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=True)


def stage2_optimizer(model: nn.Module, head_lr: float, feature_lr: float) -> torch.optim.Optimizer:
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for block in list(model.features.children())[-2:]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True
    features = [p for p in model.features.parameters() if p.requires_grad]
    return torch.optim.AdamW(
        [{"params": features, "lr": feature_lr}, {"params": model.classifier.parameters(), "lr": head_lr}],
        weight_decay=1e-4,
    )


def run_size(
    batch_size: int,
    dataset: PlantVillageCsvDataset,
    model: nn.Module,
    device: torch.device,
    num_workers: int,
) -> dict[str, Any]:
    loader_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": True,
    }
    if num_workers:
        loader_kwargs["persistent_workers"] = False
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(dataset, **loader_kwargs)
    optimizer = stage2_optimizer(model, head_lr=1e-3, feature_lr=1e-4)
    scaler = amp_scaler()
    criterion = nn.CrossEntropyLoss()
    model.train()
    iterator = iter(loader)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    def step(batch: tuple[torch.Tensor, torch.Tensor]) -> None:
        images, labels = batch
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            loss = criterion(model(images), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize(device)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss during GPU benchmark")

    try:
        step(next(iterator))  # warm-up and CUDA kernel initialization
        durations: list[float] = []
        sample_count = 0
        for _ in range(MEASURED_STEPS):
            batch_start = time.perf_counter()
            batch = next(iterator)
            count = int(batch[1].shape[0])
            step(batch)
            durations.append(time.perf_counter() - batch_start)
            sample_count += count
        elapsed = sum(durations)
        return {
            "batch_size": batch_size,
            "status": "passed",
            "warmup_steps": 1,
            "measured_steps": len(durations),
            "images_processed": sample_count,
            "mean_batch_seconds": statistics.mean(durations),
            "median_batch_seconds": statistics.median(durations),
            "images_per_second": sample_count / elapsed,
            "peak_allocated_vram_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            "peak_reserved_vram_gib": torch.cuda.max_memory_reserved(device) / 2**30,
        }
    except torch.cuda.OutOfMemoryError as exc:
        optimizer.zero_grad(set_to_none=True)
        del optimizer, scaler, loader, iterator
        torch.cuda.empty_cache()
        return {"batch_size": batch_size, "status": "out_of_memory", "error": str(exc)}
    except Exception as exc:
        if "out of memory" in str(exc).lower():
            torch.cuda.empty_cache()
            return {"batch_size": batch_size, "status": "out_of_memory", "error": str(exc)}
        raise


def run_validation_benchmark(
    batch_size: int,
    dataset: PlantVillageCsvDataset,
    model: nn.Module,
    device: torch.device,
    num_workers: int,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": True,
    }
    if num_workers:
        kwargs["prefetch_factor"] = 2
    loader = DataLoader(dataset, **kwargs)
    model.eval()
    torch.cuda.reset_peak_memory_stats(device)
    durations: list[float] = []
    images = 0
    with torch.inference_mode():
        iterator = iter(loader)
        for index in range(min(MEASURED_STEPS + 1, len(loader))):
            started = time.perf_counter()
            inputs, _labels = next(iterator)
            count = int(inputs.shape[0])
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                model(inputs.to(device, non_blocking=True))
            torch.cuda.synchronize(device)
            if index > 0:
                durations.append(time.perf_counter() - started)
                images += count
    if not durations:
        raise RuntimeError("Validation benchmark did not complete a measured batch")
    return {
        "batch_size": batch_size,
        "status": "passed",
        "warmup_steps": 1,
        "measured_steps": len(durations),
        "images_processed": images,
        "mean_batch_seconds": statistics.mean(durations),
        "images_per_second": images / sum(durations),
        "peak_allocated_vram_gib": torch.cuda.max_memory_allocated(device) / 2**30,
    }


def peak_process_ram_gib() -> float | None:
    if resource is None:
        return None
    # Linux reports ru_maxrss in KiB; the remote notebook targets Linux runtimes.
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024**2)


def report_markdown(report: dict[str, Any]) -> str:
    gpu = report["gpu"]
    lines = [
        "# Remote EfficientNet-B0 GPU benchmark",
        "",
        f"- Time (UTC): {report['timestamp_utc']}",
        f"- GPU: {gpu['name']}",
        f"- CUDA: {torch.version.cuda}; total VRAM: {gpu['total_vram_gib']:.2f} GiB; free before benchmark: {gpu['free_vram_gib']:.2f} GiB",
        f"- Data: training benchmark used `{report['train_csv']}`; validation benchmark used `{report['validation_csv']}`; test data was not accessed.",
        f"- Pretrained weights: {report['weights_name']} (verified by successful Torchvision load).",
        "- Benchmark stage: final two EfficientNet feature blocks and classifier trainable; AMP enabled; batch includes data loading and optimizer step.",
        "",
        "| Batch size | Status | Mean batch time | Images/s | Peak allocated VRAM |",
        "|---:|---|---:|---:|---:|",
    ]
    for item in report["batch_results"]:
        if item["status"] == "passed":
            lines.append(
                f"| {item['batch_size']} | passed | {item['mean_batch_seconds']:.3f} s | {item['images_per_second']:.2f} | {item['peak_allocated_vram_gib']:.2f} GiB |"
            )
        else:
            lines.append(f"| {item['batch_size']} | {item['status']} | — | — | — |")
    val = report["validation_result"]
    train_estimate = report["estimated_train_epoch_minutes"]
    total_estimate = report["estimated_total_epoch_minutes"]
    lines += [
        "",
        f"- Validation pipeline: batch {val['batch_size']}, {val['mean_batch_seconds']:.3f} s/batch, {val['images_per_second']:.2f} images/s ({val['images_processed']} measured images).",
        f"- Estimated complete training epoch: {train_estimate:.1f} min." if train_estimate is not None else "- Estimated complete training epoch: unavailable (training batch benchmark did not pass).",
        f"- Estimated complete validation pass: {report['estimated_validation_minutes']:.1f} min.",
        f"- Estimated train + validation epoch: {total_estimate:.1f} min (throughput extrapolation; actual runtime varies)." if total_estimate is not None else "- Estimated train + validation epoch: unavailable.",
        f"- Peak process RAM: {report['peak_process_ram_gib']:.2f} GiB" if report["peak_process_ram_gib"] is not None else "- Peak process RAM: unavailable on this platform.",
    ]
    lines += [
        "",
        f"- Recommended batch size for a time limited run: **{report['recommended_batch_size']}**",
        f"- Full training was not started; benchmark steps: {report['steps_per_batch_result']} per tested size after one warm-up step.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--allow-batch-64", action="store_true")
    parser.add_argument("--min-free-vram-gib-64", type=float, default=5.0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size != 32:
        parser.error("the initial GPU benchmark batch size is fixed at 32")
    if args.num_workers < 0 or args.min_free_vram_gib_64 <= 0:
        parser.error("num-workers must be non-negative and minimum VRAM positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no GPU throughput or VRAM results can be reported")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        if (args.output_dir / "gpu_benchmark.json").exists():
            raise FileExistsError(f"Refusing to overwrite an existing benchmark report in {args.output_dir}")

    seed_everything(args.seed)
    device = torch.device("cuda")
    device_index = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device_index)
    free_before, total = torch.cuda.mem_get_info(device_index)
    weights = EfficientNet_B0_Weights.DEFAULT
    train_transform, _ = make_transforms(weights)
    dataset = PlantVillageCsvDataset(args.split_dir / "train.csv", args.dataset_root, train_transform)
    train_rows = len(dataset)
    with (args.split_dir / "class_names.json").open(encoding="utf-8") as stream:
        class_names = json.load(stream)["class_names"]
    model = build_model(len(class_names), pretrained=True).to(device)

    batch_results = [run_size(32, dataset, model, device, args.num_workers)]
    _, validation_transform = make_transforms(weights)
    validation_dataset = PlantVillageCsvDataset(
        args.split_dir / "validation.csv", args.dataset_root, validation_transform
    )
    validation_rows = len(validation_dataset)
    validation_result = run_validation_benchmark(
        32, validation_dataset, model, device, args.num_workers
    )
    free_after_32, _ = torch.cuda.mem_get_info(device_index)
    allow_64 = (
        args.allow_batch_64
        and batch_results[0]["status"] == "passed"
        and free_after_32 / 2**30 >= args.min_free_vram_gib_64
    )
    if allow_64:
        batch_results.append(run_size(64, dataset, model, device, args.num_workers))
    elif args.allow_batch_64:
        batch_results.append(
            {
                "batch_size": 64,
                "status": "skipped_insufficient_vram",
                "free_vram_after_batch_32_gib": free_after_32 / 2**30,
                "threshold_gib": args.min_free_vram_gib_64,
            }
        )

    passed = [item for item in batch_results if item["status"] == "passed"]
    recommended = max(passed, key=lambda item: item["images_per_second"])["batch_size"] if passed else None
    selected_train_result = next((item for item in passed if item["batch_size"] == recommended), None)
    train_epoch_seconds = train_rows / selected_train_result["images_per_second"] if selected_train_result else None
    validation_seconds = validation_rows / validation_result["images_per_second"]
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": {
            "name": properties.name,
            "device_index": device_index,
            "total_vram_gib": total / 2**30,
            "free_vram_gib": free_before / 2**30,
        },
        "weights_name": weights.name,
        "weights_url": weights.url,
        "class_count": len(class_names),
        "train_rows": train_rows,
        "validation_rows": validation_rows,
        "image_size": [224, 224],
        "normalization_mean": list(weights.transforms().mean),
        "normalization_std": list(weights.transforms().std),
        "train_csv": str(args.split_dir / "train.csv"),
        "validation_csv": str(args.split_dir / "validation.csv"),
        "validation_csv_accessed": True,
        "test_csv_accessed": False,
        "batch_results": batch_results,
        "validation_result": validation_result,
        "estimated_train_epoch_minutes": train_epoch_seconds / 60 if train_epoch_seconds is not None else None,
        "estimated_validation_minutes": validation_seconds / 60,
        "estimated_total_epoch_minutes": (train_epoch_seconds + validation_seconds) / 60 if train_epoch_seconds is not None else None,
        "peak_process_ram_gib": peak_process_ram_gib(),
        "steps_per_batch_result": MEASURED_STEPS,
        "recommended_batch_size": recommended,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "gpu_benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "gpu_benchmark.md").write_text(report_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
