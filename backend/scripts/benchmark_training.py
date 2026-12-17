"""Benchmark the prepared EfficientNet-B0 training and validation pipelines.

Runs a small number of batch-32 steps only. It never opens test.csv, writes a
checkpoint, or trains a full epoch.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import EfficientNet_B0_Weights

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from train_efficientnet import (  # noqa: E402
    DATASET_REPO,
    PROJECT_ROOT,
    SPLIT_DIR,
    PlantVillageCsvDataset,
    build_model,
    make_transforms,
    seed_everything,
)

REPORT_PATH = PROJECT_ROOT / "results" / "training" / "training_benchmark.md"
BENCHMARK_BATCH_SIZE = 32
MEASURED_BATCHES = 5
MIN_AVAILABLE_RAM_GIB_FOR_BATCH_32 = 3.0


def windows_memory_status() -> dict[str, float | int] | None:
    """Return system RAM state using the Windows GlobalMemoryStatusEx API."""
    if os.name != "nt":
        return None

    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return {
        "total_gib": status.ullTotalPhys / 2**30,
        "available_gib": status.ullAvailPhys / 2**30,
        "memory_load_percent": int(status.dwMemoryLoad),
    }


def peak_process_ram_mib() -> float | None:
    """Return the process's peak working set on Windows."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    size_t = ctypes.c_size_t

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", size_t),
            ("WorkingSetSize", size_t),
            ("QuotaPeakPagedPoolUsage", size_t),
            ("QuotaPagedPoolUsage", size_t),
            ("QuotaPeakNonPagedPoolUsage", size_t),
            ("QuotaNonPagedPoolUsage", size_t),
            ("PagefileUsage", size_t),
            ("PeakPagefileUsage", size_t),
            ("PrivateUsage", size_t),
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    get_process_memory_info = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    get_process_memory_info.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    get_process_memory_info.restype = wintypes.BOOL
    process = kernel32.GetCurrentProcess()
    ok = get_process_memory_info(process, ctypes.byref(counters), counters.cb)
    return counters.PeakWorkingSetSize / (1024**2) if ok else None


def cpu_name() -> str:
    if os.name == "nt":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            with key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return "Unknown (CPU name query unavailable)"


def gpu_details() -> dict[str, Any]:
    details: dict[str, Any] = {
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "cuda_device_count": torch.cuda.device_count(),
        "nvidia_smi_available": shutil.which("nvidia-smi") is not None,
        "available_memory_gib": None,
        "devices": [],
    }
    if torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        details["available_memory_gib"] = free_bytes / 2**30
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            details["devices"].append(
                {
                    "name": props.name,
                    "total_memory_gib": props.total_memory / 2**30,
                    "available_memory_gib": free_bytes / 2**30,
                    "reported_total_memory_gib": total_bytes / 2**30,
                }
            )
    smi = shutil.which("nvidia-smi")
    if smi:
        result = subprocess.run(
            [smi, "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        details["nvidia_smi_output"] = result.stdout.strip() or result.stderr.strip()
    return details


def validate_mapping_and_splits(split_dir: Path, class_names: list[str]) -> dict[str, int]:
    """Check CSV labels use the saved mapping; only train/validation are read."""
    class_to_index = {name: index for index, name in enumerate(class_names)}
    counts: dict[str, int] = {}
    for split_name in ("train", "validation"):
        split_path = split_dir / f"{split_name}.csv"
        if not split_path.is_file():
            raise FileNotFoundError(split_path)
        with split_path.open("r", newline="", encoding="utf-8") as csv_file:
            rows = csv.DictReader(csv_file)
            count = 0
            for row in rows:
                if row["class_name"] not in class_to_index:
                    raise ValueError(f"Unknown class in {split_path}: {row['class_name']}")
                if int(row["label"]) != class_to_index[row["class_name"]]:
                    raise ValueError(f"Class mapping mismatch in {split_path}: {row['image_path']}")
                image_path = DATASET_REPO / Path(row["image_path"])
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
                count += 1
        counts[split_name] = count
    return counts


def train_batch(model: nn.Module, batch: tuple[torch.Tensor, torch.Tensor], optimizer: torch.optim.Optimizer,
                criterion: nn.Module, device: torch.device) -> None:
    images, labels = batch
    images = images.to(device)
    labels = labels.to(device)
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(images), labels)
    loss.backward()
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss during the training benchmark")


def measure_training(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, Any]:
    iterator = iter(loader)
    model.train()
    warmup_start = time.perf_counter()
    train_batch(model, next(iterator), optimizer, criterion, device)
    warmup_seconds = time.perf_counter() - warmup_start

    durations: list[float] = []
    images_processed = 0
    for _ in range(MEASURED_BATCHES):
        batch_start = time.perf_counter()
        batch = next(iterator)
        actual_batch = int(batch[1].shape[0])
        train_batch(model, batch, optimizer, criterion, device)
        durations.append(time.perf_counter() - batch_start)
        images_processed += actual_batch
    elapsed = sum(durations)
    mean_batch = elapsed / len(durations)
    return {
        "warmup_batch_seconds": warmup_seconds,
        "measured_batches": len(durations),
        "images_processed": images_processed,
        "batch_size": BENCHMARK_BATCH_SIZE,
        "batch_time_seconds_mean": mean_batch,
        "batch_time_seconds_min": min(durations),
        "batch_time_seconds_max": max(durations),
        "images_per_second": images_processed / elapsed,
        "benchmark_elapsed_seconds": elapsed,
    }


def measure_validation(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> dict[str, Any]:
    iterator = iter(loader)
    model.eval()
    with torch.inference_mode():
        warmup_start = time.perf_counter()
        images, _labels = next(iterator)
        _ = model(images.to(device))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        warmup_seconds = time.perf_counter() - warmup_start

        durations: list[float] = []
        images_processed = 0
        for _ in range(MEASURED_BATCHES):
            batch_start = time.perf_counter()
            images, _labels = next(iterator)
            _ = model(images.to(device))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            durations.append(time.perf_counter() - batch_start)
            images_processed += int(images.shape[0])
    elapsed = sum(durations)
    return {
        "warmup_batch_seconds": warmup_seconds,
        "measured_batches": len(durations),
        "images_processed": images_processed,
        "batch_size": BENCHMARK_BATCH_SIZE,
        "batch_time_seconds_mean": elapsed / len(durations),
        "batch_time_seconds_min": min(durations),
        "batch_time_seconds_max": max(durations),
        "images_per_second": images_processed / elapsed,
        "benchmark_elapsed_seconds": elapsed,
        "augmentation_applied": False,
        "gradients_enabled": False,
    }


def write_report(report: dict[str, Any]) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    train = report["training_benchmark"]
    validation = report["validation_benchmark"]
    estimate = report["epoch_estimate"]
    ram = report["ram"]
    gpu = report["gpu"]
    peak_ram_text = (
        f"{ram['peak_process_working_set_mib']:.0f} MiB"
        if ram["peak_process_working_set_mib"] is not None
        else "unavailable"
    )
    peak_gpu_text = (
        f"{report['peak_gpu_memory_mib']:.0f} MiB"
        if report["peak_gpu_memory_mib"] is not None
        else "N/A (CPU-only build)"
    )
    lines = [
        "# EfficientNet-B0 training readiness benchmark",
        "",
        f"- Run time (UTC): {report['timestamp_utc']}",
        f"- CPU: {report['cpu_model']} ({report['logical_cpu_count']} logical processors)",
        f"- PyTorch: {report['torch_version']}",
        f"- RAM: {ram['total_gib']:.2f} GiB total; {ram['available_before_gib']:.2f} GiB available before benchmark; peak process working set {peak_ram_text}",
        f"- NVIDIA/CUDA: {'available' if gpu['cuda_available'] else 'unavailable'}; `nvidia-smi` {'present' if gpu['nvidia_smi_available'] else 'not found'}",
        f"- Available GPU memory: {gpu['available_memory_gib']:.2f} GiB" if gpu["available_memory_gib"] is not None else "- Available GPU memory: N/A; no CUDA-visible device.",
        f"- Dataset split paths: `{report['train_csv']}`, `{report['validation_csv']}`",
        f"- Test CSV accessed: **No** (training and selection load only train/validation CSVs)",
        f"- Class map: {report['class_count']} labels from `{report['class_names_json']}`; train/validation row and label checks passed.",
        "",
        "## Pretrained weights and model",
        "",
        f"- Torchvision weights enum: `{report['weights_name']}`",
        f"- Official URL: {report['weights_url']}",
        f"- Local checkpoint: `{report['weights_cache_path']}` ({report['weights_cache_bytes']:,} bytes)",
        f"- Official SHA-prefix validation and model load: {'passed' if report['pretrained_weights_verified'] else 'failed'}",
        f"- Architecture: EfficientNet-B0; pretrained classifier had {report['imagenet_output_classes']} outputs; replacement classifier has {report['class_count']} outputs.",
        f"- Parameters: {report['parameter_count']:,}",
        "",
        "## Input pipeline",
        "",
        f"- RGB input size: 224 × 224; ImageNet mean `{report['normalization_mean']}`; std `{report['normalization_std']}`.",
        "- Training-only transforms: RandomResizedCrop (scale 0.8–1.0), horizontal flip, and ±15° rotation.",
        "- Validation transforms: deterministic resize to 224 × 224; no augmentation; evaluation mode and inference/no-grad context.",
        "",
        "## Checkpoint and reproducibility review",
        "",
        "- Best checkpoint is saved to `model/efficientnet_b0.pth` when validation loss improves; validation accuracy breaks exact loss ties.",
        "- Per-epoch train/validation loss and accuracy are logged to `model/training_history.json`; run configuration is logged to `model/training_config.json`.",
        "- Default seed 42 seeds Python, NumPy, PyTorch, and the shuffled training DataLoader; deterministic algorithms are enabled with `warn_only=True`.",
        "- Early stopping monitors validation loss. The test CSV is not loaded for optimization, early stopping, or checkpoint selection.",
        "",
        "## Batch-32 benchmark",
        "",
        f"- Training: {train['images_processed']} images over {train['measured_batches']} measured optimizer steps, plus one warm-up step.",
        f"- Training mean batch time: {train['batch_time_seconds_mean']:.3f} s; images/second: {train['images_per_second']:.2f}.",
        f"- Validation: {validation['images_processed']} images over {validation['measured_batches']} measured batches, plus one warm-up batch.",
        f"- Validation mean batch time: {validation['batch_time_seconds_mean']:.3f} s; images/second: {validation['images_per_second']:.2f}.",
        f"- Peak GPU memory: {peak_gpu_text}.",
        "- Benchmark-only optimizer updates were discarded; no model checkpoint or training metrics were saved.",
        "",
        "## Full-run estimate",
        "",
        f"- Training set: {estimate['train_images']:,} images; validation set: {estimate['validation_images']:,} images.",
        f"- At batch size {BENCHMARK_BATCH_SIZE}: approximately {estimate['train_batches_per_epoch']:,} training batches and {estimate['validation_batches_per_epoch']:,} validation batches per epoch.",
        f"- Estimated training pass: {estimate['training_hours_per_epoch']:.2f} hours/epoch.",
        f"- Estimated validation pass: {estimate['validation_hours_per_epoch']:.2f} hours/epoch.",
        f"- Estimated combined epoch: {estimate['combined_hours_per_epoch']:.2f} hours; 10 epochs: {estimate['ten_epoch_hours']:.2f} hours.",
        "- Estimates linearly extrapolate the measured batch throughput and exclude startup, checkpoint I/O, thermal throttling, and early stopping. Treat them as planning estimates, not guarantees.",
        "",
        "## Recommendation",
        "",
        report["recommendation"],
        "",
        "Full training was not started.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    seed_everything(42)
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cpu_model": cpu_name(),
        "logical_cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "gpu": gpu_details(),
    }
    memory_before = windows_memory_status()
    if memory_before is None:
        raise RuntimeError("RAM safety checks for batch 32 are only implemented for Windows")
    split_info = json.loads((SPLIT_DIR / "class_names.json").read_text(encoding="utf-8"))
    class_names = split_info["class_names"]
    split_counts = validate_mapping_and_splits(SPLIT_DIR, class_names)
    train_transform, validation_transform = make_transforms(EfficientNet_B0_Weights.DEFAULT)

    # The training/evaluation code paths below only construct these two datasets;
    # test.csv is neither opened nor enumerated.
    train_data = PlantVillageCsvDataset(SPLIT_DIR / "train.csv", DATASET_REPO, train_transform)
    validation_data = PlantVillageCsvDataset(
        SPLIT_DIR / "validation.csv", DATASET_REPO, validation_transform
    )
    if split_counts["train"] != len(train_data) or split_counts["validation"] != len(validation_data):
        raise ValueError("Split CSV count mismatch")

    weights = EfficientNet_B0_Weights.DEFAULT
    torch.hub.set_dir(str(PROJECT_ROOT / ".cache" / "torch" / "hub"))
    weight_cache = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    model = build_model(len(class_names), pretrained=True)
    state = weights.get_state_dict(progress=False, check_hash=True)
    weights_verified = torch.equal(model.features[0][0].weight.detach().cpu(), state["features.0.0.weight"])
    imagenet_output_classes = int(state["classifier.1.weight"].shape[0])
    del state
    if not weights_verified or not weight_cache.is_file():
        raise RuntimeError("Could not verify the loaded official EfficientNet-B0 checkpoint")

    peak_gpu_mib: float | None = None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    memory_after_model = windows_memory_status()
    available_after_model = memory_after_model["available_gib"] if memory_after_model else 0.0
    if available_after_model < MIN_AVAILABLE_RAM_GIB_FOR_BATCH_32 and device.type == "cpu":
        raise MemoryError(
            f"Only {available_after_model:.2f} GiB RAM remains; skipping batch-32 benchmark for safety"
        )

    train_loader = DataLoader(
        train_data, batch_size=BENCHMARK_BATCH_SIZE, shuffle=False, num_workers=0,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_data, batch_size=BENCHMARK_BATCH_SIZE, shuffle=False, num_workers=0,
        pin_memory=device.type == "cuda",
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    training_benchmark = measure_training(model, train_loader, criterion, optimizer, device)
    validation_benchmark = measure_validation(model, validation_loader, device)
    if device.type == "cuda":
        peak_gpu_mib = torch.cuda.max_memory_allocated(device) / (1024**2)

    memory_after = windows_memory_status()
    peak_ram = peak_process_ram_mib()
    train_batches = math.ceil(len(train_data) / BENCHMARK_BATCH_SIZE)
    validation_batches = math.ceil(len(validation_data) / BENCHMARK_BATCH_SIZE)
    estimated_train_seconds = train_batches * training_benchmark["batch_time_seconds_mean"]
    estimated_validation_seconds = validation_batches * validation_benchmark["batch_time_seconds_mean"]
    combined = estimated_train_seconds + estimated_validation_seconds

    training_source = (SCRIPT_DIR / "train_efficientnet.py").read_text(encoding="utf-8")
    test_path_opened = 'split_dir / "test.csv"' in training_source or "split_dir / 'test.csv'" in training_source
    if test_path_opened:
        raise RuntimeError("Training script contains a test.csv access path")

    report.update(
        {
            "train_csv": str((SPLIT_DIR / "train.csv").relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "validation_csv": str((SPLIT_DIR / "validation.csv").relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "class_names_json": str((SPLIT_DIR / "class_names.json").relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "train_images": split_counts["train"],
            "validation_images": split_counts["validation"],
            "class_count": len(class_names),
            "weights_name": weights.name,
            "weights_url": weights.url,
            "weights_cache_path": str(weight_cache),
            "weights_cache_bytes": weight_cache.stat().st_size,
            "pretrained_weights_verified": weights_verified,
            "imagenet_output_classes": imagenet_output_classes,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "normalization_mean": list(weights.transforms().mean),
            "normalization_std": list(weights.transforms().std),
            "training_benchmark": training_benchmark,
            "validation_benchmark": validation_benchmark,
            "ram": {
                "total_gib": memory_before["total_gib"],
                "available_before_gib": memory_before["available_gib"],
                "available_after_model_gib": available_after_model,
                "available_after_benchmark_gib": memory_after["available_gib"] if memory_after else None,
                "peak_process_working_set_mib": peak_ram,
            },
            "peak_gpu_memory_mib": peak_gpu_mib,
            "epoch_estimate": {
                "train_images": len(train_data),
                "validation_images": len(validation_data),
                "train_batches_per_epoch": train_batches,
                "validation_batches_per_epoch": validation_batches,
                "training_hours_per_epoch": estimated_train_seconds / 3600,
                "validation_hours_per_epoch": estimated_validation_seconds / 3600,
                "combined_hours_per_epoch": combined / 3600,
                "ten_epoch_hours": combined * 10 / 3600,
            },
            "recommendation": (
                "Use batch size 32 for the approved run if the measured peak working set and remaining system RAM remain within the reported limits. "
                "Start with learning rate 1e-4, AdamW, seed 42, and a 3-epoch pilot (`--epochs 3`); if throughput and validation behavior are acceptable, "
                "a later run can allow up to 10 epochs with patience 3. Keep num_workers=0 on this Windows CPU setup."
            ),
        }
    )
    write_report(report)
    print(json.dumps({
        "report": str(REPORT_PATH),
        "pretrained_weights_verified": weights_verified,
        "training_images_per_second": training_benchmark["images_per_second"],
        "training_batch_seconds": training_benchmark["batch_time_seconds_mean"],
        "validation_images_per_second": validation_benchmark["images_per_second"],
        "peak_process_working_set_mib": peak_ram,
        "estimated_combined_hours_per_epoch": combined / 3600,
        "test_csv_accessed": False,
        "full_training_started": False,
    }, indent=2))


if __name__ == "__main__":
    main()
