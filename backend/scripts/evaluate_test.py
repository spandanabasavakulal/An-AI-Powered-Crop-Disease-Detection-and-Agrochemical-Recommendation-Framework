"""One-time final evaluation on the untouched PlantVillage test split.

This script is separate from training and requires --confirm-final so test.csv
cannot be consumed accidentally during tuning or checkpoint selection.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.models import EfficientNet_B0_Weights

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_efficientnet import PlantVillageCsvDataset  # noqa: E402


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=device)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError("Checkpoint is not an AgroDisease EfficientNet checkpoint")
    return payload


def validate_test_rows(
    test_csv: Path,
    dataset_root: Path,
    class_names: list[str],
    output_dir: Path,
) -> list[dict[str, Any]]:
    class_to_index = {name: index for index, name in enumerate(class_names)}
    rows: list[dict[str, Any]] = []
    issues: dict[str, list[dict[str, Any]]] = {
        "missing_paths": [], "corrupted_images": [], "unreadable_images": [], "label_errors": []
    }
    if not test_csv.is_file():
        issues["missing_paths"].append({"path": str(test_csv), "reason": "test CSV missing"})
    else:
        with test_csv.open("r", newline="", encoding="utf-8") as stream:
            for row_number, row in enumerate(csv.DictReader(stream), start=2):
                path = (dataset_root / Path(row["image_path"])).resolve()
                if not path.is_relative_to(dataset_root.resolve()):
                    issues["missing_paths"].append({"row": row_number, "path": row["image_path"], "reason": "path escapes dataset root"})
                    continue
                try:
                    label = int(row["label"])
                except (ValueError, TypeError):
                    label = -1
                class_name = row.get("class_name", "")
                if class_name not in class_to_index or class_to_index.get(class_name) != label:
                    issues["label_errors"].append({"row": row_number, "path": row["image_path"], "class_name": class_name, "label": label})
                if not path.is_file():
                    issues["missing_paths"].append({"row": row_number, "path": row["image_path"]})
                    continue
                try:
                    with Image.open(path) as image:
                        image.verify()
                except FileNotFoundError:
                    issues["missing_paths"].append({"row": row_number, "path": row["image_path"]})
                    continue
                except UnidentifiedImageError as exc:
                    issues["unreadable_images"].append({"row": row_number, "path": row["image_path"], "error": str(exc)})
                    continue
                except (OSError, ValueError) as exc:
                    issues["corrupted_images"].append({"row": row_number, "path": row["image_path"], "error": str(exc)})
                    continue
                rows.append({**row, "label": label})

    data_report = {"csv": str(test_csv), "rows_validated": len(rows), **issues}
    data_report["valid"] = not any(issues.values()) and bool(rows)
    (output_dir / "test_data_validation.json").write_text(
        json.dumps(data_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if not data_report["valid"]:
        raise RuntimeError("Test data integrity failed; no invalid test rows were silently dropped. See test_data_validation.json.")
    return rows


def make_test_loader(
    test_csv: Path,
    dataset_root: Path,
    weights: EfficientNet_B0_Weights,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    evaluation = transforms.Compose(
        [
            transforms.Resize((224, 224), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(tuple(weights.transforms().mean), tuple(weights.transforms().std)),
        ]
    )
    dataset = PlantVillageCsvDataset(test_csv, dataset_root, evaluation)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Remote training output directory containing best_model.pth")
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--confirm-final", action="store_true", help="Confirm that training and model selection are complete")
    args = parser.parse_args()
    if not args.confirm_final:
        parser.error("test evaluation is gated; pass --confirm-final only after all training/model selection is complete")
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("batch-size must be positive and num-workers cannot be negative")

    output_dir = args.output_dir or args.run_dir / "final_test_evaluation"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Evaluation output already exists; refusing a second evaluation: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.run_dir / "best_model.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Best validation checkpoint not found: {checkpoint_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(checkpoint_path, device)
    class_names = checkpoint["class_names"]
    if len(class_names) != 38:
        raise ValueError(f"Expected 38 checkpoint classes, found {len(class_names)}")
    validate_test_rows(args.split_dir / "test.csv", args.dataset_root, class_names, output_dir)

    weights = EfficientNet_B0_Weights.DEFAULT
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    loader = make_test_loader(args.split_dir / "test.csv", args.dataset_root, weights, args.batch_size, args.num_workers)

    y_true: list[int] = []
    y_pred: list[int] = []
    amp = device.type == "cuda"
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=amp)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits = model(images)
            y_true.extend(labels.tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())

    labels_order = list(range(len(class_names)))
    report = classification_report(
        y_true, y_pred, labels=labels_order, target_names=class_names, output_dict=True, zero_division=0
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_order, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_order, average="weighted", zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels_order)
    result = {
        "model_checkpoint": str(checkpoint_path),
        "test_csv": str(args.split_dir / "test.csv"),
        "test_examples_evaluated": len(y_true),
        "class_names": class_names,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_macro,
        "macro_recall": recall_macro,
        "macro_f1": f1_macro,
        "weighted_precision": precision_weighted,
        "weighted_recall": recall_weighted,
        "weighted_f1": f1_weighted,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "device": str(device),
    }
    (output_dir / "test_evaluation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(18, 16))
    image = ax.imshow(matrix, cmap="Blues", interpolation="nearest")
    ax.set(title="PlantVillage test confusion matrix", xlabel="Predicted class", ylabel="True class")
    ax.set_xticks(np.arange(len(class_names)), class_names, rotation=90, fontsize=7)
    ax.set_yticks(np.arange(len(class_names)), class_names, fontsize=7)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    lines = [
        "# Final PlantVillage test evaluation",
        "",
        "This evaluation was run after model selection on the validation set. The test split was not used during training or checkpoint selection.",
        "",
        f"- Checkpoint: `{checkpoint_path}`",
        f"- Test examples: {len(y_true)}",
        f"- Accuracy: {result['accuracy']:.4f}",
        f"- Macro precision / recall / F1: {precision_macro:.4f} / {recall_macro:.4f} / {f1_macro:.4f}",
        f"- Weighted precision / recall / F1: {precision_weighted:.4f} / {recall_weighted:.4f} / {f1_weighted:.4f}",
        "",
        "## Per-class classification report",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in class_names:
        values = report[name]
        lines.append(
            f"| `{name}` | {values['precision']:.4f} | {values['recall']:.4f} | {values['f1-score']:.4f} | {int(values['support'])} |"
        )
    lines += ["", "## Confusion matrix", "", "See `confusion_matrix.png`.", ""]
    (output_dir / "test_evaluation.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Final test evaluation saved to {output_dir}")
    print(json.dumps({key: result[key] for key in ("test_examples_evaluated", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_precision", "weighted_recall", "weighted_f1")}, indent=2))


if __name__ == "__main__":
    main()
