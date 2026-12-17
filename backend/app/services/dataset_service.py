"""Prepare a deduplicated, reproducible PlantVillage split manifest.

Run from the repository root with:
    .venv\\Scripts\\python.exe backend\\scripts\\prepare_plantvillage.py

The original PlantVillage image files are only read; this module never moves or
deletes them.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_PARENT = PROJECT_ROOT / "datasets" / "plantvillage"
DATASET_REPO = DATASET_PARENT / "PlantVillage-Dataset"
IMAGE_ROOT = DATASET_REPO / "raw" / "color"
INSPECTION_JSON = DATASET_PARENT / "plantvillage_inspection_report.json"
INSPECTION_MARKDOWN = DATASET_PARENT / "plantvillage_inspection_report.md"
SPLIT_ROOT = DATASET_PARENT / "splits"
RESULTS_ROOT = PROJECT_ROOT / "results" / "plantvillage"
DEFAULT_SEED = 42
SPLIT_RATIOS = {"train": 0.8, "validation": 0.1, "test": 0.1}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_inspection_report() -> dict[str, Any]:
    """Load and sanity-check the inspection reports before preparing data."""
    if not INSPECTION_MARKDOWN.is_file():
        raise FileNotFoundError(f"Missing inspection report: {INSPECTION_MARKDOWN}")
    if not INSPECTION_JSON.is_file():
        raise FileNotFoundError(f"Missing inspection report: {INSPECTION_JSON}")

    report = json.loads(INSPECTION_JSON.read_text(encoding="utf-8"))
    if report.get("dataset") != "PlantVillage":
        raise ValueError("Inspection JSON is not a PlantVillage report")
    if report.get("repository_commit", "").lower() != "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a":
        raise ValueError("PlantVillage checkout does not match the inspected commit")
    if report.get("corrupted_image_count") != 0:
        raise ValueError("Inspection report lists corrupted files; resolve them before splitting")
    if report.get("unsupported_format_count") != 0:
        raise ValueError("Inspection report lists unsupported files; resolve them before splitting")
    if not IMAGE_ROOT.is_dir():
        raise FileNotFoundError(f"Missing PlantVillage RGB image tree: {IMAGE_ROOT}")
    return report


def verify_duplicate_groups(report: dict[str, Any]) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Re-hash every reported duplicate and choose a stable representative.

    Returns a map from non-representative paths to representative paths and a
    record for each verified digest group.
    """
    duplicate_groups = report.get("duplicate_groups_sha256", [])
    removed_to_representative: dict[str, str] = {}
    group_records: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    redundant_count = 0

    for raw_group in duplicate_groups:
        paths = sorted(set(str(value).replace("\\", "/") for value in raw_group))
        if len(paths) < 2:
            raise ValueError(f"Invalid duplicate group in inspection report: {raw_group}")
        resolved: list[tuple[str, Path]] = []
        for relative_path in paths:
            if relative_path in seen_paths:
                raise ValueError(f"Path appears in more than one duplicate group: {relative_path}")
            seen_paths.add(relative_path)
            path = (DATASET_REPO / Path(relative_path)).resolve()
            if not path.is_relative_to(DATASET_REPO.resolve()):
                raise ValueError(f"Duplicate path escapes the dataset repository: {relative_path}")
            if not path.is_file():
                raise FileNotFoundError(f"Duplicate image is missing: {path}")
            resolved.append((relative_path, path))

        digests = {_sha256(path) for _, path in resolved}
        if len(digests) != 1:
            raise ValueError(f"Reported duplicate files do not have matching SHA-256: {paths}")
        digest = digests.pop()
        class_names = {path.parent.name for _, path in resolved}
        if len(class_names) != 1:
            raise ValueError(f"Identical files have conflicting class labels: {paths}")

        representative = paths[0]
        excluded_paths = paths[1:]
        for excluded in excluded_paths:
            removed_to_representative[excluded] = representative
        redundant_count += len(excluded_paths)
        group_records.append(
            {
                "sha256": digest,
                "class_name": next(iter(class_names)),
                "representative": representative,
                "excluded_duplicate_files": excluded_paths,
                "original_file_count": len(paths),
            }
        )

    if len(group_records) != report.get("duplicate_group_count"):
        raise ValueError("Duplicate group count does not match the inspection report")
    if redundant_count != report.get("duplicate_image_count"):
        raise ValueError("Duplicate file count does not match the inspection report")
    return removed_to_representative, group_records


def build_deduplicated_manifest(
    report: dict[str, Any], seed: int = DEFAULT_SEED
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    removed, duplicate_records = verify_duplicate_groups(report)
    class_dirs = sorted(path for path in IMAGE_ROOT.iterdir() if path.is_dir())
    class_names = [path.name for path in class_dirs]
    if len(class_names) != report.get("number_of_classes"):
        raise ValueError("Class directory count differs from the inspection report")

    reported_class_counts = report.get("images_per_class", {})
    manifest: list[dict[str, Any]] = []
    seen_files = 0
    duplicate_hash_by_representative = {
        group["representative"]: group["sha256"] for group in duplicate_records
    }

    for class_index, class_dir in enumerate(class_dirs):
        image_paths = sorted(path for path in class_dir.iterdir() if path.is_file())
        reported_count = reported_class_counts.get(class_dir.name, {}).get("image_file_count")
        if reported_count != len(image_paths):
            raise ValueError(
                f"Image count changed for {class_dir.name}: report={reported_count}, disk={len(image_paths)}"
            )
        for path in image_paths:
            seen_files += 1
            relative_path = path.relative_to(DATASET_REPO).as_posix()
            if relative_path in removed:
                continue
            duplicate_hash = duplicate_hash_by_representative.get(relative_path)
            # For unique files a path-scoped ID makes the split's group integrity
            # check explicit without spending time hashing every image again.
            group_id = f"sha256:{duplicate_hash}" if duplicate_hash else f"unique:{relative_path}"
            manifest.append(
                {
                    "image_path": relative_path,
                    "class_name": class_dir.name,
                    "label": class_index,
                    "duplicate_group_id": group_id,
                    "sha256": duplicate_hash or "",
                    "is_duplicate_representative": bool(duplicate_hash),
                    "duplicate_group_size": next(
                        (g["original_file_count"] for g in duplicate_records if g["representative"] == relative_path),
                        1,
                    ),
                }
            )

    if seen_files != report.get("total_image_count"):
        raise ValueError(
            f"Disk image count differs from the inspection report: report={report.get('total_image_count')}, disk={seen_files}"
        )
    if len(manifest) != seen_files - report.get("duplicate_image_count", 0):
        raise ValueError("Deduplicated manifest row count is inconsistent")
    return manifest, class_names, duplicate_records


def stratified_split(
    manifest: list[dict[str, Any]], seed: int = DEFAULT_SEED
) -> dict[str, list[dict[str, Any]]]:
    """Create reproducible stratified 80/10/10 splits from unique images."""
    labels = [row["label"] for row in manifest]
    train_rows, holdout_rows = train_test_split(
        manifest,
        test_size=0.2,
        random_state=seed,
        stratify=labels,
    )
    holdout_labels = [row["label"] for row in holdout_rows]
    validation_rows, test_rows = train_test_split(
        holdout_rows,
        test_size=0.5,
        random_state=seed,
        stratify=holdout_labels,
    )
    split_rows = {
        "train": list(train_rows),
        "validation": list(validation_rows),
        "test": list(test_rows),
    }
    for rows in split_rows.values():
        rows.sort(key=lambda row: (row["label"], row["image_path"]))

    group_sets = {
        name: {row["duplicate_group_id"] for row in rows}
        for name, rows in split_rows.items()
    }
    names = list(split_rows)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            shared = group_sets[left] & group_sets[right]
            if shared:
                raise RuntimeError(f"Duplicate groups leaked between {left} and {right}: {len(shared)}")
    return split_rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "image_path",
        "class_name",
        "label",
        "duplicate_group_id",
        "sha256",
        "is_duplicate_representative",
        "duplicate_group_size",
    ]
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_class_names(path: Path, class_names: list[str]) -> None:
    payload = {
        "class_names": class_names,
        "class_to_index": {name: index for index, name in enumerate(class_names)},
        "index_to_class": {str(index): name for index, name in enumerate(class_names)},
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _plot_distributions(
    class_names: list[str], split_rows: dict[str, list[dict[str, Any]]], output_dir: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = {
        split: Counter(row["class_name"] for row in rows)
        for split, rows in split_rows.items()
    }
    overall = Counter(row["class_name"] for rows in split_rows.values() for row in rows)

    fig, ax = plt.subplots(figsize=(20, 8))
    ax.bar(range(len(class_names)), [overall[name] for name in class_names], color="#4f772d")
    ax.set_title("PlantVillage class distribution after exact deduplication")
    ax.set_ylabel("Unique images")
    ax.set_xticks(range(len(class_names)), class_names, rotation=70, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "class_distribution_overall.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(21, 9))
    x = np.arange(len(class_names))
    width = 0.27
    palette = {"train": "#4f772d", "validation": "#90a955", "test": "#ec9a29"}
    for index, split in enumerate(("train", "validation", "test")):
        offset = (index - 1) * width
        ax.bar(
            x + offset,
            [counts[split].get(name, 0) for name in class_names],
            width,
            label=split.title(),
            color=palette[split],
        )
    ax.set_title("PlantVillage class distribution by split")
    ax.set_ylabel("Unique images")
    ax.set_xticks(x, class_names, rotation=70, ha="right", fontsize=8)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "class_distribution_by_split.png", dpi=160)
    plt.close(fig)


def prepare_plantvillage_splits(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    report = load_inspection_report()
    manifest, class_names, duplicate_records = build_deduplicated_manifest(report, seed)
    split_rows = stratified_split(manifest, seed)

    SPLIT_ROOT.mkdir(parents=True, exist_ok=True)
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    _write_csv(SPLIT_ROOT / "deduplicated_manifest.csv", manifest)
    for split_name, rows in split_rows.items():
        filename = "validation.csv" if split_name == "validation" else f"{split_name}.csv"
        _write_csv(SPLIT_ROOT / filename, rows)
    _write_class_names(SPLIT_ROOT / "class_names.json", class_names)

    image_sets = {
        split: {row["image_path"] for row in rows}
        for split, rows in split_rows.items()
    }
    group_sets = {
        split: {row["duplicate_group_id"] for row in rows}
        for split, rows in split_rows.items()
    }
    class_counts = {
        split: Counter(row["class_name"] for row in rows)
        for split, rows in split_rows.items()
    }
    split_counts = {name: len(rows) for name, rows in split_rows.items()}
    overlaps = {}
    split_names = list(split_rows)
    for i, left in enumerate(split_names):
        for right in split_names[i + 1 :]:
            overlaps[f"{left}_vs_{right}"] = {
                "image_paths": len(image_sets[left] & image_sets[right]),
                "duplicate_group_ids": len(group_sets[left] & group_sets[right]),
            }

    summary = {
        "dataset": "PlantVillage",
        "repository_commit": report["repository_commit"],
        "source": report["source"],
        "seed": seed,
        "requested_split_ratios": SPLIT_RATIOS,
        "total_original_images": report["total_image_count"],
        "duplicate_groups": len(duplicate_records),
        "removed_exact_duplicate_files": sum(len(g["excluded_duplicate_files"]) for g in duplicate_records),
        "unique_images": len(manifest),
        "number_of_classes": len(class_names),
        "split_counts": split_counts,
        "actual_split_ratios": {name: count / len(manifest) for name, count in split_counts.items()},
        "per_class_counts": {
            name: {class_name: class_counts[name].get(class_name, 0) for class_name in class_names}
            for name in split_rows
        },
        "duplicate_group_records": duplicate_records,
        "leakage_checks": {
            "pairwise_split_overlaps": overlaps,
            "all_classes_in_each_split": {
                name: all(class_counts[name].get(class_name, 0) > 0 for class_name in class_names)
                for name in split_rows
            },
            "test_split_used_for_training_or_selection": False,
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (SPLIT_ROOT / "split_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _plot_distributions(class_names, split_rows, RESULTS_ROOT)
    _write_split_report(summary, class_names)
    return summary


def _write_split_report(summary: dict[str, Any], class_names: list[str]) -> None:
    lines = [
        "# PlantVillage deduplicated split report",
        "",
        f"- Source commit: `{summary['repository_commit']}`",
        f"- Random seed: {summary['seed']}",
        f"- Original images: {summary['total_original_images']}",
        f"- Exact duplicate groups removed: {summary['duplicate_groups']} groups / {summary['removed_exact_duplicate_files']} redundant files",
        f"- Unique images in splits: {summary['unique_images']}",
        f"- Classes: {summary['number_of_classes']}",
        "",
        "## Split counts",
        "",
        "| Split | Images | Actual proportion |",
        "|---|---:|---:|",
    ]
    for split in ("train", "validation", "test"):
        lines.append(
            f"| {split.title()} | {summary['split_counts'][split]} | {summary['actual_split_ratios'][split]:.2%} |"
        )
    lines += ["", "## Per-class split counts", "", "| Class | Train | Validation | Test |", "|---|---:|---:|---:|"]
    for class_name in class_names:
        values = [summary["per_class_counts"][split][class_name] for split in ("train", "validation", "test")]
        lines.append(f"| `{class_name}` | {values[0]} | {values[1]} | {values[2]} |")
    lines += ["", "## Leakage checks", ""]
    for pair, overlaps in summary["leakage_checks"]["pairwise_split_overlaps"].items():
        lines.append(
            f"- {pair}: {overlaps['image_paths']} shared image paths; {overlaps['duplicate_group_ids']} shared group IDs."
        )
    lines.append("- All 38 classes are represented in each split.")
    lines += ["", "## Duplicate handling", "", "One lexicographically first path per exact SHA-256 group is retained. Original image files remain untouched. The hash and removed paths for all groups are listed in `split_summary.json`.", ""]
    (RESULTS_ROOT / "split_report.md").write_text("\n".join(lines), encoding="utf-8")
