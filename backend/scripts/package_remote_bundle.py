"""Build and verify a deduplicated AgroDisease remote training bundle."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "remote_training" / "AgroDiseaseAI_remote_bundle_v2.zip"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
EXPECTED_SPLIT_COUNTS = {"train.csv": 43_427, "validation.csv": 5_428, "test.csv": 5_429}
REQUIRED_FILES = (
    "backend/scripts/train_efficientnet.py",
    "backend/scripts/benchmark_gpu.py",
    "backend/scripts/evaluate_test.py",
    "backend/requirements.txt",
    "notebooks/AgroDisease_GPU_Training.ipynb",
    "notebooks/README_GPU_TRAINING.md",
)
REQUIRED_SPLITS = (
    "train.csv",
    "validation.csv",
    "test.csv",
    "class_names.json",
    "deduplicated_manifest.csv",
    "split_summary.json",
)


def emit(check: str, passed: bool, detail: str) -> None:
    print(f"{'PASS' if passed else 'FAIL'} | {check} | {detail}", flush=True)


def split_manifest_path(image_path: str) -> Path:
    pure = PurePosixPath(image_path)
    prefix = PurePosixPath("raw/color")
    if pure.is_absolute() or ".." in pure.parts or pure.parts[:2] != prefix.parts or len(pure.parts) < 4:
        raise ValueError(f"Unsafe or unexpected manifest image path: {image_path}")
    return Path(*pure.parts[2:])


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_archive(source_root: Path, archive_root_name: str, output: Path) -> None:
    """Store entries without deflating JPEGs, which are already compressed."""
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for directory, _subdirs, filenames in os.walk(source_root):
            for filename in filenames:
                source = Path(directory) / filename
                relative = source.relative_to(source_root).as_posix()
                archive.write(source, f"{archive_root_name}/{relative}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.suffix.lower() != ".zip":
        output = output.with_suffix(".zip")
    root = PROJECT_ROOT
    color_root = root / "datasets/plantvillage/PlantVillage-Dataset/raw/color"
    splits = root / "datasets/plantvillage/splits"
    class_dirs = sorted(path for path in color_root.iterdir() if path.is_dir()) if color_root.is_dir() else []
    class_names_path = splits / "class_names.json"
    manifest_path = splits / "deduplicated_manifest.csv"
    required_paths = [root / rel for rel in REQUIRED_FILES]
    required_split_paths = [splits / rel for rel in REQUIRED_SPLITS]

    checks: list[tuple[str, bool, str]] = []
    checks.append(("source RGB directory", color_root.is_dir(), str(color_root)))
    checks.append(("RGB class directories", len(class_dirs) == 38, f"found {len(class_dirs)}, expected 38"))
    if class_names_path.is_file():
        mapping = json.loads(class_names_path.read_text(encoding="utf-8"))
        mapped_classes = mapping.get("class_names", [])
        classes_match = len(mapped_classes) == 38 and set(mapped_classes) == {path.name for path in class_dirs}
        checks.append(("class mapping matches RGB directories", classes_match,
                       f"mapping has {len(mapped_classes)} classes; names match={classes_match}"))
    checks.append(("required bundle files", all(p.is_file() for p in required_paths),
                   "present" if all(p.is_file() for p in required_paths) else "missing: " + ", ".join(str(p) for p in required_paths if not p.is_file())))
    checks.append(("required split and metadata files", all(p.is_file() for p in required_split_paths),
                   "present" if all(p.is_file() for p in required_split_paths) else "missing: " + ", ".join(str(p) for p in required_split_paths if not p.is_file())))
    if not all(p.is_file() for p in required_split_paths):
        for name, passed, detail in checks:
            emit(name, passed, detail)
        emit("pre-package validation", False, "required inputs are missing")
        return 1

    manifest_rows = read_rows(manifest_path)
    manifest_paths = [row["image_path"] for row in manifest_rows]
    manifest_set = set(manifest_paths)
    unique_manifest = len(manifest_paths) == len(manifest_set) == 54_284
    checks.append(("deduplicated manifest rows", unique_manifest,
                   f"rows={len(manifest_paths)}, unique paths={len(manifest_set)}, expected 54,284"))
    missing_manifest_images = []
    for image_path in manifest_paths:
        try:
            source_rel = split_manifest_path(image_path)
        except ValueError:
            missing_manifest_images.append(image_path)
            continue
        if not (color_root / source_rel).is_file():
            missing_manifest_images.append(image_path)
    checks.append(("manifest image sources", not missing_manifest_images,
                   f"all {len(manifest_paths)} representative paths exist" if not missing_manifest_images else f"{len(missing_manifest_images)} paths missing/invalid; sample={missing_manifest_images[:3]}"))

    split_rows: dict[str, list[dict[str, str]]] = {}
    split_paths: list[str] = []
    split_counts_ok = True
    for split_name, expected in EXPECTED_SPLIT_COUNTS.items():
        rows = read_rows(splits / split_name)
        split_rows[split_name] = rows
        split_paths.extend(row.get("image_path", "") for row in rows)
        ok = len(rows) == expected
        split_counts_ok = split_counts_ok and ok
        checks.append((f"{split_name} rows", ok, f"found {len(rows)}, expected {expected}"))
    split_path_set = set(split_paths)
    split_manifest_match = (
        len(split_paths) == len(split_path_set) == 54_284 and split_path_set == manifest_set
    )
    checks.append(("split paths match deduplicated manifest", split_manifest_match,
                   f"split rows={len(split_paths)}, unique={len(split_path_set)}, manifest={len(manifest_set)}"))
    for name, passed, detail in checks:
        emit(name, passed, detail)
    if not all(passed for _, passed, _ in checks):
        emit("pre-package validation", False, "one or more source checks failed; no archive was written")
        return 1
    if output.exists():
        emit("new output path", False, f"refusing to overwrite existing ZIP: {output}")
        return 1

    archive_root_name = "AgroDiseaseAI_remote_bundle_v2"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="agrodisease_bundle_v2_") as temporary:
        stage_parent = Path(temporary)
        staging = stage_parent / archive_root_name
        for relative in REQUIRED_FILES:
            source = root / relative
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        shutil.copytree(splits, staging / "datasets/plantvillage/splits")

        packaged_color = staging / "datasets/plantvillage/PlantVillage-Dataset/raw/color"
        for class_dir in class_dirs:
            (packaged_color / class_dir.name).mkdir(parents=True, exist_ok=True)
        for image_path in manifest_paths:
            relative = split_manifest_path(image_path)
            source = color_root / relative
            target = packaged_color / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

        write_archive(staging, archive_root_name, output)

    integrity_error = None
    zip_file_count = 0
    zip_image_count = 0
    zip_classes: set[str] = set()
    required_member_paths = {f"{archive_root_name}/{rel}" for rel in REQUIRED_FILES}
    required_member_paths.update(f"{archive_root_name}/datasets/plantvillage/splits/{name}" for name in REQUIRED_SPLITS)
    try:
        with zipfile.ZipFile(output, "r") as archive:
            integrity_error = archive.testzip()
            members = archive.namelist()
            member_set = set(members)
            missing_members = sorted(required_member_paths - member_set)
            dataset_prefix = f"{archive_root_name}/datasets/plantvillage/PlantVillage-Dataset/raw/color/"
            image_members = [name for name in members if name.startswith(dataset_prefix) and Path(name).suffix.lower() in IMAGE_SUFFIXES]
            zip_image_count = len(image_members)
            for member in members:
                if member.startswith(dataset_prefix):
                    rest = member[len(dataset_prefix):].split("/")
                    if len(rest) > 1:
                        zip_classes.add(rest[0])
            zip_file_count = len(members)
            contents_ok = not missing_members
            checks_after = [
                ("ZIP integrity", integrity_error is None, "all entries passed CRC" if integrity_error is None else f"corrupt member: {integrity_error}"),
                ("ZIP required contents", contents_ok, "all required scripts, requirements, notebook, guide, and split metadata present" if contents_ok else "missing: " + ", ".join(missing_members)),
                ("ZIP class folders", len(zip_classes) == 38, f"found {len(zip_classes)}, expected 38"),
                ("ZIP deduplicated images", zip_image_count == 54_284, f"found {zip_image_count}, expected 54,284"),
            ]
    except (OSError, zipfile.BadZipFile) as exc:
        checks_after = [("ZIP integrity", False, str(exc)),
                        ("ZIP required contents", False, "could not inspect archive"),
                        ("ZIP class folders", False, f"found {len(zip_classes)}, expected 38"),
                        ("ZIP deduplicated images", False, f"found {zip_image_count}, expected 54,284")]
    for name, passed, detail in checks_after:
        emit(name, passed, detail)
    all_passed = all(passed for _, passed, _ in checks_after)
    emit("overall packaging", all_passed, f"{output} ({zip_file_count} ZIP entries)" if all_passed else f"archive created but verification failed: {output}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
