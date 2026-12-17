"""Generate deduplicated PlantVillage manifests, splits, and reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.dataset_service import DEFAULT_SEED, prepare_plantvillage_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    summary = prepare_plantvillage_splits(seed=args.seed)
    print(json.dumps({
        "unique_images": summary["unique_images"],
        "split_counts": summary["split_counts"],
        "class_count": summary["number_of_classes"],
        "seed": summary["seed"],
        "reports": [
            "datasets/plantvillage/splits/split_summary.json",
            "results/plantvillage/split_report.md",
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
