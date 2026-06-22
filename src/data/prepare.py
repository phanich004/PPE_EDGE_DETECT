"""
Download and validate the Construction Site Safety dataset from Roboflow.

Usage:
    ROBOFLOW_API_KEY=<key> uv run python src/data/prepare.py
    # Override workspace/project/version from the Roboflow UI export snippet:
    uv run python src/data/prepare.py --workspace myws --project myproject --version 3

Writes:
    data/construction-site-safety/   — YOLOv8-format dataset
    configs/data.yaml                — updated with resolved absolute path
"""

import argparse
import os
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "construction-site-safety"
DATA_YAML = ROOT / "configs" / "data.yaml"

ROBOFLOW_WORKSPACE = "roboflow-100"
ROBOFLOW_PROJECT = "construction-site-safety"
ROBOFLOW_VERSION = 1
ROBOFLOW_FORMAT = "yolov8"


def download_dataset(api_key: str, workspace: str, project: str, version_num: int) -> Path:
    from roboflow import Roboflow

    print(f"Connecting to Roboflow ({workspace}/{project} v{version_num})...")
    rf = Roboflow(api_key=api_key)
    try:
        rf_project = rf.workspace(workspace).project(project)
        version = rf_project.version(version_num)
    except RuntimeError as e:
        raise RuntimeError(
            f"Could not access {workspace}/{project} v{version_num}.\n"
            f"Go to universe.roboflow.com, find the dataset, click 'Download Dataset' → YOLOv8 → "
            f"'show download code' and paste the workspace/project/version values here.\n"
            f"Original error: {e}"
        )

    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    dataset = version.download(ROBOFLOW_FORMAT, location=str(DATA_DIR), overwrite=True)
    print(f"Dataset downloaded to: {dataset.location}")
    return Path(dataset.location)


def validate_dataset(dataset_root: Path) -> dict:
    splits = {}
    for split in ("train", "valid", "test"):
        img_dir = dataset_root / split / "images"
        lbl_dir = dataset_root / split / "labels"
        if not img_dir.exists():
            print(f"  WARNING: {split}/images not found — skipping")
            continue

        images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
        labels = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
        splits[split] = {"images": len(images), "labels": len(labels)}

        if len(images) != len(labels):
            print(f"  WARNING: {split} image/label count mismatch ({len(images)} vs {len(labels)})")

    return splits


def class_distribution(dataset_root: Path) -> Counter:
    counter: Counter = Counter()
    for lbl_file in (dataset_root / "train" / "labels").glob("*.txt"):
        for line in lbl_file.read_text().splitlines():
            parts = line.strip().split()
            if parts:
                counter[int(parts[0])] += 1
    return counter


def patch_data_yaml(dataset_root: Path) -> None:
    """Rewrite configs/data.yaml with the resolved absolute dataset path."""
    content = DATA_YAML.read_text()
    lines = []
    for line in content.splitlines():
        if line.startswith("path:"):
            lines.append(f"path: {dataset_root}")
        else:
            lines.append(line)
    DATA_YAML.write_text("\n".join(lines) + "\n")
    print(f"Updated configs/data.yaml → path: {dataset_root}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default=ROBOFLOW_WORKSPACE)
    parser.add_argument("--project", default=ROBOFLOW_PROJECT)
    parser.add_argument("--version", type=int, default=ROBOFLOW_VERSION)
    args = parser.parse_args()

    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        print("ERROR: Set ROBOFLOW_API_KEY environment variable before running.")
        print("  export ROBOFLOW_API_KEY=<your_key>")
        sys.exit(1)

    dataset_root = download_dataset(api_key, args.workspace, args.project, args.version)

    print("\nValidating splits:")
    splits = validate_dataset(dataset_root)
    for split, counts in splits.items():
        print(f"  {split:5s}: {counts['images']:4d} images, {counts['labels']:4d} labels")

    total = sum(v["images"] for v in splits.values())
    print(f"\n  Total images: {total}")
    if total < 1000:
        print("  WARNING: dataset looks small — double-check the version number.")

    print("\nClass distribution (train split):")
    dist = class_distribution(dataset_root)
    class_names = [
        "Hardhat", "Mask", "NO-Hardhat", "NO-Mask",
        "NO-Safety Vest", "Person", "Safety Cone", "Safety Vest",
        "machinery", "vehicle",
    ]
    for cls_id, count in sorted(dist.items()):
        name = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
        print(f"  [{cls_id}] {name:20s}: {count:6d} instances")

    patch_data_yaml(dataset_root)
    print("\nDataset ready. Next step: make train")


if __name__ == "__main__":
    main()
