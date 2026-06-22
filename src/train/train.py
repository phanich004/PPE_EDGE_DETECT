"""
Fine-tune YOLOv8n on the Construction Site Safety dataset using Apple Silicon MPS.

Usage:
    PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python src/train/train.py

Outputs:
    runs/train/ppe_yolov8n/weights/best.pt
    runs/train/ppe_yolov8n/weights/last.pt
"""

import os
import shutil
from pathlib import Path

# Allow ops that aren't MPS-native to fall back to CPU silently.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
BEST_DEST = ROOT / "models" / "best.pt"


def main() -> None:
    model = YOLO("yolov8n.pt")

    results = model.train(
        data=str(ROOT / "configs" / "data.yaml"),
        epochs=50,
        imgsz=640,
        batch=16,
        device="mps",
        workers=4,
        patience=15,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        mosaic=1.0,
        fliplr=0.5,
        project=str(ROOT / "runs" / "train"),
        name="ppe_yolov8n",
        exist_ok=True,
        save_period=-1,
    )

    best_src = ROOT / "runs" / "train" / "ppe_yolov8n" / "weights" / "best.pt"
    if best_src.exists():
        BEST_DEST.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_src, BEST_DEST)
        print(f"\nBest weights saved to: {BEST_DEST}")
    else:
        print(f"\nWARNING: best.pt not found at {best_src}")

    print(f"mAP@0.5: {results.results_dict.get('metrics/mAP50(B)', 'N/A'):.4f}")
    print(f"mAP@0.5:0.95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
    print("\nTraining complete. Next step: make export")


if __name__ == "__main__":
    main()
