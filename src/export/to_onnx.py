"""
Export best.pt → ppe_fp32.onnx (FP32, static input shape, no embedded NMS).

NMS is intentionally excluded so all three benchmark backends run it in Python,
keeping the latency comparison fair.

Usage:
    uv run python src/export/to_onnx.py

Outputs:
    models/ppe_fp32.onnx
"""

from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
PT_PATH = ROOT / "models" / "best.pt"
ONNX_PATH = ROOT / "models" / "ppe_fp32.onnx"


def main() -> None:
    if not PT_PATH.exists():
        raise FileNotFoundError(f"Weights not found: {PT_PATH}\nRun 'make train' first.")

    print(f"Exporting {PT_PATH.name} → ppe_fp32.onnx")
    model = YOLO(str(PT_PATH))

    export_path = model.export(
        format="onnx",
        imgsz=640,
        opset=13,
        dynamic=False,     # fixed shape — required for static INT8 calibration later
        simplify=True,     # onnx-simplifier removes dead nodes
        nms=False,         # NMS handled in Python across all backends
        half=False,        # FP32 export
    )

    src = Path(export_path)
    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    src.rename(ONNX_PATH)

    size_mb = ONNX_PATH.stat().st_size / 1e6
    print(f"Saved: {ONNX_PATH}  ({size_mb:.1f} MB)")
    print("Next step: make quantize")


if __name__ == "__main__":
    main()
