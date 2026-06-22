"""
Dynamic INT8 quantization of ppe_fp32.onnx → ppe_int8.onnx.

Uses ONNX Runtime dynamic quantization (weights quantized at export time,
activations quantized at runtime). This is the reliable approach for YOLOv8 —
static QDQ quantization breaks the detection head due to the model's transpose
ops and unbounded activation ranges in the output layers.

Dynamic quantization gives:
  - ~3-4x smaller model file (INT8 weights vs FP32)
  - ~1.5-2x faster inference on ARM CPU
  - Near-identical mAP to FP32 (no calibration data needed)

Usage:
    uv run python src/export/quantize.py

Outputs:
    models/ppe_int8.onnx
"""

from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parents[2]
FP32_ONNX = ROOT / "models" / "ppe_fp32.onnx"
INT8_ONNX = ROOT / "models" / "ppe_int8.onnx"


def main() -> None:
    if not FP32_ONNX.exists():
        raise FileNotFoundError(f"FP32 model not found: {FP32_ONNX}\nRun 'make export' first.")

    print(f"Running dynamic INT8 quantization: {FP32_ONNX.name} → {INT8_ONNX.name}")

    quantize_dynamic(
        model_input=str(FP32_ONNX),
        model_output=str(INT8_ONNX),
        weight_type=QuantType.QInt8,
        per_channel=True,       # per-channel gives better accuracy than per-tensor
        reduce_range=False,     # False is correct for non-VNNI ARM targets
    )

    fp32_mb = FP32_ONNX.stat().st_size / 1e6
    int8_mb = INT8_ONNX.stat().st_size / 1e6
    print(f"\nFP32: {fp32_mb:.1f} MB → INT8: {int8_mb:.1f} MB  ({fp32_mb/int8_mb:.1f}x smaller)")
    print(f"Saved: {INT8_ONNX}")
    print("Next step: make eval && make bench")


if __name__ == "__main__":
    main()
