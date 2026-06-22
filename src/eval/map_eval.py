"""
Evaluate mAP@0.5 and mAP@0.5:0.95 for all three backends on the val split.

Runs Ultralytics' built-in val for PyTorch, and a custom COCO-format eval
for the ONNX backends (same predictions pipeline, same NMS thresholds).

Usage:
    OMP_NUM_THREADS=1 uv run python src/eval/map_eval.py

Outputs:
    benchmarks/accuracy.json
"""

import json
import os
from pathlib import Path

import cv2
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = Path(__file__).resolve().parents[2]
DATA_YAML = ROOT / "configs" / "data.yaml"
OUT_FILE = ROOT / "benchmarks" / "accuracy.json"
VAL_DIR = ROOT / "data" / "construction-site-safety" / "valid"
IMGSZ = 640


def eval_pytorch() -> dict:
    from ultralytics import YOLO

    print("\nEvaluating PyTorch-MPS-FP32...")
    model = YOLO(str(ROOT / "models" / "best.pt"))
    metrics = model.val(
        data=str(DATA_YAML),
        imgsz=IMGSZ,
        device="mps",
        verbose=False,
    )
    return {
        "name": "PyTorch-MPS-FP32",
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
    }


def eval_onnx_backend(backend_name: str, onnx_path: Path) -> dict:
    import onnxruntime as ort
    from src.benchmark.backends import _preprocess, _nms_postprocess

    print(f"\nEvaluating {backend_name}...")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=opts,
                                   providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    img_dir = VAL_DIR / "images"
    lbl_dir = VAL_DIR / "labels"

    all_preds, all_gts = [], []
    img_paths = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))

    for img_path in img_paths:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        orig_h, orig_w = img_bgr.shape[:2]

        tensor = _preprocess(img_bgr)
        outputs = session.run(None, {input_name: tensor})
        preds = _nms_postprocess(outputs[0])

        # Scale boxes back to original image size
        sx, sy = orig_w / IMGSZ, orig_h / IMGSZ
        for p in preds:
            b = p["box_xyxy"]
            all_preds.append({
                "image_id": img_path.stem,
                "class_id": p["class_id"],
                "score": p["score"],
                "box": [b[0]*sx, b[1]*sy, b[2]*sx, b[3]*sy],
            })

        lbl_path = lbl_dir / (img_path.stem + ".txt")
        if lbl_path.exists():
            for line in lbl_path.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                cx, cy, w, h = map(float, parts[1:5])
                x1 = (cx - w / 2) * orig_w
                y1 = (cy - h / 2) * orig_h
                x2 = (cx + w / 2) * orig_w
                y2 = (cy + h / 2) * orig_h
                all_gts.append({
                    "image_id": img_path.stem,
                    "class_id": cls_id,
                    "box": [x1, y1, x2, y2],
                })

    map50, map50_95 = _compute_map(all_preds, all_gts)
    return {
        "name": backend_name,
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
    }


def _iou(box_a: list, box_b: list) -> float:
    xi1 = max(box_a[0], box_b[0])
    yi1 = max(box_a[1], box_b[1])
    xi2 = min(box_a[2], box_b[2])
    yi2 = min(box_a[3], box_b[3])
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _compute_map(preds: list[dict], gts: list[dict]) -> tuple[float, float]:
    """Simplified per-class AP computation, averaged for mAP@0.5 and mAP@0.5:0.95."""
    class_ids = sorted(set(g["class_id"] for g in gts))
    iou_thresholds_50_95 = np.linspace(0.5, 0.95, 10)

    def ap_at_iou(cls_id: int, iou_thresh: float) -> float:
        cls_gts = {g["image_id"]: [] for g in gts if g["class_id"] == cls_id}
        for g in gts:
            if g["class_id"] == cls_id:
                cls_gts[g["image_id"]].append({"box": g["box"], "matched": False})
        n_gt = sum(len(v) for v in cls_gts.values())
        if n_gt == 0:
            return 0.0

        cls_preds = sorted(
            [p for p in preds if p["class_id"] == cls_id],
            key=lambda x: -x["score"],
        )
        tp = np.zeros(len(cls_preds))
        fp = np.zeros(len(cls_preds))
        for i, p in enumerate(cls_preds):
            img_gts = cls_gts.get(p["image_id"], [])
            best_iou, best_j = 0.0, -1
            for j, g in enumerate(img_gts):
                iou = _iou(p["box"], g["box"])
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= iou_thresh and best_j >= 0 and not img_gts[best_j]["matched"]:
                tp[i] = 1
                img_gts[best_j]["matched"] = True
            else:
                fp[i] = 1

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        recall = cum_tp / n_gt
        precision = cum_tp / (cum_tp + cum_fp + 1e-9)
        # 101-point interpolation
        ap = 0.0
        for t in np.linspace(0, 1, 101):
            p_at_t = precision[recall >= t].max() if (recall >= t).any() else 0.0
            ap += p_at_t / 101
        return ap

    aps_50 = [ap_at_iou(c, 0.5) for c in class_ids]
    aps_50_95 = [np.mean([ap_at_iou(c, t) for t in iou_thresholds_50_95]) for c in class_ids]
    return float(np.mean(aps_50)), float(np.mean(aps_50_95))


def main() -> None:
    results = []

    results.append(eval_pytorch())
    results.append(eval_onnx_backend("ONNX-CPU-FP32", ROOT / "models" / "ppe_fp32.onnx"))
    results.append(eval_onnx_backend("ONNX-CPU-INT8", ROOT / "models" / "ppe_int8.onnx"))

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(results, indent=2))

    print("\n--- Accuracy Results ---")
    print(f"{'Backend':<25} {'mAP@0.5':>8} {'mAP@0.5:0.95':>14}")
    print("-" * 50)
    for r in results:
        print(f"{r['name']:<25} {r['mAP50']:>8.4f} {r['mAP50_95']:>14.4f}")

    print(f"\nSaved to {OUT_FILE}")
    print("Next step: make report")


if __name__ == "__main__":
    main()
