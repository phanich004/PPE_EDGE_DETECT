"""
Uniform inference interface for all three benchmark backends.

Each backend exposes:
    setup() -> None
    infer(img_bgr: np.ndarray) -> list[dict]   # boxes, scores, class_ids after NMS
    name: str
    model_size_mb: float
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
IMGSZ = 640
CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.40


def _preprocess(img_bgr: np.ndarray) -> np.ndarray:
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMGSZ, IMGSZ))
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    return np.expand_dims(img, axis=0)


def _nms_postprocess(
    raw_output: np.ndarray,
    conf_thresh: float = CONF_THRESHOLD,
    iou_thresh: float = IOU_THRESHOLD,
) -> list[dict]:
    """
    Parse YOLOv8 raw output [1, 4+nc, 8400] and run NMS via OpenCV.
    Returns list of {box_xyxy, score, class_id}.
    """
    pred = raw_output[0]        # (4+nc, 8400)
    pred = pred.T               # (8400, 4+nc)

    boxes_xywh = pred[:, :4]
    class_scores = pred[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    scores = class_scores.max(axis=1)

    mask = scores > conf_thresh
    boxes_xywh = boxes_xywh[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    # cx,cy,w,h → x1,y1,w,h  (OpenCV NMS expects x1y1wh)
    boxes_xyxy = np.zeros_like(boxes_xywh)
    boxes_xyxy[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
    boxes_xyxy[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
    boxes_xyxy[:, 2] = boxes_xywh[:, 2]
    boxes_xyxy[:, 3] = boxes_xywh[:, 3]

    if len(boxes_xyxy) == 0:
        return []

    indices = cv2.dnn.NMSBoxes(
        boxes_xyxy.tolist(),
        scores.tolist(),
        conf_thresh,
        iou_thresh,
    )
    if len(indices) == 0:
        return []

    results = []
    for i in indices.flatten():
        x1 = boxes_xyxy[i, 0]
        y1 = boxes_xyxy[i, 1]
        x2 = x1 + boxes_xyxy[i, 2]
        y2 = y1 + boxes_xyxy[i, 3]
        results.append({
            "box_xyxy": [float(x1), float(y1), float(x2), float(y2)],
            "score": float(scores[i]),
            "class_id": int(class_ids[i]),
        })
    return results


class InferenceBackend(Protocol):
    name: str
    model_size_mb: float

    def setup(self) -> None: ...
    def infer(self, img_bgr: np.ndarray) -> list[dict]: ...


class TorchMPSBackend:
    name = "PyTorch-MPS-FP32"

    def __init__(self) -> None:
        self.model_size_mb = (ROOT / "models" / "best.pt").stat().st_size / 1e6

    def setup(self) -> None:
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        from ultralytics import YOLO
        self._model = YOLO(str(ROOT / "models" / "best.pt"))

    def infer(self, img_bgr: np.ndarray) -> list[dict]:
        results = self._model.predict(
            img_bgr, imgsz=IMGSZ, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD,
            device="mps", verbose=False,
        )
        detections = []
        for r in results:
            for box in r.boxes:
                xyxy = box.xyxy[0].tolist()
                detections.append({
                    "box_xyxy": xyxy,
                    "score": float(box.conf),
                    "class_id": int(box.cls),
                })
        return detections


def _make_ort_session(onnx_path: Path, num_threads: int = 1):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = num_threads
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


class OnnxFP32Backend:
    name = "ONNX-CPU-FP32"

    def __init__(self) -> None:
        self._onnx_path = ROOT / "models" / "ppe_fp32.onnx"
        self.model_size_mb = self._onnx_path.stat().st_size / 1e6

    def setup(self) -> None:
        self._session = _make_ort_session(self._onnx_path)
        self._input_name = self._session.get_inputs()[0].name

    def infer(self, img_bgr: np.ndarray) -> list[dict]:
        tensor = _preprocess(img_bgr)
        outputs = self._session.run(None, {self._input_name: tensor})
        return _nms_postprocess(outputs[0])


class OnnxINT8Backend:
    name = "ONNX-CPU-INT8"

    def __init__(self) -> None:
        self._onnx_path = ROOT / "models" / "ppe_int8.onnx"
        self.model_size_mb = self._onnx_path.stat().st_size / 1e6

    def setup(self) -> None:
        self._session = _make_ort_session(self._onnx_path)
        self._input_name = self._session.get_inputs()[0].name

    def infer(self, img_bgr: np.ndarray) -> list[dict]:
        tensor = _preprocess(img_bgr)
        outputs = self._session.run(None, {self._input_name: tensor})
        return _nms_postprocess(outputs[0])
