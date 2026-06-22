"""
Singleton inference engine using the INT8 ONNX model.
Loaded once at app startup; thread-safe for single-worker uvicorn.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from src.benchmark.backends import _preprocess, _nms_postprocess
from src.serve.schemas import CLASS_NAMES, VIOLATION_CLASSES, Detection, DetectResponse

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "ppe_int8.onnx"


class PPEInferenceEngine:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._model_name = model_path.name

        # Warmup
        dummy = np.zeros((1, 3, 640, 640), dtype=np.float32)
        self._session.run(None, {self._input_name: dummy})

    def detect(self, img_bytes: bytes) -> DetectResponse:
        arr = np.frombuffer(img_bytes, np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Could not decode image")

        tensor = _preprocess(img_bgr)

        t0 = time.perf_counter()
        outputs = self._session.run(None, {self._input_name: tensor})
        inference_ms = (time.perf_counter() - t0) * 1000

        raw_detections = _nms_postprocess(outputs[0])

        detections = []
        for d in raw_detections:
            cls_name = CLASS_NAMES[d["class_id"]] if d["class_id"] < len(CLASS_NAMES) else str(d["class_id"])
            detections.append(Detection(
                class_id=d["class_id"],
                class_name=cls_name,
                score=round(d["score"], 4),
                box_xyxy=[round(v, 1) for v in d["box_xyxy"]],
                is_violation=cls_name in VIOLATION_CLASSES,
            ))

        violations = sum(1 for det in detections if det.is_violation)
        return DetectResponse(
            detections=detections,
            violation_count=violations,
            inference_ms=round(inference_ms, 2),
            model=self._model_name,
        )


_engine: PPEInferenceEngine | None = None


def get_engine() -> PPEInferenceEngine:
    global _engine
    if _engine is None:
        _engine = PPEInferenceEngine()
    return _engine
