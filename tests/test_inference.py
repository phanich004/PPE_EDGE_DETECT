"""
Smoke test: verify the INT8 ONNX backend loads and returns a valid response shape.
Requires models/ppe_int8.onnx to exist (run make quantize first).
"""

import pytest
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INT8_ONNX = ROOT / "models" / "ppe_int8.onnx"


@pytest.mark.skipif(not INT8_ONNX.exists(), reason="ppe_int8.onnx not yet built")
def test_onnx_int8_backend_loads():
    from src.benchmark.backends import OnnxINT8Backend

    backend = OnnxINT8Backend()
    backend.setup()

    dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
    result = backend.infer(dummy_img)

    assert isinstance(result, list)
    for det in result:
        assert "box_xyxy" in det
        assert "score" in det
        assert "class_id" in det
        assert 0.0 <= det["score"] <= 1.0
        assert len(det["box_xyxy"]) == 4


@pytest.mark.skipif(not INT8_ONNX.exists(), reason="ppe_int8.onnx not yet built")
def test_fastapi_health(tmp_path):
    from fastapi.testclient import TestClient
    from src.serve.app import app

    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model"] == "ppe_int8.onnx"
