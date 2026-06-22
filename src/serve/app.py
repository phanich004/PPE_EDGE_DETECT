"""
FastAPI inference server for PPE compliance detection.

Endpoints:
    GET  /           — minimal HTML upload page
    POST /detect     — upload an image, get detections JSON
    GET  /health     — model metadata
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from src.serve.inference import get_engine
from src.serve.schemas import DetectResponse

ROOT = Path(__file__).resolve().parents[2]


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_engine()   # warm up model at startup
    yield


app = FastAPI(
    title="PPE Edge Detect",
    description="Edge-optimized PPE compliance detection — YOLOv8n INT8 ONNX",
    version="0.1.0",
    lifespan=lifespan,
)

_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>PPE Compliance Detector</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 700px; margin: 40px auto; padding: 0 20px; }
    h1 { font-size: 1.4rem; }
    #drop { border: 2px dashed #999; border-radius: 8px; padding: 30px; text-align: center; color: #555; cursor: pointer; }
    #drop.hover { border-color: #333; background: #f5f5f5; }
    #preview { max-width: 100%; margin-top: 16px; display: none; }
    #result { margin-top: 16px; background: #f8f8f8; border-radius: 6px; padding: 12px; display: none; }
    .violation { color: #c0392b; font-weight: bold; }
    .ok { color: #27ae60; }
    pre { white-space: pre-wrap; word-break: break-all; font-size: 0.85rem; }
  </style>
</head>
<body>
  <h1>PPE Compliance Detector</h1>
  <p>YOLOv8n · INT8 ONNX · Single-thread CPU inference</p>
  <div id="drop">Drop an image here or <label for="file-input" style="color:#0066cc;cursor:pointer;text-decoration:underline">browse</label>
    <input id="file-input" type="file" accept="image/*" style="display:none">
  </div>
  <img id="preview" alt="preview">
  <div id="result"></div>

  <script>
    const drop = document.getElementById('drop');
    const input = document.getElementById('file-input');
    const preview = document.getElementById('preview');
    const result = document.getElementById('result');

    input.addEventListener('change', () => handleFile(input.files[0]));
    drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('hover'); });
    drop.addEventListener('dragleave', () => drop.classList.remove('hover'));
    drop.addEventListener('drop', e => { e.preventDefault(); drop.classList.remove('hover'); handleFile(e.dataTransfer.files[0]); });
    drop.addEventListener('click', () => input.click());

    async function handleFile(file) {
      if (!file) return;
      preview.src = URL.createObjectURL(file);
      preview.style.display = 'block';
      result.style.display = 'none';

      const form = new FormData();
      form.append('file', file);

      try {
        const resp = await fetch('/detect', { method: 'POST', body: form });
        const data = await resp.json();
        renderResult(data);
      } catch (e) {
        result.innerHTML = `<p style="color:red">Error: ${e.message}</p>`;
        result.style.display = 'block';
      }
    }

    function renderResult(data) {
      const v = data.violation_count;
      const status = v > 0
        ? `<p class="violation">[VIOLATION] ${v} PPE violation${v>1?'s':''} detected</p>`
        : `<p class="ok">[OK] No violations detected</p>`;
      const dets = data.detections.map(d =>
        `  [${d.class_id}] ${d.class_name} — ${(d.score*100).toFixed(1)}%${d.is_violation?' [VIOLATION]':''}`
      ).join('\\n') || '  (no detections)';
      result.innerHTML = `
        ${status}
        <p>Inference: <strong>${data.inference_ms} ms</strong> | Model: ${data.model}</p>
        <pre>${dets}</pre>`;
      result.style.display = 'block';
    }
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return _HTML


@app.post("/detect", response_model=DetectResponse)
async def detect(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    img_bytes = await file.read()
    if len(img_bytes) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image too large (max 20 MB)")

    try:
        return get_engine().detect(img_bytes)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/health")
async def health():
    engine = get_engine()
    model_path = ROOT / "models" / "ppe_int8.onnx"
    return {
        "status": "ok",
        "model": "ppe_int8.onnx",
        "model_size_mb": round(model_path.stat().st_size / 1e6, 1) if model_path.exists() else None,
        "backend": "CPUExecutionProvider",
        "imgsz": 640,
    }
