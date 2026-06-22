# Multi-arch: build with:
#   docker buildx build --platform linux/arm64,linux/amd64 -t ppe-edge-detect .
#
# No torch in the serving image — INT8 ONNX + onnxruntime only.
# This demonstrates that the optimized model is deployment-ready without heavy ML deps.

FROM python:3.11-slim-bookworm

WORKDIR /app

# System libs for opencv-python-headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Serving deps only — no torch, no ultralytics
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# Application code
COPY src/ src/
COPY models/ppe_int8.onnx models/ppe_int8.onnx

ENV PYTHONPATH=/app
ENV OMP_NUM_THREADS=1
ENV MKL_NUM_THREADS=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "src.serve.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
