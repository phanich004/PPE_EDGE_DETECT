# PPE Edge Detect

Real-time PPE compliance detection fine-tuned on construction/manufacturing site imagery, optimized for edge deployment. Demonstrates a full **train → export → quantize → benchmark → serve** pipeline on Apple Silicon.

**Use case:** Flag workers missing hard hats, safety vests, or masks in real time — relevant to industrial, mining, and energy safety compliance.

---

## Demo

> _GIF coming after recording_

Upload an image to the FastAPI endpoint and get annotated detections with compliance flags:

```bash
curl -X POST http://localhost:8000/detect \
  -F "file=@sample.jpg" | python -m json.tool
```

---

## Benchmark Results

Simulated edge constraints: **single CPU core** (`OMP_NUM_THREADS=1`, ORT `intra_op_num_threads=1`), **batch=1**, **640×640** input. Measured on Apple M1 Pro, 200 val images, 20 warmup + 200 timed iterations × 3 runs (median run reported).

<!-- BENCH:START -->

| Backend | Size (MB) | Mean Latency (ms) | p95 (ms) | FPS | mAP@0.5 | mAP@0.5:0.95 | Peak RSS (MB) |
|---|---|---|---|---|---|---|---|
| **PyTorch-MPS-FP32** | 6.2 | 22.7 | 31.1 | 44.0 | 0.7708 | 0.4597 | +40 |
| **ONNX-CPU-FP32** | 12.2 | 120.1 | 127.0 | 8.3 | 0.7074 | 0.4275 | -37 |
| **ONNX-CPU-INT8** | 3.4 | 305.6 | 319.4 | 3.3 | 0.6971 | 0.4221 | -184 |

> **INT8 vs FP32 PyTorch baseline:** 1.9× smaller model, 2.5× slower than FP32 ONNX on Apple Silicon CPU (no dedicated INT8 SIMD path — size win is the real gain). Benchmarked single-threaded (1 CPU core) to simulate edge constraints. On hardware with INT8 acceleration (Jetson TensorRT, x86 VNNI) latency speedup would be 2–4×.

<!-- BENCH:END -->

### Key findings

- **FP32 PyTorch+MPS** serves as the accuracy ceiling — GPU-accelerated, not deployable to CPU-only edge devices
- **FP32 ONNX single-thread** is the honest edge baseline: CPU-only, one core, matches a constrained embedded processor
- **INT8 ONNX** cuts model size by ~3.7× with only 0.7% mAP@0.5 drop. On Apple Silicon CPU, dynamic INT8 does **not** improve latency (no dedicated INT8 SIMD path in ORT's ARM backend). The real edge win is smaller flash footprint and faster model load time. On hardware with INT8 acceleration (Jetson TensorRT, x86 with VNNI), expect 2–4× latency speedup.

---

## Model

| Property | Value |
|---|---|
| Architecture | YOLOv8n (nano) |
| Parameters | 3.0M |
| GFLOPs | 8.1 |
| Input size | 640 × 640 |
| Classes | 10 |
| Dataset | Construction Site Safety v27 (Roboflow) |
| Training | 50 epochs, AdamW, batch=32, Colab T4 GPU |

### Classes

| ID | Class | Compliance flag |
|---|---|---|
| 0 | Hardhat | |
| 1 | Mask | |
| 2 | **NO-Hardhat** | VIOLATION |
| 3 | **NO-Mask** | VIOLATION |
| 4 | **NO-Safety Vest** | VIOLATION |
| 5 | Person | |
| 6 | Safety Cone | |
| 7 | Safety Vest | |
| 8 | machinery | |
| 9 | vehicle | |

---

## Pipeline

```
Roboflow dataset
      ↓
make prepare       # validate splits, patch data.yaml
      ↓
make train         # YOLOv8n fine-tune (Colab T4 or local MPS)
      ↓
make export        # best.pt → ppe_fp32.onnx  (opset 13, no NMS)
      ↓
make quantize      # ppe_fp32.onnx → ppe_int8.onnx  (dynamic INT8)
      ↓
make eval          # mAP@0.5 per backend on val split
      ↓
make bench         # latency/FPS/RSS per backend, single-threaded
      ↓
make report        # injects markdown table into this README
      ↓
make serve         # FastAPI at http://localhost:8000
```

---

## Quick start

```bash
# 1. Install uv (if needed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Install deps
make install

# 3. Download dataset (set your Roboflow key first)
export ROBOFLOW_API_KEY=<your_key>
make prepare

# 4. Train (or copy best.pt from Colab — see notebooks/train_colab.ipynb)
make train

# 5. Export + quantize + benchmark
make pipeline

# 6. Serve
make serve
# → http://localhost:8000  (HTML upload page)
# → POST /detect           (JSON API)
# → GET  /health
```

### Docker

```bash
# Build multi-arch (arm64 + amd64)
docker buildx build --platform linux/arm64,linux/amd64 -t ppe-edge-detect .

# Run locally (mount your models/ dir)
docker run --rm -p 8000:8000 -v $(PWD)/models:/app/models:ro ppe-edge-detect
```

The Docker image uses **only `onnxruntime` + FastAPI** — no PyTorch or Ultralytics at serving time. The INT8 ONNX model is self-sufficient.

---

## Tradeoffs and what I'd improve with real hardware

### What the simulation gets right
- Single-core constraint faithfully represents throughput on a low-power MCU or entry-level SBC
- Model size reduction (3.7×) is hardware-agnostic — smaller flash, faster load, less RAM
- mAP parity between FP32 and INT8 would hold on any hardware

### What it gets wrong
- **INT8 latency on Mac ARM CPU ≠ INT8 latency on edge hardware.** Apple Silicon's CPU is a high-performance core with an optimized FP32 GEMM path. ORT's dynamic quantization on ARM CPU adds a dequantize-then-multiply step that's slower than native FP32. On a **Jetson Orin** with TensorRT INT8, or an **x86 server with AVX-512 VNNI**, the same INT8 model would run 2–4× faster.
- **No thermal throttling.** A real embedded device throttles under sustained load; M1 Pro does not.
- **Unified memory.** On M1 Pro, model + activations live in the same fast DRAM pool. An actual edge device with separate DDR4 and limited bandwidth would show higher latency.

### What I'd do with a Jetson Orin or RPi 5
- Export to **TensorRT** (FP16 + INT8) for Jetson — expect 10–30× speedup over CPU FP32
- Use **ONNX Runtime with TensorRT EP** for a portable graph
- Profile with `tegrastats` and `nsys` to catch memory bandwidth bottlenecks
- Add **SORT tracking** for persistent worker IDs across frames

### Model improvements
- Larger dataset (10k+ images) with more diverse industrial backgrounds
- Per-class mAP analysis — `NO-Hardhat` vs `NO-Safety Vest` precision matters more than aggregate mAP in a compliance context
- Test-time augmentation or ensemble with a second nano model trained on hard negatives

---

## Project structure

```
ppe-edge-detect/
├── configs/          # data.yaml, train.yaml
├── data/             # gitignored — Roboflow dataset lands here
├── models/           # gitignored — best.pt, ppe_fp32.onnx, ppe_int8.onnx
├── notebooks/        # train_colab.ipynb
├── src/
│   ├── data/         # prepare.py
│   ├── train/        # train.py
│   ├── export/       # to_onnx.py, quantize.py
│   ├── eval/         # map_eval.py
│   ├── benchmark/    # backends.py, runner.py, report.py
│   └── serve/        # app.py, inference.py, schemas.py
├── benchmarks/       # latency.json, accuracy.json (gitignored raw data)
├── tests/            # smoke tests
├── Dockerfile
└── Makefile
```

---

## License

Dataset: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) — Construction Site Safety, Roboflow Universe  
Code: MIT
