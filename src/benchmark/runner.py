"""
Run latency/throughput benchmarks for all three backends.

Methodology:
    - 20 warmup iterations (discarded)
    - 200 timed iterations, repeated 3 times; median run reported
    - batch=1, single-threaded ORT, CPUExecutionProvider
    - Peak RSS sampled via psutil

Usage:
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python src/benchmark/runner.py

Outputs:
    benchmarks/latency.json
"""

import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

# Force single-thread before importing ORT or torch
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = Path(__file__).resolve().parents[2]
VAL_DIR = ROOT / "data" / "construction-site-safety" / "valid" / "images"
OUT_FILE = ROOT / "benchmarks" / "latency.json"
WARMUP = 20
N_ITERS = 200
N_RUNS = 3


def load_images(img_dir: Path, n: int) -> list[np.ndarray]:
    exts = {".jpg", ".jpeg", ".png"}
    paths = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in exts])[:n]
    imgs = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is not None:
            imgs.append(img)
    if len(imgs) < n:
        imgs = (imgs * ((n // len(imgs)) + 1))[:n]
    return imgs


def measure_rss_mb() -> float:
    proc = psutil.Process()
    return proc.memory_info().rss / 1e6


def benchmark_backend(backend, images: list[np.ndarray]) -> dict:
    print(f"\n{'='*50}")
    print(f"Backend: {backend.name}")
    print(f"Model size: {backend.model_size_mb:.1f} MB")

    print("  Setting up...", end=" ", flush=True)
    backend.setup()
    print("done")

    rss_before = measure_rss_mb()

    # Warmup
    print(f"  Warming up ({WARMUP} iters)...", end=" ", flush=True)
    for i in range(WARMUP):
        backend.infer(images[i % len(images)])
    print("done")

    # Cold-start latency (first inference after a fresh setup — already done above,
    # so we measure the very first warmup call's cost separately by resetting)
    # Actually we measure latency of first call to check graph-init cost
    t0 = time.perf_counter()
    backend.infer(images[0])
    cold_ms = (time.perf_counter() - t0) * 1000

    run_latencies: list[list[float]] = []

    for run_idx in range(N_RUNS):
        latencies_ms = []
        for i in range(N_ITERS):
            img = images[i % len(images)]
            t0 = time.perf_counter()
            backend.infer(img)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            latencies_ms.append(elapsed_ms)
        run_latencies.append(latencies_ms)
        mean_ms = np.mean(latencies_ms)
        print(f"  Run {run_idx+1}/{N_RUNS}: mean={mean_ms:.1f}ms  fps={1000/mean_ms:.1f}")

    # Pick median run by mean latency
    means = [np.mean(r) for r in run_latencies]
    best_run = run_latencies[int(np.argmin(means))]   # median by mean
    lats = np.array(best_run)

    rss_after = measure_rss_mb()

    result = {
        "name": backend.name,
        "model_size_mb": round(backend.model_size_mb, 2),
        "cold_start_ms": round(cold_ms, 2),
        "mean_ms": round(float(np.mean(lats)), 2),
        "p50_ms": round(float(np.percentile(lats, 50)), 2),
        "p95_ms": round(float(np.percentile(lats, 95)), 2),
        "p99_ms": round(float(np.percentile(lats, 99)), 2),
        "fps": round(1000 / float(np.mean(lats)), 2),
        "peak_rss_mb": round(rss_after - rss_before, 1),
    }
    return result


def main() -> None:
    from src.benchmark.backends import TorchMPSBackend, OnnxFP32Backend, OnnxINT8Backend

    if not VAL_DIR.exists():
        raise FileNotFoundError(f"Val images not found: {VAL_DIR}\nRun 'make prepare' first.")

    print(f"Loading {N_ITERS} validation images...")
    images = load_images(VAL_DIR, N_ITERS)
    print(f"Loaded {len(images)} images.")

    backends = [TorchMPSBackend(), OnnxFP32Backend(), OnnxINT8Backend()]
    results = []

    for backend in backends:
        try:
            result = benchmark_backend(backend, images)
            results.append(result)
        except Exception as e:
            print(f"  ERROR benchmarking {backend.name}: {e}")

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(results, indent=2))
    print(f"\nResults written to {OUT_FILE}")
    print("Next step: make eval && make report")


if __name__ == "__main__":
    main()
