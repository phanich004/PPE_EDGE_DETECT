.PHONY: install prepare train export quantize eval bench report serve docker-build docker-run test

export PYTHONPATH := $(shell pwd)

# ── Environment ────────────────────────────────────────────────────────────────
install:
	uv sync

# ── Pipeline steps ─────────────────────────────────────────────────────────────
prepare:
	uv run python src/data/prepare.py

train:
	PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python src/train/train.py

export:
	uv run python src/export/to_onnx.py

quantize:
	uv run python src/export/quantize.py

eval:
	OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python src/eval/map_eval.py

bench:
	OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python src/benchmark/runner.py

report:
	uv run python src/benchmark/report.py

# Run full pipeline from export onward (assumes training already done)
pipeline: export quantize eval bench report

# ── Serving ────────────────────────────────────────────────────────────────────
serve:
	uv run uvicorn src.serve.app:app --host 0.0.0.0 --port 8000 --reload

# ── Docker ─────────────────────────────────────────────────────────────────────
docker-build:
	docker buildx build \
		--platform linux/arm64,linux/amd64 \
		--tag ppe-edge-detect:latest \
		--push \
		.

docker-run:
	docker run --rm -p 8000:8000 \
		-v $(PWD)/models:/app/models:ro \
		ppe-edge-detect:latest

# ── Tests ──────────────────────────────────────────────────────────────────────
test:
	uv run pytest tests/ -v
