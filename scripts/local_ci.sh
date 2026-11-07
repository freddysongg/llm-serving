#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

uv lock --check
uv run --locked python -m unittest discover -s tests -p test_harness.py
uv run --locked python -m unittest discover -s tests -p test_modal_l4.py
uv run --locked python -m unittest discover -s tests -p test_p1_sweep.py
uv run --locked python -m unittest discover -s tests -p test_p1_analysis.py
uv run --locked python -m unittest discover -s tests -p test_p3_sweep.py
uv run --locked python -m unittest discover -s tests -p test_p3_analysis.py
uv run --locked python -m unittest discover -s tests -p test_p2_router.py
uv run --locked python -m unittest discover -s tests -p test_p2_guidellm.py
uv run --locked python -m unittest discover -s tests -p test_p2_overhead.py
uv run --locked python -m unittest discover -s tests -p test_p2_reference.py
uv run --locked python -m unittest discover -s tests -p test_p2_modal.py
uv run --locked python -m unittest discover -s tests -p test_p2_analysis.py
uv run --locked pylint harness.py modal_l4.py p1_gpu.py p1_sweep.py p1_validation.py p1_analysis.py p3_sweep.py p3_analysis.py p2_router.py p2_simulator.py p2_benchmark.py p2_guidellm.py p2_overhead.py p2_reference.py p2_modal.py p2_analysis.py tests/test_harness.py tests/test_modal_l4.py tests/test_p1_sweep.py tests/test_p1_analysis.py tests/test_p3_sweep.py tests/test_p3_analysis.py tests/test_p2_router.py tests/test_p2_simulator.py tests/test_p2_benchmark.py tests/test_p2_guidellm.py tests/test_p2_overhead.py tests/test_p2_reference.py tests/test_p2_modal.py tests/test_p2_analysis.py tests/test_e2e.py

if ! docker info >/dev/null 2>&1; then
    echo "Docker must be running for the P0 end-to-end test" >&2
    exit 1
fi
if ! docker image inspect llm-d-inference-sim:v1.0.0-local >/dev/null 2>&1; then
    echo "Build llm-d-inference-sim:v1.0.0-local before running local CI (see README.md)" >&2
    exit 1
fi

uv run --locked python -m unittest discover -s tests -p test_e2e.py
uv run --locked python -m unittest discover -s tests -p test_p2_simulator.py
uv run --locked python -m unittest discover -s tests -p test_p2_benchmark.py
