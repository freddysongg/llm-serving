#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

uv lock --check
uv run --locked python -m unittest discover -s tests -p test_harness.py
uv run --locked pylint harness.py tests/test_harness.py tests/test_e2e.py

if ! docker info >/dev/null 2>&1; then
    echo "Docker must be running for the P0 end-to-end test" >&2
    exit 1
fi
if ! docker image inspect llm-d-inference-sim:v1.0.0-local >/dev/null 2>&1; then
    echo "Build llm-d-inference-sim:v1.0.0-local before running local CI (see README.md)" >&2
    exit 1
fi

uv run --locked python -m unittest discover -s tests -p test_e2e.py
