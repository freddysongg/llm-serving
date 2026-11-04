# LLM serving

A reproducible study of vLLM serving goodput, latency, and cost on Modal GPUs. The work starts with a local simulator harness, then measures Qwen3-8B on L4 and A10 and compares prefix-aware routing policies.

Status: P0 local simulator harness implemented and locally verified; no GPU results yet. See [STATE.md](STATE.md) for current progress and [docs/project.md](docs/project.md) for the project PRD, architecture diagram, measurement rules, and links to P1–P4.

## Local setup and smoke run

With Docker Desktop running and `uv` installed, build the official simulator source at tag `v1.0.0` for ARM64, then install the locked Python dependencies:

```sh
docker build --platform linux/arm64 --build-arg TARGETOS=linux --build-arg TARGETARCH=arm64 -t llm-d-inference-sim:v1.0.0-local 'https://github.com/llm-d/llm-d-inference-sim.git#v1.0.0'
uv sync
```

This build produced local image `sha256:b0fadf5db8ffa138c6f61e234ca2f222f5a87f0273d5c7592fd38de4ae86a5bb` during P0. The harness records the actual local image ID in its configuration hash. Python requires version 3.12 or later; dependency versions are pinned in `uv.lock` (`guidellm==0.8.1`, `modal==1.6.3`).

Run a short check of both workloads at concurrency 1:

```sh
uv run --no-sync python harness.py --duration-seconds 10 --streams 1 --results-dir results/smoke
```

The command starts and stops its own simulator container. It writes a JSON row for each point, a GuideLLM report and timestamped `.metrics.jsonl` archive of every successful Prometheus scrape under `raw/`, a final `.prom` snapshot, and chat/RAG curve PNGs in `results/smoke/<config-hash>/`. Repeating the command skips completed points. With no options, it runs concurrency 1, 2, 4, and 8 for 60 measured seconds per point after a two-second warmup. Simulator measurements validate the harness only; GPU results, cost log, and hardware limitations will be added after the planned Modal runs.


## Verification

Run the full local gate after building the pinned Docker image:

```sh
scripts/local_ci.sh
```

The gate checks the lockfile, fast unit/regression tests, pylint, then a Docker end-to-end test that checks chat/RAG artifacts, plots, resume, and cleanup. Docker Desktop must be running. The simulator figures are not GPU serving results.
