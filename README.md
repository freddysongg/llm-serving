# LLM serving

A reproducible study of vLLM serving goodput, latency, and cost on Modal GPUs. The work starts with a local simulator harness, then measures Qwen3-8B on L4 and A10 and compares prefix-aware routing policies.

Status: P0 local simulator harness and P1 L4 measurement campaign complete; P2–P5 remain planned. See [STATE.md](STATE.md) for evidence and limits and [docs/project.md](docs/project.md) for the project PRD, architecture diagram, measurement rules, and phase links.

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

The command starts and stops its own simulator container. It writes a JSON row for each point, a GuideLLM report and timestamped `.metrics.jsonl` archive of every successful Prometheus scrape under `raw/`, a final `.prom` snapshot, and chat/RAG curve PNGs in `results/smoke/<config-hash>/`. Repeating the command skips completed points. With no options, it runs concurrency 1, 2, 4, and 8 for 60 measured seconds per point after a two-second warmup. Simulator measurements validate the harness only; its TTFT curve is not calibrated to the L4 results. P1 hardware evidence is in [STATE.md](STATE.md).

## P1 remote L4 status

The pinned BF16, FP8, and AWQ Qwen3-8B snapshots are staged remotely; no weights are stored on the Mac. The measurement campaign completed 170 published points across 28 groups and produced 28 plots plus a summary. Fifteen selected longer-duration operating points meet the 3-second TTFT/150-millisecond ITL SLO with sufficient samples. The fourteen 60-second full-grid curves remain p95-thin, so analysis status is `complete_observed_curves_insufficient_p95_evidence` and there is no full-grid winner. Separate image-pull timing is unavailable, and the simulator TTFT curve is not calibrated to hardware. See [STATE.md](STATE.md) for measured values, cost context, and evidence limits.

Selected 300-second conservative goodput includes BF16 chat concurrency 8 at 111.70, FP8 chat 8 at 174.71, AWQ chat 8 at 273.04, AWQ RAG 4 at 84.76, and max-num-seqs-16 chat 16 at 200.88 output tokens/s. Prefix cache-on at concurrency 8 reached 115.00 versus 111.62 for its control, with measured cache hits. The 600-second batch confirmed FP8 RAG 4 at 67.78 and max-num-seqs-4 chat 4 at 59.64 tokens/s. All four selected 1,200-second RAG concurrency-2 pairs qualified: BF16 26.4683, n-gram 27.0141, max-num-seqs-4 26.4748, and max-num-seqs-16 26.4632 tokens/s. N-gram was 2.06% higher at this selected load; the max-num-seqs changes were effectively unchanged. The validation_pair entrypoint runs repeats 0 and 1 sequentially in one Modal app, accepts 300, 600, 900, or 1,200 measured seconds, and rejects 60 seconds. The existing 60-second sweep is unchanged. The equivalent single-pair command for BF16 RAG concurrency 2 is:

```sh
uv run --locked modal run p1_validation.py::validation_pair --model-format bf16 --workload rag --setting baseline --concurrency 2 --measured-seconds 1200
```

BF16 chat concurrency 8 was validated in the 300-second batch; all four 1,200-second RAG pairs were validated. See the [P1 results and acceptance notes](docs/p1.md). This command uses Modal resources; check live credits and spend controls before launching it.

For selected pairs at the same duration, `p1_validation.py::validation_batch` accepts `--pair-indices` as 1–10 distinct, comma-separated, even zero-based indices into `p1_sweep.FULL_POINTS`, plus `--measured-seconds`. Each index selects that point and its following repeat; the pairs run sequentially. This example selects BF16 and FP8 baseline chat concurrency 8:

```sh
uv run --locked modal run p1_validation.py::validation_batch --pair-indices 6,26 --measured-seconds 300
```

The completed 300-second batch selected nine pairs, including this example. The final 1,200-second batch completed all four RAG concurrency-2 pairs. The app's actual UI metered usage was $3.35, covered by credits; steady-state dollars-per-token values in [STATE.md](STATE.md) are estimates.

## Verification

Run the full local gate after building the pinned Docker image:

```sh
scripts/local_ci.sh
```

The gate checks the lockfile, fast unit/regression tests, pylint, then a Docker end-to-end test that checks chat/RAG artifacts, plots, resume, and cleanup. Docker Desktop must be running. The simulator figures are not GPU serving results.
