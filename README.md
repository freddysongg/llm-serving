<h1 align="center">LLM Serving</h1>

<p align="center">
  Measuring throughput, latency, and cost for serving open language models.
</p>

LLM Serving benchmarks Qwen models with vLLM on Modal GPUs. It compares model formats, GPU allocations, and routing policies under fixed latency targets, with raw measurements and analysis saved alongside the code.

## What's included

- **Benchmark harness:** GuideLLM workloads for chat and retrieval, with Prometheus metrics and resumable runs.
- **Serving experiments:** Qwen3-8B in BF16, FP8, and AWQ on L4 and A10 allocations.
- **Routing:** a comparison of round-robin, least-waiting, and prefix-affinity policies.
- **Evidence:** recorded configurations, raw captures, plots, and cost estimates.

## Results

Across five selected operating points that met the latency targets, the A10 allocation delivered 1.51–1.70× the L4 goodput and 15.8–25.2% lower estimated steady-state cost per output token. Two A10 allocation pairs used A10G hardware, and the L4 runs lack separate physical GPU attestation. These selected points do not establish a full-grid winner. The bounded live routing comparison showed no cache-hit advantage and missed its proxy-overhead target.

See the [results and limitations](docs/p4.md#bounded-result) for the full comparison.

## Local setup

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), and Docker. The example below builds the simulator for ARM64 and runs a short local benchmark:

```sh
docker build --platform linux/arm64 --build-arg TARGETOS=linux --build-arg TARGETARCH=arm64 -t llm-d-inference-sim:v1.0.0-local 'https://github.com/llm-d/llm-d-inference-sim.git#v1.0.0'
uv sync --locked
uv run --no-sync python harness.py --duration-seconds 10 --streams 1 --results-dir results/smoke
```

The harness starts and stops its own simulator container and saves results in `results/smoke/`. Simulator performance checks the measurement path; it does not predict GPU performance. GPU runs use Modal resources and can incur charges.

## Details

- [Architecture and measurement rules](docs/project.md)
- [Results, evidence, and limitations](docs/p4.md)
- [Project status](STATE.md)
- [Recorded evidence](evidence/p4/manifest.json)

<span id="p4-full-evidence-and-offline-reproduction"></span>
The [offline reproduction instructions](https://github.com/freddysongg/llm-serving/blob/59bd52388d15009c68a786e3c33cdec0e256fb38/README.md#p4-full-evidence-and-offline-reproduction) use the archived results and do not require a GPU or Modal access.
