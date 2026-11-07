# LLM serving: project PRD and architecture

## Outcome

Measure how much Qwen inference one GPU can serve while keeping latency acceptable, and what that capacity costs. The primary result is the highest measured output-token rate that satisfies the fixed latency limits, paired with estimated dollars per million output tokens. Publish full load curves, raw captures, configuration, and actual billing records so the conclusion can be challenged.

P0–P3 have measured results with limits recorded in [STATE.md](../STATE.md). The P4 evidence audit and reproduction steps are published in the [README](../README.md#p4-full-evidence-and-offline-reproduction); P5 remains planned. Simulator results are not claims of GPU performance.

## Questions

1. How do load, model format, prefix caching, speculative decoding, and sequence limits change useful throughput on an L4?
2. Does a prefix-aware router preserve enough cache locality to beat simpler policies without adding meaningful latency?
3. Does an A10 deliver a lower cost per SLO-qualified output token than an L4 for the same workload?
4. Which observations are reproducible, and which depend on a particular model, GPU, workload, or billing window?
5. After the initial study, which measured bottleneck is worth improving, and does the change help at the same latency target?

## Architecture

```mermaid
flowchart LR
  subgraph local["P0 local harness — implemented"]
    H["Python harness"] -->|starts and stops| S["Docker inference simulator"]
    H -->|runs fixed load point| G["GuideLLM"]
    G -->|streaming requests| S
    S -->|Prometheus metrics| H
    G -->|raw report| H
    H --> R["Atomic result rows, raw captures, plots"]
  end
  subgraph gpu["P1–P3 GPU study — measured, bounded"]
    M["Modal GPU: L4 or A10"] --> V["vLLM serving Qwen"]
    B["GPU harness and GuideLLM"] -->|direct P1/P3 requests| V
    B -->|P2 requests| X["P2 streaming router"]
    X -->|routes requests| V
    V -->|responses and metrics| B
    B --> O["Measured results on Modal Volume"]
  end
  R --> P["P4 full P1–P3 evidence audit — published"]
  O --> P
  P --> Q["P5 targeted optimization — planned"]
```

The P0 simulator checks the measurement path; its latency and throughput are not predictions for vLLM. The GPU results have their own sample-size and hardware limits. The router is a P2 experiment, not part of every P1 or P3 baseline.

## Measurement contract

- **Workloads:** chat targets 512 input and 256 output tokens; RAG targets 3,000 input and 200 output tokens. A separate shared-prefix workload tests cache behavior.
- **Models:** Qwen/Qwen3-8B in BF16, Qwen/Qwen3-8B-FP8, and Qwen/Qwen3-8B-AWQ where tokenizer, sampling, and revision can be held comparable. P2's two-replica validation uses Qwen/Qwen3-1.7B.
- **Load:** GuideLLM sends requests to localhost in the serving container for GPU runs, keeping external network latency out of time to first token (TTFT). Fixed concurrency points run separately so interrupted points can resume.
- **Latency target:** p95 TTFT at most 3 seconds and p95 inter-token latency (ITL) at most 150 milliseconds. These thresholds were fixed before P0 measurement.
- **Goodput:** the highest measured output tokens per second among complete sweep points satisfying both latency targets. Show the entire curve, error rate, and repeat spread; a single point is not a winner.
- **Cost:** estimate steady-state dollars per million output tokens from the measured output rate and all-in compute rate. Keep actual Modal charges, including startup and idle time, in a separate cost log. Reconcile the estimate with billing before publishing a cost claim.
- **Provenance:** capture GPU, model revision, serving configuration, workload, run ID, configuration hash, concurrency, repeat, duration, actual token counts, GuideLLM version/seed/errors/CPU use, TTFT and ITL p50/p95, output rate, GPU/CPU/memory rates, queue/KV-cache/preemption/prefix-cache metrics, and raw reports where applicable.

Each GPU sweep point should be an idempotent Modal call with a timeout. Persist a complete row on a Modal Volume under its configuration and point key so a preemption can resume without duplicating results. Keep raw reports and metrics tied to the row. These are P1 design requirements, not claims about current P0 fields.

## Phase gates

| Phase | Purpose | Evidence required |
| --- | --- | --- |
| P0 | Prove the local measurement path | Unit/regression suite, Docker end-to-end run, raw captures, resume, plots, cleanup |
| [P1](p1.md) | Measure and tune Qwen3-8B on L4 | Repeated full curves, latency/goodput/cost evidence, resource and queue diagnosis |
| [P2](p2.md) | Compare routing policies | Two-backend simulator curves and bounded GPU validation |
| [P3](p3.md) | Compare GPU economics | Matched L4/A10 curves at the same SLO and workload |
| [P4](p4.md) | Publish the study | Reproduction steps, raw results, plots, cost log, limits, postmortem |
| [P5](p5.md) | Diagnose and improve one measured bottleneck | A controlled before/after comparison with raw evidence, regression checks, and cost impact |

Do not begin a later phase merely because its document exists. Update [STATE.md](../STATE.md) when the measured evidence changes.

## Budget and boundaries

The cash target is $0 by using Modal Starter monthly compute credits across November and December 2026. A $25 reserve is for unexpected charges, not permission to exceed credits. Before the first GPU run and after each session, verify current credits, workspace budget, spend limit, and actual charges. Put short scale-down windows on GPU functions and do not select a paid region. Treat [Modal pricing](https://modal.com/pricing), [budgets](https://modal.com/docs/guide/budgets), and [resource billing](https://modal.com/docs/guide/resources) as runtime sources of truth.

The study excludes Kubernetes/KEDA, node autoscaling, tensor parallelism, disaggregated prefill/decode, custom kernels, SGLang or TRT-LLM comparisons, and a UI.

## P0 basis and first hardware prediction

The implemented local command starts a pinned llm-d-inference-sim image, runs GuideLLM with warmup, scrapes /metrics, writes complete rows atomically, and plots chat/RAG curves. Its load-sensitive latency is configured for harness testing. Compare the shape of simulator TTFT versus concurrency with P1 before using it to support any P2 routing conclusion. See [simulator latency configuration](https://github.com/llm-d/llm-d-inference-sim/blob/main/docs/latency-simulation.md).

Before GPU results, the memory-only L4 prediction is roughly 300 GB/s of bandwidth divided by roughly 16 GB of BF16 weights: a single-stream decode ceiling a little below 20 tokens/s. It ignores compute, KV-cache traffic, and other overhead; P1 must explain the measured gap.

Use Modal's [vLLM example](https://modal.com/docs/examples/llm_inference) and GuideLLM's [benchmark documentation](https://vllm-project.github.io/guidellm/stable/getting-started/benchmark/) as starting points, then verify their live behavior before implementation.
