# Project state

Last updated: 2026-11-03

## Current phase

P0 local measurement setup is complete. P1–P4 are planned and have not been implemented or run. Begin P1 only after the P0 baseline is committed and its live budget gate is checked.

## What's built

- The Python harness starts and stops a pinned local Docker inference simulator, runs fixed-concurrency GuideLLM chat and RAG points, scrapes metrics, and writes atomic result rows with raw provenance and plots.
- Completed points can resume without overwriting valid rows. Stored summaries are checked against their GuideLLM reports and metrics archives; artifact paths stay within the point directory.
- The [project PRD](docs/project.md) defines the fixed SLO, measurement contract, architecture, budget boundaries, and phase gates. [P1](docs/p1.md), [P2](docs/p2.md), [P3](docs/p3.md), and [P4](docs/p4.md) describe planned work.

## Verification baseline

- scripts/local_ci.sh passed on 2026-11-03: uv lock check, 35 unit/regression tests, pylint 10.00/10, and two Docker end-to-end tests of chat/RAG artifacts, plots, resume, and cleanup.
- Local simulator smoke artifacts exist under ignored results/ on the development machine. They verify the harness only.
- No Qwen model has been served on a GPU for this project. There are no measured GPU goodput, cost, or routing conclusions.

## Active work and next gate

The P0 code and documentation are ready as an initial baseline. Before P1 implementation, review its spec, verify current Modal credits, workspace spend limit, GPU rates, model availability, and live CLI/API behavior. Then implement a bounded L4 smoke run before full sweeps.

## Known limits

- Local CI needs Docker Desktop and the pinned simulator image described in the [README](README.md).
- Simulator latency is configurable but not calibrated against P1 hardware yet; it cannot support real GPU throughput claims.
- The cost formula is a steady-state estimate until compared with actual Modal billing. No GPU billing evidence has been collected for this study.
