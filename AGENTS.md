# LLM serving development guide

## Purpose and scope

This repository measures vLLM serving capacity, latency, and cost for Qwen workloads. The result must be reproducible from raw evidence. [docs/project.md](docs/project.md) owns project requirements and architecture; [STATE.md](STATE.md) owns current progress. Read both before proposing or implementing a phase. P0 is a local simulator harness; P1–P4 are planned in their own docs. Do not start a later phase just because its spec exists.

## Vocabulary and evidence

- **TTFT:** time to first token. **ITL:** time between generated tokens. **Goodput:** highest measured output tokens/s at a complete sweep point with p95 TTFT at most 3 s and p95 ITL at most 150 ms.
- **Workload:** chat, RAG, or shared-prefix traffic as defined in the project PRD. **Point:** one fixed workload, configuration, concurrency, and repeat. **Curve:** the ordered set of completed points.
- Label simulator checks, live GPU measurements, estimates, and actual bills distinctly. Never cite simulator throughput as GPU throughput or a steady-state estimate as a bill.

## Coding invariants

- Preserve raw GuideLLM reports and metrics alongside each result row. A row is valid only when its summary agrees with its raw artifacts.
- Configuration hashes and point keys determine resume identity. Writes are atomic; valid completed points are not overwritten. Reject incomplete, conflicting, or path-escaping artifacts.
- Keep measurement windows, warmup, actual token counts, error counts, and repeat identifiers explicit. Do not alter the fixed SLO after seeing results.
- Keep long-running resources bounded: stop only containers or GPU functions this code started; close streams, clients, and subprocesses on success and failure.
- Match existing Python patterns and use uv with the lockfile. Prefer standard library or existing dependencies. Keep changes narrow, names descriptive, and comments limited to non-obvious reasons.

## Deployment and secrets boundary

P0 runs a local Docker simulator. P1–P3 GPU work will use Modal and vLLM only after those phases begin. Do not hardcode a Modal workspace, credential, GPU region, or paid setting in source. Keep tokens and local profiles out of Git. Verify live credits, workspace budget, spend limit, and rates before any GPU run; use timeouts and a short scale-down window. A successful local simulator test does not authorize a GPU sweep.

## Tests and verification

- **Unit tests:** cover calculations, parsing, validation, and policy decisions with small deterministic cases.
- **Regression tests:** encode a real failure or invariant, including corrupt rows, resume, raw provenance, SLO boundaries, path handling, and resource cleanup. Demonstrate the failure before a fix when practical.
- **End-to-end tests:** exercise the real path across components. P0 runs the CLI against Docker and checks both workloads, raw captures, plots, resume, and container cleanup. Future GPU phases need bounded live smoke tests and evidence checks in addition to local CI.
- Write a test when behavior or a trust boundary changes. Avoid tests that merely restate implementation. Keep fast tests separately invokable from Docker and paid-GPU checks.
- Run scripts/local_ci.sh before declaring P0 changes complete or committing. It checks the lockfile, unit/regression tests, pylint at 10.00/10, and the Docker end-to-end test. Docker and the pinned local simulator image are prerequisites.
- For P1–P3, also run the phase-specific measured gate in its spec before claiming a result. Update STATE.md with observed checks, limits, and next work.

## Git and documentation

Review the exact files being staged for secrets and large generated artifacts. The local .agents bundle, virtual environment, and results are ignored. Do not commit or push without an explicit user request. Do not add AGENTS.md to a commit unless the user explicitly requests that guide be included. Keep README focused on setup and reproduction; keep shared requirements in docs/project.md and current status in STATE.md.
