# Project state

Last updated: 2026-11-07

## Current phase

P0 local setup, the P1 L4 campaign, and P2's simulator and bounded live comparison are complete. P3 has measured matched A10 allocation and L4 BF16/AWQ curves, but its 60-second full grid remains p95-thin; five selected longer pairs qualify under the fixed SLO. P4's full P1–P3 evidence audit and documentation are published in this repository. Do not spend more credits on P3 without a specific measurement question that could change a claim. P5 remains planned.

## What's built

- The P0 Python harness runs fixed-concurrency GuideLLM points against a local Docker simulator, saves raw reports and metrics with atomic result rows, plots curves, and resumes valid points.
- The P1 Modal runner uses pinned BF16, FP8, and AWQ Qwen3-8B snapshots staged on the remote llm-serving-p1-models Volume. No model weights are stored on the Mac.
- The P1 sweep is organized as a 140-point matrix in 20-point chunks. The analysis CLI reads remote completion rows and marks groups with insufficient p95 evidence.
- The P2 streaming proxy implements round-robin, least-waiting, and 128-token prefix-affinity routing with a load cap. A separate cache-enabled two-replica simulator harness and pinned Production Stack reference router run the same fixed 128-request shared-prefix trace. Raw requests, routing decisions, metrics, and source identities are saved with validated result rows. A two-replica Qwen3-1.7B L4 smoke gated the bounded c2 comparison, which used the fixed trace.
- The P3 direct-serving runner records actual A10/A10G hardware, rate snapshots, configuration identity, raw captures, and validated completion rows on the existing Modal results Volume. Its analyzer matches A10 allocation and L4 points and separates estimated steady-state cost from actual app charges. See [P3](docs/p3.md) for the measured pairs and limits.
- The [P4 selected-pair package](evidence/p4/manifest.json) makes the five bounded P3 comparisons inspectable through 20 rows, five raw archives, and ten plots. The [full P1/P3 manifest](evidence/p4/full/p1_p3/manifest.json) adds 202 completed rows in 28 archives, covering all 172 P1 and 50 P3 markers across 33 archives and 46 plots. The [P2 manifest](evidence/p4/full/p2/manifest.json) covers 32 simulator and two live rows, overhead records, three archives, a summary, and four plots. The separate [CLI billing ledger](evidence/p4/full/billing/ledger.json) records project app usage before credits and a historical dashboard snapshot. Three incomplete P1/P3 raw attempts without completion markers are excluded.
- The [project PRD](docs/project.md) owns shared measurement rules. [P1](docs/p1.md), [P2](docs/p2.md), [P3](docs/p3.md), [P4](docs/p4.md), and [P5](docs/p5.md) hold phase specs.

## Observed verification

- P4's full local audit matched all 36 archive digests and 2,542 P1/P3 archive-member hashes, reconciled 222 P1/P3 completion markers, and validated all 32 P2 simulator and two P2 live rows. Independent offline analysis reproduced the full 25-comparison P3 summary, the original 28 P1 group objects, all 46 P1/P3 plots, and four P2 plots. All 30 displayed numeric cells in the five-row [P3 table](docs/p3.md#observed-result) matched recomputation. The independent P1/P3 auditor reran semantic row validation on two representative supplemental rows; the packager validated all supplemental rows. A fresh checkout at `a2ca554981251edacceb3fd48a65b7007aaa0a96` passed `uv sync --locked`, the P0 simulator smoke, and `scripts/local_ci.sh` (196 tests, Pylint 10.00/10, Docker checks). The existing simulator image was reused; no GPU measurement was rerun for P4. See [P4](docs/p4.md) for the audit and limits.
- After the P2 analysis plotting and rollback checks, `scripts/local_ci.sh` exited 0 in the working tree: 201 tests, Pylint 10.00/10, Docker end-to-end checks, and the uv lock check. This is distinct from the 196-test clean-checkout attempt above.
- Full local CI exited 0 after final P1 code changes and the prior docs snapshot: 100 unit/regression tests (35 harness, 34 Modal, 16 sweep/validation, 15 analysis), pylint 10.00/10, two Docker end-to-end tests, and the uv lock check. The serving image's CPU package and CLI preflight passed.
- Full local CI exited 0 after final P2 code: 178 tests, Pylint 10.00/10, Docker end-to-end checks, and the uv lock check.
- Full local CI exited 0 after P3 code and result documentation: 196 tests, Pylint 10.00/10, Docker end-to-end checks, and the uv lock check. The P3 analysis has 50 matched A10 allocation rows, no unmatched configuration hashes, and 18 plots. Five longer two-repeat pairs had sufficient p95 samples and zero request errors; across them, A10 allocation goodput was 1.51–1.70× L4 and estimated steady-state cost per million output tokens was 15.8–25.2% lower. BF16 RAG used actual A10G hardware; the other selected A10 points used actual A10. The local analysis and billing ledger are `results/p3-analysis/summary.json` and `results/p3-analysis/billing.json` (ignored by Git); raw result bundles are on `llm-serving-p1-results-v2`. Modal app pages showed about $5.41 of new P3 usage, and the workspace billing page showed $0 cash charges and $9.81 credits remaining at 2026-11-07 05:26 UTC. These actual app charges include startup and retries, so they are not per-point steady-state estimates.
- P2 simulator analysis (local: `results/p2-analysis-v3/summary.json`) validates all 32 matched points across four policies, concurrency 1/2/4/8, and two repeats: 4,096 offered requests, 4,072 measured successes, and zero request errors or metric-scrape failures. Every point has sufficient p95 samples. All 24 custom-policy points meet the fixed 3 s TTFT/150 ms ITL SLO. The reference meets it at six of eight points; its c8 p95 TTFT is 6.54/6.56 s with peak waiting of three. The simulator is not calibrated to L4 performance.
- The P2 L4 smoke (local: `results/p2-live/smoke/1793942141229841928-0dd961ed/summary.json`) confirmed both pinned Qwen3-1.7B replicas healthy and streaming together, with sampled peak GPU memory 20,346 of 23,034 MiB. The round-robin (local: `results/p2-live/p2/c646cb156512d19f03f735c4cf147bc87f4d5f4d332095e0c29dd995b090724c/round_robin-c2-r0.json`) and prefix-affinity (local: `results/p2-live/p2/657144104e5ad6b919cbe2ca9061367b82885f37d44c2e6664595d2d431407a9/prefix_affinity-c2-r0.json`) c2 rows share the same request hash and each have 128/128 successes, zero errors, 4,096 cache hits from 65,152 queries, and 32/64 repeated families colocated. Goodput was 60.3077/60.4205 output tokens/s, p95 TTFT 98.33/93.68 ms, and p95 ITL 33.08/33.05 ms, respectively. One run per arm shows no cache-hit advantage; the small TTFT difference is unresolved and supports no improvement claim.
- The current-source localhost overhead record (local: `results/p2-overhead/1793946099-048c8be48fdb4512895fbcf21eccefab.json`) measured 5.83 ms median and 24.89 ms p95 paired added TTFT across 128 warm direct/proxy pairs; the <5 ms p95 target was missed. Modal usage (local: `results/p2-live/usage.json`) displayed rounded app-level $0.27 smoke and $0.49 timed usage in credits, $0 out-of-pocket, and $15.44 credits remaining at the recorded snapshot. These actual usage figures are separate from estimated dollars per million output tokens. A 2026-11-06 `modal app list` showed the three P2 apps stopped with zero tasks.
- A same-payload, same-cached-simulator direct-versus-direct control (local: `results/p2-overhead/diagnostics/1793990806-aa18ddf2b82943448f79d4a02a720353.json`) measured 19.73 ms p95 signed and 22.78 ms p95 absolute TTFT difference across 128 pairs. Local timing noise is large; this control does not establish a proxy pass.
- The new `p2_modal.overhead_l4` hook uses the unchanged 128-pair protocol and a current-source fit-smoke gate. A fresh L4 fit smoke (local: `results/p2-live/smoke/1793992166011912406-b29f8a9b/1793992166011912406-b29f8a9b/summary.json`) reached `fit_confirmed` with 20,344/23,034 MiB sampled peak GPU memory; its nine raw hashes and source hash validated. Overhead apps `ap-I5wK8Rm9R7b6o0i40c3yBu` and `ap-Tks88uJrQvtiadWZp8wxRc` each queued about ten minutes without starting a container, then were canceled. Both stopped with zero tasks and $0 dashboard usage. The new smoke showed $0.10 metered credits, $0 billed, $15.34 credits remaining, and $27.84 workspace headroom at that snapshot.
- The first L4 overhead run (local: `results/p2-live/overhead/1793997210620781807-2efcd9ae/1793997512-d9585eed8c164c07b6132e49b28a2673.json`) on app `ap-O48ICJzcSZcntIH4jr1vAC` used that smoke and completed 128/128 measured pairs plus four warmups, with no run error or replica exit. Median added TTFT was 4.073 ms and p95 was 5.372 ms, missing the <5 ms target. Local raw recomputation and source, configuration, smoke, and log checks matched the result. The app stopped with zero tasks and $0.10 dashboard usage. Predeclared repeat app `ap-QsJSODqjVr42azZPiccBlM` queued about 30 minutes without starting a container, then was canceled and stopped with zero tasks and $0 usage; no second artifact exists. After the first run, the dashboard showed $15.25 credits remaining, $27.75 workspace headroom, and $0 billed.
- BF16 baseline chunk app ap-OWvKyMeGdW6NKvJQwfiDIe completed all 20 points: chat and RAG at concurrency 1, 2, 4, 8, and 16 with two repeats each. Raw rows are on llm-serving-p1-results-v2. Analysis produced two plots with status complete_observed_curves_insufficient_p95_evidence. Every 60-second point has fewer than 100 TTFT samples. No point recorded a request error or preemption.
- FP8 baseline chunk app ap-kdNOTLrloGSg5qIeBQaVmZ completed all 20 points without observed request errors or preemptions.
- Approximate BF16 output rates and p95 TTFT across the two provisional repeats:

| Concurrency | Chat output tokens/s | Chat p95 TTFT | RAG output tokens/s | RAG p95 TTFT |
| --- | ---: | ---: | ---: | ---: |
| 1 | ~16.4 | 0.211–0.219 s | ~14.9 | 0.983–0.998 s |
| 2 | ~30.5 | 0.426–0.434 s | ~26.4 | 1.902–1.933 s |
| 4 | ~59.1 | 0.738–0.749 s | ~43.3 | 3.632–3.691 s |
| 8 | ~109.9 | 1.338–1.342 s | 66.2–66.9 | 6.905–6.932 s |
| 16 | 110.1–110.5 | ~19.5 s | 66.3–66.6 | ~29.5 s |

At chat concurrency 8, output was about 109.9 tokens/s with mean GPU utilization 98.25% and no waiting; at 16, output stayed 110.1–110.5 with mean utilization 100% and peak waiting 11. RAG output similarly stayed at 66.2–66.9 tokens/s at concurrency 8 and 66.3–66.6 at 16, while mean utilization was 99.84–99.95% and 99.93–99.95% and peak waiting rose from 5–6 to 13. GuideLLM generator CPU time was 96.72/60.05 s at RAG concurrency 8 (1.61 core equivalent) and 102.42/60.05 s at 16 (1.71 core equivalent) on a four-CPU allocation. Chat p95 ITL was about 70.6 ms at concurrency 8 and 16; RAG p95 ITL was about 125–129 ms at concurrency 8. These observed plateaus and queues support saturation at those loads, but aggregate CPU use cannot exclude a single-core generator bottleneck, and short p95 values remain provisional.

- Approximate FP8 output rates and p95 TTFT across its two provisional repeats:

| Concurrency | Chat output tokens/s | Chat p95 TTFT | RAG output tokens/s | RAG p95 TTFT |
| --- | ---: | ---: | ---: | ---: |
| 1 | 25.25–25.30 | ~0.14 s | 22.60–22.62 | ~0.70 s |
| 2 | 49.57–49.62 | ~0.27 s | 40.04–40.12 | 1.36–1.37 s |
| 4 | ~94.88 | ~0.47 s | 66.63–66.64 | 2.30–2.31 s |
| 8 | 173.01–173.27 | 0.91–0.93 s | 97.93–98.06 | 5.17–5.19 s |
| 16 | ~173.67 | 12.50–12.52 s | 98.31–98.32 | 20.77–20.79 s |

FP8 chat concurrency 8 was confirmed by selected 300-second validation and RAG concurrency 4 by 600-second validation. FP8 RAG prompts averaged 3,012 actual input tokens against the nominal 3,000. These 60-second curves alone do not establish qualified goodput or a format winner.

- AWQ baseline chunk app ap-sm7uagY9ndwDtCWMizwxgv completed all 20 points. Across all three formats, analysis reports six groups with status complete_observed_curves_insufficient_p95_evidence; each has two repeats, every TTFT sample count is below 100, and no request errors or preemptions were observed.
- Approximate AWQ output rates and p95 TTFT across its two provisional repeats:

| Concurrency | Chat output tokens/s | Chat p95 TTFT | RAG output tokens/s | RAG p95 TTFT |
| --- | ---: | ---: | ---: | ---: |
| 1 | 45.93–45.96 | 0.158–0.160 s | ~36.65 | 0.891–0.897 s |
| 2 | 87.20–87.24 | 0.306–0.308 s | ~59.97 | 1.761–1.766 s |
| 4 | 159.29–160.00 | 0.607–0.787 s | 84.73–84.78 | 2.967–2.969 s |
| 8 | 274.14–274.16 | 1.171–1.175 s | ~106.75 | 6.579–6.580 s |
| 16 | 274.76–274.98 | 8.20–8.455 s | ~106.71 | 20.409–20.423 s |

AWQ chat concurrency 8 and RAG concurrency 4 were confirmed by selected 300-second validation; RAG concurrency 4 was near the 3-second TTFT threshold in the short runs. The full-grid winner remains undetermined.

- The first BF16 chat point (app ap-rJxxQzIwknf61xlT79mT7D) queued for 19 min 28 s and executed for 350.7 s. Server readiness took 244.34 s; point wall time was 340.92 s. Its published `server.log` recorded 11.815 s model load, 49.05 s `torch.compile`, and about 1.3 s CUDA graph capture; image-pull time was unavailable. These timings overlap and must not be summed. Its 60.04 s measured window had 3 successful requests, 0 errors, 1 incomplete request, and 4 TTFT samples. Actual input was 2,096 tokens across 4 requests (524 each) against the nominal 512 target.
- An earlier diagnostic run whose row failed validation logged a 7.53 s weight phase, 8.16 s load phase, 34.91 s compile phase, about 2 s of CUDA graph work, and 123.52 s engine initialization. These timings do not come from the published BF16 point. The phases overlap; image-pull time was unavailable.
- Modal CLI billing for the first validated BF16 point app was about $0.10984 metered, covered by credits, including startup. The final 1,200-second batch app's Modal UI metered usage was $3.35 (L4 $2.40, CPU $0.57, memory $0.38, 63.93 KiB network egress), also covered by credits. At P1 close, the workspace UI showed $13.80 credits used, $0 billed, $16.20 credits remaining, and $28.70 usage left of the $42.50 limit. App and workspace charges include startup; neither is a steady-state dollars-per-million estimate.

## P1 results and acceptance

The prefix control/treatment chunk, indices 60–79, completed all 20 points across the original app ap-2mx1DqKnJUBjdFRqd7gPRk and resumed app ap-bbcx71mfNoNA4yPSV6mYHT; the resumed app stopped cleanly. Control cache hits and queries were zero at all loads; cache-on concurrency 8 recorded 7,296 hits and 16,928 queries in each repeat. At concurrency 8, control output was 109.72–109.85 tokens/s with p95 TTFT 1.304–1.305 s; cache-on output was 114.61–114.71 tokens/s with p95 TTFT 0.978–1.097 s. At concurrency 16, cache-on output was 115.11–116.09 tokens/s with p95 TTFT 18.674–18.723 s, above the 3 s SLO. These are provisional comparisons, not SLO-qualified goodput.

The n-gram chunk, indices 80–99 (app ap-mu62qWLW4qioOpcIJmQAVg), completed all 20 points and stopped cleanly. No request errors or preemptions were observed. N-gram chat output at concurrency 8 was 116.54/117.63 tokens/s with p95 TTFT 1.483/1.311 s, versus BF16 baseline about 109.9 tokens/s and 1.34 s. At concurrency 16, n-gram chat was 118.41/116.34 tokens/s with p95 TTFT 20.871/20.368 s, above the 3 s SLO. Its concurrency-1 rates varied from 15.27 to 18.17 tokens/s and concurrency-4 from 62.56 to 71.40 tokens/s. N-gram RAG concurrency 2 was 25.98/27.63 tokens/s with p95 TTFT 1.936/1.841 s, versus BF16 baseline about 26.4 tokens/s and 1.90–1.93 s; this mixed comparison does not support an improvement claim. RAG concurrency-4 p95 TTFT was 3.760/3.731 s, above the SLO. All are provisional 60-second measurements.

The max-num-seqs-4 chunk, indices 100–119 (app ap-a5ZkgelA9aV0pcg4eLkveB), completed all 20 points and stopped; no request errors were observed. At offered concurrency 4/8/16, chat output was 59.57/59.57, 59.57/59.43, and 59.30/59.23 tokens/s across repeats; p95 TTFT rose from 0.661/0.651 to 17.755/17.822 and 52.190/52.232 s. Peak waiting reached 4 at concurrency 8 and 12 at 16. RAG output at those loads was 43.80/43.83, 44.03/43.89, and 44.10/43.96 tokens/s; p95 TTFT was 3.588/3.643, 21.109/21.110, and 55.788/55.954 s. Peak RAG waiting was 5/6 at concurrency 8 and 13 at 16. Output plateaued while queueing and latency grew above the configured sequence cap; the curves remain provisional.

The final max-num-seqs-16 short chunk, indices 120–139 (app ap-YJrwvnsQHoxVhyS456WGuZ), completed all 20 calls and stopped at 20:36:08 ET. Its 60-second chat concurrency-16 repeats provisionally passed the 3 s TTFT/150 ms ITL SLO at about 203.95 tokens/s conservative output, but had only 36 or more successes per repeat. The selected 300-second pair below confirms this operating point at 200.8813 tokens/s. RAG concurrency 2 was later qualified by the 1,200-second pair below.

The 300 s validation batch app ap-SsnWZ6CuZRQ9G3qgMqnox9 completed 18/18 calls and stopped cleanly. It added eight 300-second groups with nine confirmed SLO operating points. Conservative goodput for these selected points:

| Setting/workload | Concurrency | Output tokens/s |
| --- | ---: | ---: |
| BF16 chat | 8 | 111.7018 |
| FP8 chat | 8 | 174.7060 |
| AWQ chat | 8 | 273.0362 |
| AWQ RAG | 4 | 84.7612 |
| Prefix control | 8 | 111.6204 |
| Prefix cache-on | 8 | 115.0024 |
| N-gram chat | 8 | 118.5106 |
| Max-num-seqs-16 chat | 8 / 16 | 111.6750 / 200.8813 |

The cache-on 300-second repeats each recorded 20,608 hits from 71,944 queries; control recorded zero. AWQ RAG passed p95 TTFT at 2.606/2.856 s, so the lower-load fallback was skipped. The 600 s batch app ap-FD7ZfNRdtFEPS1O50FNqCc then completed all four calls and stopped cleanly. FP8 RAG concurrency 4 had conservative goodput 67.7809 tokens/s, p95 TTFT about 1.847 s in both repeats, and 200 successes per repeat; its estimated steady-state cost was $4.5785 per million output tokens. BF16 max-num-seqs-4 chat concurrency 4 had conservative goodput 59.6380 tokens/s, p95 TTFT 0.704/0.710 s, and 136 successes per repeat; its estimated steady-state cost was $5.2036 per million output tokens. These estimates exclude startup and are separate from Modal billing. Selected results qualify their operating points, but the 60-second full grid still lacks p95 evidence for a winner.

The final 1,200 s RAG validation batch app ap-EL6w2RNxJqWnlZ1O0tvfRN completed all 8 calls with CLI exit 0; Modal showed it stopped at 2026-11-05 03:16:52 ET. Every concurrency-2 pair had sufficient samples and passed the 3 s TTFT/150 ms ITL SLO:

| BF16 setting | Successes per repeat | Conservative output tokens/s | p95 TTFT per repeat | p95 ITL per repeat | Estimated steady-state $/1M output tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 158 / 158 | 26.4683 | 1.864854 / 1.861052 s | 69.324 / 69.314 ms | $11.72473 |
| N-gram | 161 / 162 | 27.0141 | 1.034785 / 1.259970 s | 74.738 / 77.456 ms | $11.48784 |
| Max-num-seqs-4 | 158 / 158 | 26.4748 | 1.864008 / 1.861905 s | 69.303 / 69.313 ms | $11.72183 |
| Max-num-seqs-16 | 158 / 158 | 26.4632 | 1.863513 / 1.860136 s | 69.325 / 69.313 ms | $11.72697 |

N-gram's selected conservative goodput was 2.06% above BF16 baseline at this load; the max-num-seqs changes were effectively unchanged. These dollars-per-million figures are steady-state estimates, separate from the final app's $3.35 UI metered usage above. The first call queued about 20 min 03 s; its container startup took 4.72 s, remaining calls showed 0 ms warm startup, and separate image-pull time was unavailable. Do not sum overlapping startup phases.

The original `uv run --locked python p1_analysis.py --output-dir results/p1-analysis` exited 0 and wrote [its 170-row summary](evidence/p4/full/p1_p3/analysis/p1-summary.json) plus 28 plots in 28 groups, with fifteen selected confirmed operating points and status `complete_observed_curves_insufficient_p95_evidence`. Raw bundles were validated then; one 1,200-second baseline row was separately hash-spotchecked across all ten artifacts. P4 later redownloaded and audited all 172 completed P1 raw bundles, including two L4 rows added for P3. The 14 short curves remain p95-thin, so selected qualified points do not establish a full-grid winner. P2 results and their limits are recorded above; P0's simulator does not establish real-GPU routing performance.

## Known limits

- P3's 60-second full curves lack sufficient p95 samples for a full-grid winner. Five longer selected matched points qualify, but they do not establish a global A10/L4 winner; BF16 RAG A10 allocation resolved to A10G, and P1 L4 rows lack separate physical GPU attestation. P4 publishes the completed P1–P3 evidence; its clean checkout reproduced local setup and CI, not paid GPU measurements.
- All fourteen short matrix curves are complete at 60 seconds per point, but their p95 estimates are provisional. Fifteen selected longer-duration operating points are qualified; do not declare a full-grid winner from these selections.
- Image-pull time was not separately available, so the cold-start breakdown is incomplete. The later P4 audit redownloaded and hashed the completed raw bundles; three orphan attempts without completion markers were excluded.
- P0 simulator and BF16 L4 TTFT both rise with load, but their inflections differ substantially: at concurrency 8, chat p95 was 11.610 s in one simulator run versus about 1.34 s across two provisional GPU repeats; RAG was 14.389 s versus about 6.9 s. The simulator is not calibrated for P2 routing conclusions.
- P2's simulator has sufficient p95 samples for its own matched curves, but its latency model is not calibrated to L4. The bounded live check has one c2 run per policy, identical cache counters, and no observed cache-hit advantage in that pair; the small TTFT difference is unresolved. It cannot establish repeat spread or a global winner. Localhost and first L4 overhead p95 both miss the <5 ms acceptance target; local direct-versus-direct timing noise is large, and the L4 repeat did not run.
- A local MockTransport repro confirmed that the P2 proxy does not remove headers nominated by incoming or outgoing `Connection` headers; the fixed P2 workload does not require such headers, so this is a follow-up before using the proxy as a general gateway rather than a P2 workload acceptance blocker.
- P3's selected cost figures use a recorded steady-state rate snapshot; rounded app-level billing includes startup and retries and cannot validate a point-level cost. The workspace billing figure is a historical snapshot. P1's earlier L4 rate basis differs from P3's and should not be mixed without repricing.
- A user-approved Docker build-cache prune reclaimed 2.036 GB without removing images or volumes; the Mac had about 14 GiB free at the 2026-11-06 check. Model weights remain remote. Local CI needs Docker Desktop and the pinned simulator image in the [README](README.md).
