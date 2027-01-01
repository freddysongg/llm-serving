# LLM serving

A study of vLLM serving throughput, latency, and cost. It uses a local simulator to check the measurement harness, then benchmarks Qwen3-8B on Modal's L4 and A10 allocations and tests a prefix-aware router.

## Results

Across five selected, longer-running comparisons that met the fixed latency targets, the A10 allocation delivered **1.51–1.70× the L4 goodput** and **15.8–25.2% lower estimated steady-state cost per output token**. Each point had two repeats per allocation and no request errors. Goodput is the lower output rate of the two repeats.

| Example | A10 allocation | L4 allocation |
| --- | ---: | ---: |
| AWQ chat, concurrency 8 | 438.5 tokens/s | 273.0 tokens/s |
| BF16 RAG, concurrency 4 | 73.3 tokens/s | 45.4 tokens/s |

These are selected operating points, not a full-grid hardware winner. Two BF16 RAG pairs received A10G hardware, and the L4 runs lack separate physical GPU attestation. The shorter full-grid curves had too few samples for reliable p95 comparisons. Cost figures are estimates, not actual bills. The bounded live router comparison showed no cache-hit advantage and missed its proxy-overhead target. See the [complete result table, plots, and limitations](docs/p4.md#bounded-result).

## Explore and reproduce

- [Offline evidence reproduction](#p4-full-evidence-and-offline-reproduction) regenerates the comparisons and plots from archived results without a GPU or Modal access. It requires Python 3.12+, `uv`, and approximately 700 MiB of scratch space for the selected-pair run.
- [Architecture and measurement rules](docs/project.md) describe the harness, workloads, and latency targets. [Project state](STATE.md) records completed work and verification.
- The simulator checks the measurement path; its performance is not a prediction of GPU performance. A targeted optimization phase remains planned.

## Local setup and smoke run

With Docker Desktop running and `uv` installed, build the official simulator source at tag `v1.0.0` for ARM64, then install the locked Python dependencies:

```sh
docker build --platform linux/arm64 --build-arg TARGETOS=linux --build-arg TARGETARCH=arm64 -t llm-d-inference-sim:v1.0.0-local 'https://github.com/llm-d/llm-d-inference-sim.git#v1.0.0'
uv sync --locked
```

The image ID depends on the local build; the harness records it in its configuration hash. Python requires version 3.12 or later. `uv.lock` pins the local dependencies, including GuideLLM 0.8.1 and Modal 1.6.3.

Run a short check of both workloads at concurrency 1:

```sh
uv run --no-sync python harness.py --duration-seconds 10 --streams 1 --results-dir results/smoke
```

The command starts and stops its own simulator container. It writes a JSON row for each point, a GuideLLM report and timestamped `.metrics.jsonl` archive of every successful Prometheus scrape under `raw/`, a final `.prom` snapshot, and chat/RAG curve PNGs in `results/smoke/<config-hash>/`. Repeating the command skips completed points. With no options, it runs concurrency 1, 2, 4, and 8 for 60 measured seconds per point after a two-second warmup. Simulator measurements validate the harness only; its TTFT curve is not calibrated to the L4 results. P1 hardware evidence is in [STATE.md](STATE.md).

## P1 remote L4 status

The pinned BF16, FP8, and AWQ Qwen3-8B snapshots are staged remotely; no weights are stored on the Mac. The original P1 analysis covers 170 rows across 28 groups and produced 28 plots. Two later L4 rows support the P3 comparison, making 172 completed P1 rows in the [full P1/P3 manifest](evidence/p4/full/p1_p3/manifest.json). Fifteen selected longer-duration P1 operating points meet the 3-second TTFT/150-millisecond ITL SLO with sufficient samples. The fourteen 60-second full-grid curves remain p95-thin, so there is no full-grid winner. Separate image-pull timing is unavailable, and the simulator TTFT curve is not calibrated to hardware. See [STATE.md](STATE.md) for measured values, cost context, and evidence limits.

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

## P4 full evidence and offline reproduction

The [P4 result table](docs/p4.md#bounded-result) covers five matched BF16/AWQ operating points from P3. Its [selected manifest](evidence/p4/manifest.json) maps the 20 rows, five raw archives, ten plots, configuration hashes, and historical [rate snapshot](evidence/p4/summary.json). The [full P1/P3 manifest](evidence/p4/full/p1_p3/manifest.json) adds 202 completed rows in 28 archives, linking all 172 P1 and 50 P3 completion markers, the original [P1](evidence/p4/full/p1_p3/analysis/p1-summary.json) and [P3](evidence/p4/full/p1_p3/analysis/p3-summary.json) summaries, and 46 [plots](evidence/p4/full/p1_p3/plots). The [P2 manifest](evidence/p4/full/p2/manifest.json) links 32 simulator and two live rows, overhead records, three raw archives, a [summary](evidence/p4/full/p2/summary.json), and four [plots](evidence/p4/full/p2/plots). The [CLI billing ledger](evidence/p4/full/billing/ledger.json) links project app usage before credits, while the selected [dashboard transcription](evidence/p4/billing.json) preserves its earlier snapshot. Three incomplete P1/P3 raw attempts without completion markers are excluded.

The selected model snapshots are `Qwen/Qwen3-8B` BF16 at `b968826d9c46dd6066d109eabc6255188de91218` and `Qwen/Qwen3-8B-AWQ` at `4da05a8edb55c6046cce958586c33b61da07bb79`. The remote serving image pins CUDA 12.9.0, Python 3.12, vLLM 0.21.0, transformers 4.57.6, and GuideLLM 0.8.1. All selected points use GuideLLM seed 42, a two-second discard window, chat targets of 512 input/256 output tokens or RAG targets of 3,000 input/200 output tokens, two repeats, and the fixed p95 TTFT ≤ 3 s and p95 ITL ≤ 150 ms limits. Each row records the actual token counts and full serving configuration. The full manifests preserve the other model revisions, workload identities, and raw hashes.

The wider P1 matrix also uses `Qwen/Qwen3-8B-FP8` at `220b46e3b2180893580a4454f21f22d3ebb187d3`. P2's two-replica L4 run uses `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, vLLM 0.21.0, transformers 5.8.1, and GuideLLM 0.8.1. Its simulator prompt renderer pins `vllm/vllm-openai-cpu@sha256:2990e8ea76ee828a523598922efda6bc06513d48bdf91cc280aae415c144f5ce`; the Production Stack reference pins commit `e8cb4959ebfa333714ef468a3aefe158a65a09e6`. The [P2 manifest](evidence/p4/full/p2/manifest.json) ties those identities to the recorded trace and rows.

From the repository root, this selected-pair pass needs about 700 MiB of free scratch space. It verifies all five archive digests against the [manifest](evidence/p4/manifest.json) **before** extracting anything, rejects unsafe or duplicate members, and removes only its own temporary directory on exit. It regenerates the selected comparisons and plots without Modal access or a GPU:

```sh
(
set -e
P4_ROWS_DIR=$(mktemp -d)
trap 'rm -r -- "$P4_ROWS_DIR"' EXIT
uv run --locked python - "$P4_ROWS_DIR" <<'PY'
import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path, PurePosixPath

source_root = Path("evidence/p4")
target_root = Path(sys.argv[1])
manifest = json.loads((source_root / "manifest.json").read_text())
archives = [
    (source_root / pair["archive"], pair["archive_sha256"])
    for pair in manifest["pairs"]
]
for archive, expected in archives:
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise ValueError(f"archive digest mismatch: {archive}")
print(f"verified {len(archives)} selected archive digests")
for archive, _ in archives:
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle:
            parts = PurePosixPath(member.name)
            if (not member.isfile() or parts.is_absolute() or not parts.parts
                    or any(part in ("", ".", "..") for part in parts.parts)):
                raise ValueError(f"unsafe archive member: {archive}: {member.name}")
            output = target_root.joinpath(*parts.parts)
            output.parent.mkdir(parents=True, exist_ok=True)
            source = bundle.extractfile(member)
            if source is None:
                raise ValueError(f"missing member contents: {archive}: {member.name}")
            with source, output.open("xb") as saved:
                shutil.copyfileobj(source, saved)
PY
uv run --locked python - "$P4_ROWS_DIR" <<'PY'
import json
import sys
from pathlib import Path

from modal_l4 import validate_point_row

selected_rows = sorted(Path(sys.argv[1]).glob("p[13]/*/*.json"))
if len(selected_rows) != 20:
    raise ValueError(f"expected 20 selected rows, found {len(selected_rows)}")
for selected_row in selected_rows:
    validate_point_row(json.loads(selected_row.read_text(encoding="utf-8")), selected_row)
print(f"validated {len(selected_rows)} raw rows")
PY
uv run --locked python p3_analysis.py --rows-dir "$P4_ROWS_DIR" --output-dir results/p4-selected-analysis \
  --l4-gpu-dollars-per-second 0.000222 --a10-gpu-dollars-per-second 0.000306 \
  --cpu-dollars-per-core-second 0.0000131 --memory-dollars-per-gib-second 0.00000222 \
  --observed-utc 2026-11-07T05:23:08Z
)
```

The subshell stops before analysis if a digest, extraction, or raw validation fails, without changing the interactive shell's settings. The validation step checks every selected row against its full raw bundle. The rates above reproduce the recorded November 7 estimate; they are not a current billing quote. The offline output has five selected comparisons and ten plots. Its overall status is `incomplete_matched_curves` because the package intentionally omits the short full grid. The original [summary](evidence/p4/summary.json) records the 50 matched P3 rows and why those curves lack sufficient p95 samples.

For **all completed P1–P3 curves**, run the following from a clean checkout with the locked environment and at least 3.5 GiB free for scratch extraction and generated plots. The script checks every archive against its manifest before writing any output, then rejects links, absolute or parent-traversal paths, and duplicate members during extraction. The subshell stops at the first failure and removes only its own temporary extraction directory on exit; generated analyses remain under `results/p4-full-*`. P2 simulator, live, and overhead captures go into separate roots because their source trees have different meanings.

```sh
(
set -e
P4_RAW_DIR=$(mktemp -d)
trap 'rm -r -- "$P4_RAW_DIR"' EXIT
uv run --locked python - "$P4_RAW_DIR" <<'PY'
import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path, PurePosixPath

target_root = Path(sys.argv[1])
selected_root = Path("evidence/p4")
full_root = selected_root / "full"
selected = json.loads((selected_root / "manifest.json").read_text())
p1_p3 = json.loads((full_root / "p1_p3/manifest.json").read_text())
p2 = json.loads((full_root / "p2/manifest.json").read_text())
archives = [
    (selected_root / pair["archive"], pair["archive_sha256"], target_root / "p1_p3")
    for pair in selected["pairs"]
]
archives += [
    (full_root / "p1_p3" / entry["path"], entry["sha256"], target_root / "p1_p3")
    for entry in p1_p3["additional_archives"]
]
archives += [
    (full_root / "p2" / entry["path"], entry["sha256"], target_root / f"p2_{name}")
    for name, entry in p2["archives"].items()
]
for archive, expected, _ in archives:
    actual = hashlib.sha256(archive.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"archive digest mismatch: {archive}")
print(f"verified {len(archives)} archive digests")

for archive, _, destination in archives:
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle:
            parts = PurePosixPath(member.name)
            if (not member.isfile() or parts.is_absolute() or not parts.parts
                    or any(part in ("", ".", "..") for part in parts.parts)):
                raise ValueError(f"unsafe archive member: {archive}: {member.name}")
            output = destination.joinpath(*parts.parts)
            output.parent.mkdir(parents=True, exist_ok=True)
            source = bundle.extractfile(member)
            if source is None:
                raise ValueError(f"missing member contents: {archive}: {member.name}")
            with source, output.open("xb") as saved:
                shutil.copyfileobj(source, saved)
print(f"extracted completed evidence under {target_root}")
PY

uv run --locked python - "$P4_RAW_DIR" <<'PY'
import json
import sys
from pathlib import Path

from modal_l4 import validate_point_row
from p2_analysis import load_rows
from p2_modal import validate_live_point

root = Path(sys.argv[1])
p1_p3_rows = sorted((root / "p1_p3").glob("p[13]/*/*.json"))
if len(p1_p3_rows) != 222:
    raise ValueError(f"expected 222 P1/P3 rows, found {len(p1_p3_rows)}")
for row_path in p1_p3_rows:
    validate_point_row(json.loads(row_path.read_text()), row_path)
simulator_rows = load_rows(root / "p2_simulator")
if len(simulator_rows) != 32:
    raise ValueError(f"expected 32 P2 simulator rows, found {len(simulator_rows)}")
live_rows = sorted((root / "p2_live/p2").glob("*/*.json"))
if len(live_rows) != 2:
    raise ValueError(f"expected two P2 live rows, found {len(live_rows)}")
for row_path in live_rows:
    validate_live_point(json.loads(row_path.read_text()), row_path)
print("validated 222 P1/P3, 32 P2 simulator, and two P2 live rows")
PY

uv run --locked python p1_analysis.py --rows-dir "$P4_RAW_DIR/p1_p3" --output-dir results/p4-full-p1
uv run --locked python p2_analysis.py --results-dir "$P4_RAW_DIR/p2_simulator" --output results/p4-full-p2/summary.json
uv run --locked python p3_analysis.py --rows-dir "$P4_RAW_DIR/p1_p3" --output-dir results/p4-full-p3 \
  --l4-gpu-dollars-per-second 0.000222 --a10-gpu-dollars-per-second 0.000306 \
  --cpu-dollars-per-core-second 0.0000131 --memory-dollars-per-gib-second 0.00000222 \
  --observed-utc 2026-11-07T05:23:08Z
)
```

This reproduces 29 P1 groups from 172 rows, all 32 P2 simulator points and four policy plots, and 25 P3 comparisons from 50 A10-allocation rows. The archived original P1 summary has 28 groups from 170 rows because the two later BF16 RAG c4/600 s L4 rows were run for P3. The [P2 overhead archive](evidence/p4/full/p2/archives/p2-overhead.tar.gz) contains the local timing records, while the live archive carries the one-run-per-policy L4 evidence. The command uses historical P3 rates solely to reproduce the original analysis; it makes no current price claim. No GPU is needed for this offline pass.

## Local P2 simulator measurement rerun

With Docker Desktop running, the locked Python environment installed, and network access for the pinned prompt renderer and Production Stack reference, this runs the same four-policy, four-concurrency, two-repeat grid. Each command starts and stops its own local simulators. These are simulator measurements, not paid GPU serving. The new timing values and run IDs will differ from the archived records.

```sh
(
set -e
for policy in round_robin least_waiting prefix_affinity; do
  for concurrency in 1 2 4 8; do
    for repeat in 0 1; do
      uv run --locked python p2_benchmark.py --policy "$policy" --concurrency "$concurrency" \
        --repeat "$repeat" --request-count 128 --output-tokens 256 --results-dir results/p2-rerun
    done
  done
done
for concurrency in 1 2 4 8; do
  for repeat in 0 1; do
    uv run --locked python p2_reference.py --concurrency "$concurrency" --repeat "$repeat" \
      --request-count 128 --output-tokens 256 --results-dir results/p2-rerun
  done
done
uv run --locked python p2_analysis.py --results-dir results/p2-rerun \
  --output results/p2-rerun-analysis/summary.json
)
```

The archived localhost direct/proxy overhead headline uses the existing 128-pair runner, which starts its own simulator and warms the paired request path: `uv run --locked python p2_overhead.py --results-root results/p2-overhead-rerun`. Earlier overhead attempts in the archive used their recorded source identities; the current runner repeats the protocol, not those exact old binaries. The two archived diagnostic controls are inspection records, not policy curves; this repository has no dedicated CLI that regenerates their ad hoc direct/direct and CPU-stage protocols.

## Paid GPU measurement reruns

These commands create Modal GPU work. Before running them, inspect the live Modal dashboard for available credits, cash charges, workspace usage limit, spend limit, and region; check [current prices](https://modal.com/pricing) and the staged model/results Volumes. `uv run --locked modal billing summary --for 2026-11 --json` reads the recorded month but does not replace the live credit and spend-control check. Set `A10_RATE`, `CPU_RATE`, and `MEMORY_RATE` to currently verified USD-per-second rates; the P3 runner rejects a rate snapshot older than one day. The source pins the model revisions listed above. Do not substitute the historical P1 L4 cost estimate for the P3 rate snapshot. These are rerun instructions, not evidence that P4 repeated GPU work.

In a fresh Modal workspace, first stage the pinned P1/P3 snapshots on `llm-serving-p1-models`, then check the serving image. Each staging command and the image preflight uses a billed CPU container, so apply the same live credit and spend-control check before running them. An existing workspace can skip a format whose pinned snapshot is already staged. The full P1 matrix needs all three formats; the selected P3 pairs need BF16 and AWQ.

```sh
uv run --locked modal run modal_l4.py::stage_weights --model-format bf16
uv run --locked modal run modal_l4.py::stage_weights --model-format fp8
uv run --locked modal run modal_l4.py::stage_weights --model-format awq
uv run --locked modal run modal_l4.py::image_preflight
```

The original short matrices comprise 140 P1 L4 points and 40 P3 A10-allocation points. If a specific measurement question justifies this spend, run one chunk at a time. For P1, set `P1_START_INDEX` to 0, 20, 40, 60, 80, 100, or 120; for P3, set `P3_START_INDEX` to 0 or 20. Check completion and live billing before choosing the next index:

```sh
: "${P1_START_INDEX:?set to one of 0,20,40,60,80,100,120}"
uv run --locked modal run p1_sweep.py::baseline_sweep --matrix full --start-index "$P1_START_INDEX" --max-points 20
```

```sh
: "${A10_RATE:?set from current Modal pricing}" "${CPU_RATE:?set from current Modal pricing}" "${MEMORY_RATE:?set from current Modal pricing}"
: "${P3_START_INDEX:?set to 0 or 20}"
RATE_OBSERVED_UTC=$(date -u '+%Y-%m-%dT%H:%M:%SZ')
uv run --locked modal run p3_sweep.py::a10_sweep --matrix baseline --start-index "$P3_START_INDEX" --max-points 20 \
  --gpu-dollars-per-second "$A10_RATE" --cpu-dollars-per-core-second "$CPU_RATE" \
  --memory-dollars-per-gib-second "$MEMORY_RATE" --observed-utc "$RATE_OBSERVED_UTC"
```

The P1 archive also contains 16 longer L4 repeat pairs: 15 from the original P1 validation and the later BF16 RAG c4/600 s counterpart for P3. Set `P1_PAIR` to one case key below (for example, `P1_PAIR=bf16-rag-baseline-c4-600`), check live billing and rates, then run **one** pair. The case supplies `model_format workload setting concurrency measured_seconds` to the existing two-repeat entrypoint; use a new preflight before another pair.

```sh
(
set -e
: "${P1_PAIR:?set an archived P1 pair key before this block}"
case "$P1_PAIR" in
  bf16-chat-baseline-c8-300)         set -- bf16 chat baseline 8 300 ;;
  fp8-chat-baseline-c8-300)          set -- fp8 chat baseline 8 300 ;;
  awq-chat-baseline-c8-300)          set -- awq chat baseline 8 300 ;;
  bf16-chat_prefix-baseline-c8-300)  set -- bf16 chat_prefix baseline 8 300 ;;
  bf16-chat_prefix-prefix_cache_on-c8-300) set -- bf16 chat_prefix prefix_cache_on 8 300 ;;
  bf16-chat-ngram-c8-300)            set -- bf16 chat ngram 8 300 ;;
  bf16-chat-max_num_seqs_16-c8-300)  set -- bf16 chat max_num_seqs_16 8 300 ;;
  bf16-chat-max_num_seqs_16-c16-300) set -- bf16 chat max_num_seqs_16 16 300 ;;
  awq-rag-baseline-c4-300)           set -- awq rag baseline 4 300 ;;
  fp8-rag-baseline-c4-600)           set -- fp8 rag baseline 4 600 ;;
  bf16-chat-max_num_seqs_4-c4-600)  set -- bf16 chat max_num_seqs_4 4 600 ;;
  bf16-rag-baseline-c2-1200)         set -- bf16 rag baseline 2 1200 ;;
  bf16-rag-ngram-c2-1200)            set -- bf16 rag ngram 2 1200 ;;
  bf16-rag-max_num_seqs_4-c2-1200)  set -- bf16 rag max_num_seqs_4 2 1200 ;;
  bf16-rag-max_num_seqs_16-c2-1200) set -- bf16 rag max_num_seqs_16 2 1200 ;;
  bf16-rag-baseline-c4-600)          set -- bf16 rag baseline 4 600 ;;
  *) printf 'Unknown archived P1 pair: %s\n' "$P1_PAIR" >&2; exit 2 ;;
esac
uv run --locked modal run p1_validation.py::validation_pair \
  --model-format "$1" --workload "$2" --setting "$3" \
  --concurrency "$4" --measured-seconds "$5"
)
```

For the L4 side of the five selected P3 comparisons, use the one-pair P1 command map above with `P1_PAIR` set, one run at a time, to `bf16-rag-baseline-c4-600`, `awq-chat-baseline-c8-300`, `bf16-chat-baseline-c8-300`, `bf16-rag-baseline-c2-1200`, and `awq-rag-baseline-c4-300`. Each call runs repeats 0 and 1 sequentially.

The A10 allocation side is the ten-point selected matrix in `p3_sweep.py`:

```sh
: "${A10_RATE:?set from current Modal pricing}" "${CPU_RATE:?set from current Modal pricing}" "${MEMORY_RATE:?set from current Modal pricing}"
RATE_OBSERVED_UTC=$(date -u '+%Y-%m-%dT%H:%M:%SZ')
uv run --locked modal run p3_sweep.py::a10_sweep --matrix selected --start-index 0 --max-points 10 \
  --gpu-dollars-per-second "$A10_RATE" --cpu-dollars-per-core-second "$CPU_RATE" \
  --memory-dollars-per-gib-second "$MEMORY_RATE" --observed-utc "$RATE_OBSERVED_UTC"
```

The bounded P2 live pair requires the pinned Qwen3-1.7B snapshot on `llm-serving-p2-models` and the `llm-serving-p2-results` Volume. After the same live billing and L4 preflight, check the staged snapshot and image, then run a **new** two-replica fit smoke. If the model snapshot is absent, `uv run --locked modal run p2_modal.py::stage_weights` stages it in a billed CPU container before the smoke. Record the `run_id` returned by `smoke_l4` (also saved under `smoke/<run_id>/summary.json` on the results Volume):

```sh
uv run --locked modal volume ls llm-serving-p2-models
uv run --locked modal run p2_modal.py::image_preflight
uv run --locked modal run p2_modal.py::smoke_l4
```

Copy that `run_id` into `SMOKE_RUN_ID` and use the same fit marker for the two policies. Each timed call measures one 128-request concurrency-2 run; the archived pair has one run per policy. Run each command separately, checking live billing between calls. The runner checks the smoke's current-source binding. The overhead call reproduces the separate 128-pair L4 direct/proxy protocol; the second overhead repeat was never completed in the original study.

```sh
: "${SMOKE_RUN_ID:?set to the run_id returned by the fresh P2 smoke}"
uv run --locked modal run p2_modal.py::timed_l4 --policy round_robin --smoke-run-id "$SMOKE_RUN_ID"
```

```sh
: "${SMOKE_RUN_ID:?set to the run_id returned by the fresh P2 smoke}"
uv run --locked modal run p2_modal.py::timed_l4 --policy prefix_affinity --smoke-run-id "$SMOKE_RUN_ID"
```

```sh
: "${SMOKE_RUN_ID:?set to the run_id returned by the fresh P2 smoke}"
uv run --locked modal run p2_modal.py::overhead_l4 --smoke-run-id "$SMOKE_RUN_ID"
```

`p3_analysis.py` without `--rows-dir` reads the authenticated Modal results Volume. On the original `llm-serving-p1-results-v2` Volume, a completed point with the same identity is validated and resumed rather than measured again. A genuinely new measurement needs a fresh configured results identity; the listed runner CLIs have no output-identity override. No paid rerun was needed for the P4 audit.

## Verification

Run the full local gate after building the pinned Docker image:

```sh
scripts/local_ci.sh
```

The gate checks the lockfile, fast unit/regression tests, pylint, then a Docker end-to-end test that checks chat/RAG artifacts, plots, resume, and cleanup. Docker Desktop must be running. The simulator figures are not GPU serving results.
