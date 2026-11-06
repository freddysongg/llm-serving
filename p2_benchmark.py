"""Measure one fixed shared-prefix request set through a local P2 router."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import signal
import socket
import subprocess
import sys
import time
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import AsyncIterator, Callable
from urllib.error import URLError
from uuid import uuid4

import uvicorn
from transformers import AutoTokenizer

from harness import (
    ITL_SLO_SECONDS, TTFT_SLO_SECONDS, configuration_hash, metric_sample,
    parse_guidellm_report, read_metrics_snapshot, slo_goodput,
)
from p2_guidellm import GUIDELLM_VERSION
from p2_router import Policy, RouterConfig, RouterState, create_app
from p2_simulator import (
    MODEL_NAME, MODEL_REVISION, RENDER_CHAT_TEMPLATE_KWARGS, RENDER_IMAGE,
    SIMULATOR_IMAGE,
    SIMULATOR_LATENCY_FLAGS, run_p2_simulators,
)

PREFIX_FAMILY_LABELS = tuple(range(64))
PREFIX_FAMILIES = len(PREFIX_FAMILY_LABELS)
TRACE_WAVE_SIZE = 16
TRACE_SHUFFLE_SEED = 42
SYSTEM_PHRASE_REPETITIONS = 9


def trace_family_order() -> tuple[int, ...]:
    """Visit each wave in order, then revisit it in a seeded shuffled order."""
    randomizer = random.Random(TRACE_SHUFFLE_SEED)
    ordered = []
    for wave_start in range(0, PREFIX_FAMILIES, TRACE_WAVE_SIZE):
        families = list(range(wave_start, wave_start + TRACE_WAVE_SIZE))
        shuffled = families.copy()
        randomizer.shuffle(shuffled)
        ordered.extend(families + shuffled)
    return tuple(ordered)


FAMILY_ORDER = trace_family_order()
PREFIX_TOKENS = 128
EXPECTED_PROMPT_TOKENS = 509
MAX_INFLIGHT_GAP = 1
MIN_P95_SAMPLES = 100
SCRAPE_INTERVAL_SECONDS = 1.0
COUNTERS = ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total")
GAUGES = ("vllm:num_requests_waiting", "vllm:num_requests_running")
GUIDELLM_WRAPPER = Path(__file__).resolve().with_name("p2_guidellm.py")
SOURCE_ROOT = Path(__file__).resolve().parent
SHARED_SOURCE_FILES = (
    "p2_benchmark.py", "p2_simulator.py", "harness.py", "uv.lock", "p2_guidellm.py",
)
RAW_FILES = (
    "configuration.json", "requests.jsonl", "guidellm.json", "guidellm.log",
    "decisions.jsonl", "metrics.errors.jsonl",
    "backend-0.before.prom", "backend-0.after.prom",
    "backend-0.metrics.jsonl", "backend-1.before.prom",
    "backend-1.after.prom", "backend-1.metrics.jsonl",
)


@dataclass(frozen=True)
class PointOptions:
    """Hold the few values that change one local P2 point."""

    policy: Policy
    concurrency: int
    repeat: int
    request_count: int = 128
    output_tokens: int = 256
    timeout_seconds: int = 1800

    def __post_init__(self) -> None:
        if self.policy not in ("round_robin", "least_waiting", "prefix_affinity"):
            raise ValueError("unknown P2 policy")
        for name in ("concurrency", "request_count", "output_tokens", "timeout_seconds"):
            number = getattr(self, name)
            if isinstance(number, bool) or not isinstance(number, int) or number < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (isinstance(self.repeat, bool) or not isinstance(self.repeat, int)
                or self.repeat < 0):
            raise ValueError("repeat must be a nonnegative integer")

def requests_jsonl(options: PointOptions) -> bytes:
    """Give every policy the same finite set of distinct chat requests."""
    rows = []
    for request_index in range(options.request_count):
        family = PREFIX_FAMILY_LABELS[FAMILY_ORDER[request_index % len(FAMILY_ORDER)]]
        shared_prefix = (f"Document family {family:02d}: shared evidence for "
                         "routing and caching. " * SYSTEM_PHRASE_REPETITIONS)
        rows.append(json.dumps({
            "messages": [
                {"role": "system", "content": shared_prefix},
                {"role": "user", "content": (
                    f"Case {request_index:06d}: "
                    + "Analyze the evidence and summarize the distinct observations "
                    "in one concise response. " * 26
                )},
            ],
            "output_tokens_count": options.output_tokens,
        }, separators=(",", ":"), sort_keys=True))
    return ("\n".join(rows) + "\n").encode("utf-8")


def load_tokenizer():
    """Load only the pinned public tokenizer; no model weights are needed."""
    return AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)


def source_sha256(filename: str) -> str:
    """Bind one local source file to a point's immutable configuration."""
    return hashlib.sha256((SOURCE_ROOT / filename).read_bytes()).hexdigest()


def shared_source_sha256() -> dict[str, str]:
    """Track the shared workload, simulator, parser, lock, and load wrapper."""
    return {filename: source_sha256(filename) for filename in SHARED_SOURCE_FILES}


def token_ids(tokenizer, messages: list[dict[str, str]]) -> list[int]:
    """Match Qwen3's non-thinking chat rendering used by the backends."""
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=True,
        add_generation_prompt=True, enable_thinking=False,
    )["input_ids"]
    if not isinstance(encoded, list) or any(not isinstance(token, int) for token in encoded):
        raise ValueError("tokenizer did not return token IDs")
    return encoded


def verify_prefix_families(encoded_requests: bytes, tokenizer
                           ) -> tuple[list[int], list[int]]:
    """Prove distinct stable affinity keys and the fixed tokenized input shape."""
    family_prefixes: dict[int, tuple[int, ...]] = {}
    family_messages: dict[int, list[dict[str, str]]] = {}
    input_token_lengths = []
    for request_index, line in enumerate(encoded_requests.splitlines()):
        messages = json.loads(line)["messages"]
        tokens = token_ids(tokenizer, messages)
        input_token_lengths.append(len(tokens))
        prefix = tuple(tokens[:PREFIX_TOKENS])
        if len(prefix) != PREFIX_TOKENS:
            raise ValueError("shared prefix is shorter than the affinity key")
        family = FAMILY_ORDER[request_index % len(FAMILY_ORDER)]
        family_messages.setdefault(family, messages)
        previous = family_prefixes.setdefault(family, prefix)
        if prefix != previous:
            raise ValueError("a prefix family has unstable first-K token IDs")
    if len(set(family_prefixes.values())) != len(family_prefixes):
        raise ValueError("prefix families share an affinity key")
    if not all(length == EXPECTED_PROMPT_TOKENS for length in input_token_lengths):
        raise ValueError("request set lacks 509-token input shape")

    async def select_unloaded_buckets() -> list[int]:
        """Ask the actual router policy while releasing each assignment."""
        router = RouterState(RouterConfig(
            ("http://127.0.0.1:1", "http://127.0.0.1:2"),
            "prefix_affinity", PREFIX_TOKENS, MAX_INFLIGHT_GAP,
        ), lambda messages: token_ids(tokenizer, messages))
        buckets = []
        for messages in family_messages.values():
            chosen = await router.choose_backend(messages)
            buckets.append(chosen)
            await router.release_backend(chosen)
        return buckets

    bucket_indices = asyncio.run(select_unloaded_buckets())
    return bucket_indices, input_token_lengths


def point_configuration(options: PointOptions, request_sha256: str,
                        simulator_image_id: str,
                        prefix_family_buckets: list[int],
                        input_token_lengths: list[int]) -> dict[str, object]:
    """Give a changed workload or runtime a distinct immutable point key."""
    return {
        **asdict(options),
        "model": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "tokenizer_revision": MODEL_REVISION,
        "transformers_version": metadata.version("transformers"),
        "guidellm_version": metadata.version("guidellm"),
        "guidellm_wrapper_target_version": GUIDELLM_VERSION,
        "guidellm_wrapper_sha256": hashlib.sha256(
            GUIDELLM_WRAPPER.read_bytes()
        ).hexdigest(),
        "shared_source_sha256": shared_source_sha256(),
        "router_source_sha256": source_sha256("p2_router.py"),
        "uvicorn_version": metadata.version("uvicorn"),
        "simulator_image": SIMULATOR_IMAGE,
        "simulator_image_id": simulator_image_id,
        "simulator_flags": list(SIMULATOR_LATENCY_FLAGS),
        "render_image": RENDER_IMAGE,
        "render_chat_template_kwargs": json.loads(RENDER_CHAT_TEMPLATE_KWARGS),
        "expected_prompt_tokens": EXPECTED_PROMPT_TOKENS,
        "request_sha256": request_sha256,
        "prefix_family_count": PREFIX_FAMILIES,
        "prefix_family_labels": list(PREFIX_FAMILY_LABELS),
        "prefix_family_order": list(FAMILY_ORDER),
        "trace_wave_size": TRACE_WAVE_SIZE,
        "trace_shuffle_seed": TRACE_SHUFFLE_SEED,
        "system_phrase_repetitions": SYSTEM_PHRASE_REPETITIONS,
        "prefix_family_buckets": prefix_family_buckets,
        "input_token_lengths": input_token_lengths,
        "prefix_token_count": PREFIX_TOKENS,
        "max_inflight_gap": MAX_INFLIGHT_GAP,
        "metrics_interval_seconds": SCRAPE_INTERVAL_SECONDS,
        "ttft_slo_seconds": TTFT_SLO_SECONDS,
        "itl_slo_seconds": ITL_SLO_SECONDS,
        "p95_min_samples": MIN_P95_SAMPLES,
        "load_model": "closed_loop_fixed_requests",
        "raw_schema": 8,
    }


def point_path(results_root: Path, configuration: dict[str, object]) -> Path:
    """Place P2 rows outside the existing P0 and P1 result namespaces."""
    point_name = (f"{configuration['policy']}-c{configuration['concurrency']}"
                  f"-r{configuration['repeat']}")
    return results_root / "p2" / configuration_hash(configuration) / f"{point_name}.json"


def artifact_hashes(raw_directory: Path) -> dict[str, str]:
    """Bind every raw capture to the completion marker."""
    return {
        name: hashlib.sha256((raw_directory / name).read_bytes()).hexdigest()
        for name in RAW_FILES
    }


def backend_metric_bracket(raw_directory: Path) -> dict[str, list[str]]:
    """Read both saved before/after snapshots for summary validation."""
    return {phase: [
        (raw_directory / f"backend-{index}.{phase}.prom").read_text(encoding="utf-8")
        for index in range(2)
    ] for phase in ("before", "after")}


def counter_deltas(before: str, after: str, selected_requests: int) -> dict[str, float]:
    """Treat absent initial simulator counters as zero after checking activity."""
    deltas = {}
    for name in COUNTERS:
        start = metric_sample(before, name) or 0
        end = metric_sample(after, name)
        if selected_requests and end is None:
            raise ValueError(f"selected backend lacks counter: {name}")
        if (end or 0) < start:
            raise ValueError(f"backend counter decreased: {name}")
        deltas[name] = (end or 0) - start
    if selected_requests and deltas["vllm:prefix_cache_queries_total"] <= 0:
        raise ValueError("selected backend has zero cache queries")
    if deltas["vllm:prefix_cache_hits_total"] > deltas[
        "vllm:prefix_cache_queries_total"
    ]:
        raise ValueError("backend cache hits exceed queries")
    return deltas


def validate_backend_evidence(row: dict[str, object], raw_directory: Path,
                              decisions: list[dict[str, object]]) -> None:
    """Recompute each backend's bracketed cache deltas."""
    report = json.loads((raw_directory / "guidellm.json").read_text(encoding="utf-8"))
    scheduler = report["benchmarks"][0]["scheduler_metrics"]
    measure_start = scheduler["measure_start_time"]
    measure_end = scheduler["measure_end_time"]
    if (any(not isinstance(stamp, (int, float)) or isinstance(stamp, bool)
            or not math.isfinite(stamp) for stamp in (measure_start, measure_end))
            or not row["profile_started_unix"] <= measure_start < measure_end <= row[
                "profile_ended_unix"
            ]):
        raise ValueError("P2 invalid GuideLLM measured window")
    bracket = {"before": [], "after": []}
    for index in range(2):
        before = (raw_directory / f"backend-{index}.before.prom").read_text(
            encoding="utf-8"
        )
        after = (raw_directory / f"backend-{index}.after.prom").read_text(
            encoding="utf-8"
        )
        captures = [json.loads(line) for line in (
            raw_directory / f"backend-{index}.metrics.jsonl"
        ).read_text(encoding="utf-8").splitlines()]
        if len(captures) < 2 or captures[0]["prometheus"] != before or captures[-1][
            "prometheus"
        ] != after:
            raise ValueError("P2 backend metrics bracket mismatch")
        if len(captures) < 3:
            raise ValueError("P2 missing in-profile metrics sample")
        timestamps = [capture["unix_time_seconds"] for capture in captures]
        if (any(not isinstance(stamp, (int, float)) or isinstance(stamp, bool)
                for stamp in timestamps)
                or timestamps != sorted(set(timestamps))
                or timestamps[0] > row["profile_started_unix"]
                or timestamps[-1] < row["profile_ended_unix"]
                or not any(row["profile_started_unix"] <= stamp <= row[
                    "profile_ended_unix"
                ] for stamp in timestamps[1:-1])):
            raise ValueError("P2 missing in-profile metrics sample")
        if not any(measure_start <= stamp <= measure_end for stamp in timestamps[1:-1]):
            raise ValueError("P2 missing in-measure metrics sample")
        bracket["before"].append(before)
        bracket["after"].append(after)
    if row.get("backend_metrics") != summarize_backends(raw_directory, bracket, decisions):
        raise ValueError("P2 backend metrics summary mismatch")
    failures = (raw_directory / "metrics.errors.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()
    if len(failures) != row.get("metrics_scrape_failures"):
        raise ValueError("P2 metrics failure count mismatch")


def request_signature(messages: list[dict[str, str]], output_tokens: int) -> str:
    """Compare exact offered prompts without relying on GuideLLM UUIDs."""
    canonical = json.dumps([messages, output_tokens], sort_keys=True,
                           separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def decision_matches_report(decision: dict[str, object], report_status: str) -> bool:
    """Keep HTTP and stream outcomes aligned with GuideLLM's terminal status."""
    outcome = decision["outcome"]
    status_code = decision["status_code"]
    is_http_code = isinstance(status_code, int) and not isinstance(status_code, bool)
    is_ok = is_http_code and 200 <= status_code < 300
    expected = {
        "completed": ("successful", is_ok),
        "backend_error": ("errored", is_http_code and status_code >= 400),
        "transport_error": ("errored", status_code is None),
        "stream_error": ("errored", is_ok),
        "incomplete": ("incomplete", is_ok),
        "cancelled": ("incomplete", status_code is None),
    }.get(outcome)
    return expected is not None and report_status == expected[0] and expected[1]


def validate_decisions(raw_directory: Path, configuration: dict[str, object],
                       reported_statuses: dict[str, str]) -> list[dict[str, object]]:
    """Join each router assignment to one reported request and outcome."""
    decisions = [json.loads(line) for line in (raw_directory / "decisions.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()]
    if len(decisions) != configuration["request_count"] or len({
        decision["request_id"] for decision in decisions
    }) != len(decisions):
        raise ValueError("P2 decision count or request IDs mismatch")
    if any(decision["backend_index"] not in (0, 1) for decision in decisions):
        raise ValueError("P2 decision selected unknown backend")
    if any(decision["policy"] != configuration["policy"] for decision in decisions):
        raise ValueError("P2 decision policy mismatch")
    signatures = [decision["request_signature_sha256"] for decision in decisions]
    if (len(set(signatures)) != len(decisions)
            or set(signatures) != set(reported_statuses)):
        raise ValueError("P2 decision request signature mismatch")
    if any(not decision_matches_report(
        decision, reported_statuses[decision["request_signature_sha256"]]
    ) for decision in decisions):
        raise ValueError("P2 decision outcome/status mismatch")
    return decisions


def validate_request_count(report: dict[str, object], expected_count: int) -> None:
    """Keep offered and processed requests distinct from windowed metrics."""
    benchmark = report["benchmarks"][0]
    scheduled = benchmark["scheduler_metrics"]["requests_made"]
    state = benchmark["scheduler_state"]
    measured = benchmark["metrics"]["request_totals"]
    statuses = ("successful", "errored", "incomplete")
    if (scheduled["total"] != expected_count
            or state["created_requests"] != expected_count
            or state["processed_requests"] != expected_count
            or sum(scheduled[status] for status in statuses) != expected_count
            or any(len(benchmark["requests"][status]) != scheduled[status]
                   for status in statuses)):
        raise ValueError("P2 offered request count mismatch")
    if (measured["total"] > expected_count
            or sum(measured[status] for status in statuses) != measured["total"]
            or any(measured[status] > scheduled[status] for status in statuses)):
        raise ValueError("P2 measured request count mismatch")


def validate_guidellm_report(row: dict[str, object], raw_directory: Path,
                            configuration: dict[str, object]) -> dict[str, str]:
    """Tie GuideLLM metrics and request bodies to the offered workload."""
    report = json.loads((raw_directory / "guidellm.json").read_text(encoding="utf-8"))
    parsed = parse_guidellm_report(report)
    if any(row.get(name) != parsed_value for name, parsed_value in parsed.items()):
        raise ValueError("P2 GuideLLM summary mismatch")
    validate_request_count(report, configuration["request_count"])
    if (row.get("offered_requests") != configuration["request_count"]
            or row.get("measured_requests") != row.get("total_requests")
            or row.get("total_requests") != report["benchmarks"][0]["metrics"][
                "request_totals"
            ]["total"]):
        raise ValueError("P2 offered/measured row count mismatch")
    expected_requests = Counter(
        request_signature(request["messages"], request["output_tokens_count"])
        for request in (json.loads(line) for line in (raw_directory / "requests.jsonl")
                        .read_text(encoding="utf-8").splitlines())
    )
    reported_requests = Counter()
    reported_statuses = {}
    for status in ("successful", "errored", "incomplete"):
        for request in report["benchmarks"][0]["requests"][status]:
            arguments = json.loads(request["request_args"])
            body = arguments["body"]
            if not arguments["stream"] or body["model"] != MODEL_NAME:
                raise ValueError("P2 GuideLLM request configuration mismatch")
            if (not isinstance(request.get("prompt_tokens"), int)
                    or isinstance(request["prompt_tokens"], bool)
                    or request["prompt_tokens"] != EXPECTED_PROMPT_TOKENS):
                raise ValueError("P2 backend prompt token count mismatch")
            signature = request_signature(body["messages"], body["max_completion_tokens"])
            reported_requests[signature] += 1
            reported_statuses[signature] = status
    if (reported_requests != expected_requests
            or any(count != 1 for count in reported_requests.values())):
        raise ValueError("P2 GuideLLM offered request set mismatch")
    is_sufficient = min(
        parsed["successful_requests"], parsed["ttft_sample_count"],
        parsed["itl_sample_count"],
    ) >= MIN_P95_SAMPLES
    goodput = slo_goodput([parsed]) if is_sufficient else None
    if (row.get("p95_evidence") != ("sufficient" if is_sufficient else "provisional")
            or row.get("goodput_tokens_per_second") != goodput
            or row.get("slo_qualified") != (goodput > 0 if is_sufficient else None)):
        raise ValueError("P2 SLO summary mismatch")
    return reported_statuses


def validate_report_evidence(row: dict[str, object], raw_directory: Path,
                             configuration: dict[str, object]) -> list[dict[str, object]]:
    """Join each custom router decision to the validated GuideLLM request."""
    statuses = validate_guidellm_report(row, raw_directory, configuration)
    return validate_decisions(raw_directory, configuration, statuses)


def validate_point(row: dict[str, object], row_path: Path) -> None:
    """Reject a saved row whose identity or raw captures have changed."""
    configuration = row.get("configuration")
    if not isinstance(configuration, dict) or point_path(
        row_path.parents[2], configuration
    ) != row_path or row.get("config_hash") != configuration_hash(configuration):
        raise ValueError("P2 row identity mismatch")
    relative = row.get("raw_directory")
    if not isinstance(relative, str):
        raise ValueError("P2 raw directory missing")
    raw_directory = (row_path.parent / relative).resolve()
    if not raw_directory.is_relative_to((row_path.parent / "raw").resolve()):
        raise ValueError("P2 raw directory escapes point")
    try:
        if row.get("raw_sha256") != artifact_hashes(raw_directory):
            raise ValueError("P2 raw artifact digest mismatch")
        if json.loads((raw_directory / "configuration.json").read_text(
            encoding="utf-8"
        )) != configuration:
            raise ValueError("P2 raw configuration mismatch")
        if hashlib.sha256((raw_directory / "requests.jsonl").read_bytes()).hexdigest(
        ) != configuration["request_sha256"]:
            raise ValueError("P2 request set mismatch")
        decisions = validate_report_evidence(row, raw_directory, configuration)
        validate_backend_evidence(row, raw_directory, decisions)
    except (OSError, KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("P2 raw evidence incomplete or corrupt") from error


def existing_point(row_path: Path) -> dict[str, object] | None:
    """A corrupt row blocks rerun instead of risking changed evidence."""
    if not row_path.exists():
        return None
    try:
        with row_path.open(encoding="utf-8") as completion:
            row = json.load(completion)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("corrupt P2 completion row") from error
    if not isinstance(row, dict):
        raise ValueError("P2 completion row is not an object")
    validate_point(row, row_path)
    return row


def publish_point(row: dict[str, object], row_path: Path,
                  validate: Callable[[dict[str, object], Path], None] = validate_point
                  ) -> None:
    """Publish only a verified row, atomically and without replacing prior work."""
    validate(row, row_path)
    row_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = row_path.with_name(f".{row_path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as row_file:
            row_file.write(json.dumps(row, indent=2, sort_keys=True, allow_nan=False)
                           + "\n")
            row_file.flush()
            os.fsync(row_file.fileno())
        os.link(temporary, row_path)
    finally:
        temporary.unlink(missing_ok=True)


def guidellm_command(router_url: str, options: PointOptions,
                     raw_directory: Path) -> list[str]:
    """Send the exact saved JSONL rows once at fixed offered concurrency."""
    return [
        sys.executable, str(GUIDELLM_WRAPPER), "run",
        "--backend", (
            f"kind=openai_http,target={router_url},model={MODEL_NAME},"
            "stream=true,validate_backend=false"
        ),
        "--tokenizer", json.dumps({
            "kind": "huggingface_auto", "model": MODEL_NAME,
            "load_kwargs": {"revision": MODEL_REVISION},
        }, separators=(",", ":")),
        "--profile", f"kind=concurrent,streams={options.concurrency},warmup=0",
        "--constraint", f"kind=max_requests,count={options.request_count}",
        "--data", f"kind=json_file,path={raw_directory / 'requests.jsonl'}",
        "--seed", "kind=static,value=42",
        "--metrics", "kind=generative",
        "--output", f"kind=json,path={raw_directory / 'guidellm.json'}",
        "--disable-console-interactive",
    ]


@asynccontextmanager
async def serve_router(application) -> AsyncIterator[str]:
    """Bind one ephemeral loopback listener and stop it after the point."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    listener.setblocking(False)
    server = uvicorn.Server(uvicorn.Config(
        application, host="127.0.0.1", port=0, log_level="error", access_log=False,
    ))
    server_task = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        deadline = time.monotonic() + 20
        while not server.started:
            if server_task.done():
                await server_task
                raise RuntimeError("P2 router exited before it became ready")
            if time.monotonic() >= deadline:
                raise TimeoutError("P2 router did not start")
            await asyncio.sleep(0.05)
        yield f"http://127.0.0.1:{listener.getsockname()[1]}"
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(server_task, timeout=15)
        finally:
            listener.close()


async def save_backend_metrics(
    backend_urls: tuple[str, str], raw_directory: Path, router,
    phase: str | None = None,
) -> list[str]:
    """Preserve raw scrapes and refresh least-waiting's observed queue depth."""
    snapshots = []
    for index, backend_url in enumerate(backend_urls):
        snapshot = await asyncio.to_thread(read_metrics_snapshot, backend_url)
        timestamp = time.time()
        waiting = metric_sample(snapshot, GAUGES[0])
        if waiting is None or waiting < 0 or not waiting.is_integer():
            raise ValueError(f"backend {index} lacks a valid waiting gauge")
        await router.update_waiting(index, int(waiting))
        with (raw_directory / f"backend-{index}.metrics.jsonl").open(
            "a", encoding="utf-8"
        ) as capture:
            capture.write(json.dumps({
                "unix_time_seconds": timestamp, "prometheus": snapshot,
            }, separators=(",", ":")) + "\n")
        if phase is not None:
            (raw_directory / f"backend-{index}.{phase}.prom").write_text(
                snapshot, encoding="utf-8"
            )
        snapshots.append(snapshot)
    return snapshots


async def sample_backends(backend_urls: tuple[str, str], raw_directory: Path,
                          router, stop: asyncio.Event) -> int:
    """Count transient scrape failures rather than silently freezing load data."""
    failures = 0
    while not stop.is_set():
        try:
            await save_backend_metrics(backend_urls, raw_directory, router)
        except (URLError, TimeoutError, ConnectionError) as error:
            failures += 1
            with (raw_directory / "metrics.errors.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps({
                    "unix_time_seconds": time.time(), "error": type(error).__name__,
                }, separators=(",", ":")) + "\n")
        try:
            await asyncio.wait_for(stop.wait(), timeout=SCRAPE_INTERVAL_SECONDS)
        except TimeoutError:
            continue
    return failures


async def run_guidellm(command: list[str], log_path: Path,
                       timeout_seconds: int) -> None:
    """Bound and reap the only load-generator process started for this point."""
    with log_path.open("wb") as log_file:
        process = await asyncio.create_subprocess_exec(
            *command, stdout=log_file, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            await asyncio.wait_for(process.wait(), timeout=timeout_seconds)
            if process.returncode != 0:
                raise subprocess.CalledProcessError(process.returncode, command)
        finally:
            await stop_process_group(process)


async def stop_process_group(process: asyncio.subprocess.Process) -> None:
    """Reap a subprocess group created for one local measurement."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    if process.returncode is None:
        try:
            await asyncio.wait_for(process.wait(), timeout=10)
        except TimeoutError:
            pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if process.returncode is None:
        await asyncio.wait_for(process.wait(), timeout=5)


async def measure_backend_profile(
    backend_urls: tuple[str, str], router_url: str, options: PointOptions,
    raw_directory: Path, router,
) -> dict[str, object]:
    """Bracket one finite load profile with direct backend metrics."""
    capture = {"before": await save_backend_metrics(
        backend_urls, raw_directory, router, "before"
    )}
    stop = asyncio.Event()
    sampler = asyncio.create_task(sample_backends(
        backend_urls, raw_directory, router, stop,
    ))
    capture["profile_started_unix"] = time.time()
    try:
        await run_guidellm(
            guidellm_command(router_url, options, raw_directory),
            raw_directory / "guidellm.log", options.timeout_seconds,
        )
    finally:
        stop.set()
        capture["metrics_scrape_failures"] = await sampler
    capture["profile_ended_unix"] = time.time()
    capture["after"] = await save_backend_metrics(
        backend_urls, raw_directory, router, "after"
    )
    return capture


async def capture_point(
    backend_urls: tuple[str, str], options: PointOptions, raw_directory: Path,
    tokenizer,
) -> dict[str, object]:
    """Run one router profile with bracketed per-backend evidence."""
    with (raw_directory / "decisions.jsonl").open("w", encoding="utf-8") as decision_log:
        def record_decision(decision: dict[str, str | int | float | None]) -> None:
            decision_log.write(json.dumps(decision, separators=(",", ":")) + "\n")
            decision_log.flush()

        application = create_app(
            RouterConfig(backend_urls, options.policy, PREFIX_TOKENS, MAX_INFLIGHT_GAP),
            lambda messages: token_ids(tokenizer, messages),
            record_decision=record_decision,
        )
        async with serve_router(application) as router_url:
            capture = await measure_backend_profile(
                backend_urls, router_url, options, raw_directory,
                application.state.router,
            )
    return capture


def summarize_backends(raw_directory: Path, capture: dict[str, object],
                       decisions: list[dict[str, object]]) -> list[dict[str, object]]:
    """Keep cache deltas and observed queues separate for each replica."""
    selected = Counter(decision["backend_index"] for decision in decisions)
    summaries = []
    for index in range(2):
        samples = [json.loads(line)["prometheus"] for line in (
            raw_directory / f"backend-{index}.metrics.jsonl"
        ).read_text(encoding="utf-8").splitlines()]
        summaries.append({
            "selected_requests": selected[index],
            "counter_deltas": counter_deltas(
                capture["before"][index], capture["after"][index], selected[index]
            ),
            "peak_waiting_requests": max(
                (metric_sample(snapshot, GAUGES[0]) or 0) for snapshot in samples
            ),
            "peak_running_requests": max(
                (metric_sample(snapshot, GAUGES[1]) or 0) for snapshot in samples
            ),
            "metrics_sample_count": len(samples),
        })
    return summaries


def base_point_row(configuration: dict[str, object], row_path: Path,
                   raw_directory: Path, capture: dict[str, object]) -> dict[str, object]:
    """Withhold qualified goodput until the P1-sized tail sample gate passes."""
    report = json.loads((raw_directory / "guidellm.json").read_text(encoding="utf-8"))
    parsed = parse_guidellm_report(report)
    is_sufficient = min(
        parsed["successful_requests"], parsed["ttft_sample_count"],
        parsed["itl_sample_count"],
    ) >= MIN_P95_SAMPLES
    goodput = slo_goodput([parsed]) if is_sufficient else None
    return {
        "configuration": configuration,
        "config_hash": configuration_hash(configuration),
        "point_name": row_path.stem,
        "raw_directory": str(raw_directory.relative_to(row_path.parent)),
        "raw_sha256": capture["raw_sha256"],
        "backend_metrics": capture["backend_metrics"],
        "offered_requests": configuration["request_count"],
        "measured_requests": report["benchmarks"][0]["metrics"][
            "request_totals"
        ]["total"],
        "total_requests": report["benchmarks"][0]["metrics"]["request_totals"]["total"],
        "p95_evidence": "sufficient" if is_sufficient else "provisional",
        "goodput_tokens_per_second": goodput,
        "slo_qualified": goodput > 0 if is_sufficient else None,
        "actual_modal_cost_dollars": None,
        "profile_started_unix": capture["profile_started_unix"],
        "profile_ended_unix": capture["profile_ended_unix"],
        "metrics_scrape_failures": capture["metrics_scrape_failures"],
        **parsed,
    }


def build_point_row(configuration: dict[str, object], row_path: Path,
                    raw_directory: Path, capture: dict[str, object]) -> dict[str, object]:
    """Attach custom router decisions to the shared point summary."""
    decisions = [json.loads(line) for line in (raw_directory / "decisions.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()]
    return base_point_row(configuration, row_path, raw_directory, {
        **capture,
        "raw_sha256": artifact_hashes(raw_directory),
        "backend_metrics": summarize_backends(raw_directory, capture, decisions),
    })


def create_raw_directory(row_path: Path, configuration: dict[str, object],
                         encoded_requests: bytes) -> Path:
    """Save the immutable identity and offered requests for one new attempt."""
    attempt_id = f"{int(time.time())}-{uuid4().hex}"
    raw_directory = row_path.parent / "raw" / f"{row_path.stem}-{attempt_id}"
    raw_directory.mkdir(parents=True, exist_ok=False)
    (raw_directory / "configuration.json").write_text(
        json.dumps(configuration, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (raw_directory / "requests.jsonl").write_bytes(encoded_requests)
    (raw_directory / "metrics.errors.jsonl").touch()
    return raw_directory


def run_point(options: PointOptions, results_root: Path) -> dict[str, object]:
    """Resume a valid point or produce one new local simulator observation."""
    encoded_requests = requests_jsonl(options)
    tokenizer = load_tokenizer()
    prefix_family_buckets, input_token_lengths = verify_prefix_families(
        encoded_requests, tokenizer
    )
    image_id = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", SIMULATOR_IMAGE],
        check=True, capture_output=True, text=True, timeout=30,
    ).stdout.strip()
    configuration = point_configuration(
        options, hashlib.sha256(encoded_requests).hexdigest(), image_id,
        prefix_family_buckets, input_token_lengths,
    )
    row_path = point_path(results_root, configuration)
    previous = existing_point(row_path)
    if previous is not None:
        return previous
    raw_directory = create_raw_directory(row_path, configuration, encoded_requests)
    with run_p2_simulators() as backend_urls:
        capture = asyncio.run(capture_point(backend_urls, options, raw_directory, tokenizer))
    row = build_point_row(configuration, row_path, raw_directory, capture)
    publish_point(row, row_path)
    return row


def add_load_arguments(parser: argparse.ArgumentParser) -> None:
    """Give all local router arms the same finite load controls."""
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--request-count", type=int, default=128)
    parser.add_argument("--output-tokens", type=int, default=256)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))


def print_point_summary(row: dict[str, object]) -> None:
    """Print the compact completion identity for one local point."""
    print(json.dumps({
        "point": row["point_name"], "p95_evidence": row["p95_evidence"],
        "output_tokens_per_second": row["output_tokens_per_second"],
    }, sort_keys=True))


def main() -> None:
    """Run one independently resumable P2 simulator point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("round_robin", "least_waiting",
                                             "prefix_affinity"), required=True)
    add_load_arguments(parser)
    arguments = parser.parse_args()
    options = PointOptions(
        arguments.policy, arguments.concurrency, arguments.repeat,
        arguments.request_count, arguments.output_tokens, arguments.timeout_seconds,
    )
    row = run_point(options, arguments.results_dir)
    print_point_summary(row)


if __name__ == "__main__":
    main()
