"""Bounded two-replica Qwen3-1.7B fit smoke on one Modal L4."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from http.client import HTTPConnection
from importlib import metadata
from pathlib import Path
from threading import Event, Thread
from typing import TYPE_CHECKING, Iterator
from urllib.error import URLError
from urllib.request import urlopen
from uuid import uuid4

import modal

from p1_gpu import collect_gpu_sample, summarize_gpu_samples

if TYPE_CHECKING:
    from p2_benchmark import PointOptions

MODEL_NAME = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
VLLM_VERSION = "0.21.0"
TRANSFORMERS_VERSION = "5.8.1"
HUB_VERSION = "2.4.0"
GUIDELLM_VERSION = "0.8.1"
FASTAPI_VERSION = "0.162.0"
HTTPX_VERSION = "0.28.1"
UVICORN_VERSION = "0.54.0"
GPU_NAME = "L4"
CUDA_BASE_IMAGE = "nvidia/cuda:12.9.0-devel-ubuntu22.04"
GPU_MEMORY_UTILIZATION = 0.45
PORTS = (8000, 8001)
STARTUP_TIMEOUT_SECONDS = 600
STREAM_WALL_SECONDS = 45
HTTP_READ_SECONDS = 10
METRICS_READ_SECONDS = 10
SERVER_TERM_SECONDS = 10
SERVER_KILL_SECONDS = 5
SAMPLE_JOIN_SECONDS = 5
EVIDENCE_RESERVE_SECONDS = 30
SMOKE_TIMEOUT_SECONDS = 840
TIMED_CONCURRENCY = 2
TIMED_REQUEST_COUNT = 128
TIMED_OUTPUT_TOKENS = 256
TIMED_PROFILE_TIMEOUT_SECONDS = 720
TIMED_FUNCTION_TIMEOUT_SECONDS = 1560
TIMED_EVIDENCE_RESERVE_SECONDS = 120
OVERHEAD_FUNCTION_TIMEOUT_SECONDS = 2580
LIVE_RAW_FILES = (
    "fit-smoke.json", "gpu.jsonl", "replica-8000.log", "replica-8001.log",
)
SMOKE_RAW_FILES = (
    "configuration.json", "runtime.json", "gpu.jsonl",
    "replica-8000.log", "replica-8000.sse", "replica-8000.prom",
    "replica-8001.log", "replica-8001.sse", "replica-8001.prom",
)
RUNTIME_SOURCE_FILES = (
    "p2_modal.py", "p2_benchmark.py", "p2_router.py", "p2_guidellm.py",
    "p2_simulator.py", "p2_overhead.py", "harness.py", "p1_gpu.py",
)
MODEL_MOUNT = Path("/models")
MODEL_PATH = MODEL_MOUNT / f"qwen3-1.7b-{MODEL_REVISION[:12]}"
RESULTS_MOUNT = Path("/results")

app = modal.App("llm-serving-p2-l4-smoke")
model_volume = modal.Volume.from_name("llm-serving-p2-models", create_if_missing=True)
results_volume = modal.Volume.from_name(
    "llm-serving-p2-results", create_if_missing=True, version=2
)
download_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    f"huggingface_hub=={HUB_VERSION}"
).add_local_python_source("p1_gpu")
serving_image = modal.Image.from_registry(
    CUDA_BASE_IMAGE, add_python="3.12"
).uv_pip_install(f"vllm=={VLLM_VERSION}").uv_pip_install(
    f"transformers=={TRANSFORMERS_VERSION}",
    f"guidellm=={GUIDELLM_VERSION}",
    f"fastapi=={FASTAPI_VERSION}",
    f"httpx=={HTTPX_VERSION}",
    f"uvicorn=={UVICORN_VERSION}",
).add_local_python_source(
    "harness", "p1_gpu", "p2_router", "p2_guidellm", "p2_simulator",
    "p2_benchmark", "p2_overhead"
)


def vllm_command(model_path: Path, port: int) -> list[str]:
    """Start an offline, pinned model on a private loopback port."""
    if port not in PORTS:
        raise ValueError("unrecognized replica port")
    return [
        "vllm", "serve", str(model_path),
        "--served-model-name", MODEL_NAME,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--dtype", "bfloat16",
        "--max-model-len", "4096",
        "--max-num-seqs", "8",
        "--gpu-memory-utilization", str(GPU_MEMORY_UTILIZATION),
        "--default-chat-template-kwargs", json.dumps(
            {"enable_thinking": False}, separators=(",", ":")
        ),
        "--enable-prefix-caching",
    ]


def image_versions() -> dict[str, str]:
    """Check installed pins without importing CUDA vLLM on a CPU container."""
    expected = {
        "vllm": VLLM_VERSION,
        "transformers": TRANSFORMERS_VERSION,
        "guidellm": GUIDELLM_VERSION,
        "fastapi": FASTAPI_VERSION,
        "httpx": HTTPX_VERSION,
        "uvicorn": UVICORN_VERSION,
    }
    versions = {package: metadata.version(package) for package in expected}
    if versions != expected:
        raise ValueError("serving image package versions do not match P2 pins")
    return {
        **versions,
        "serve_cli_and_required_flags": "deferred_to_two_replica_gpu_smoke",
    }


def source_hash() -> str:
    """Bind a fit marker to the exact local runner source deployed on Modal."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def serving_runtime_identity() -> dict[str, object]:
    """Describe the built runtime when Modal exposes no current image ID."""
    try:
        image_id = serving_image.object_id
    except AttributeError:
        image_id = None
    source_directory = Path(__file__).resolve().parent
    packages = sorted(
        (distribution.metadata["Name"].lower(), distribution.version)
        for distribution in metadata.distributions()
    )
    return {
        "identity_kind": (
            "modal_image_id_and_package_source" if image_id
            else "package_source_fingerprint"
        ),
        "modal_image_id": image_id,
        "cuda_base_image": CUDA_BASE_IMAGE,
        "python_version": sys.version,
        "machine": platform.machine(),
        "installed_packages": packages,
        "source_sha256": {
            name: hashlib.sha256((source_directory / name).read_bytes()).hexdigest()
            for name in RUNTIME_SOURCE_FILES
        },
    }


def encoded_runtime_identity() -> bytes:
    """Use stable bytes for the smoke-to-timed runtime comparison."""
    return (json.dumps(serving_runtime_identity(), sort_keys=True,
                       separators=(",", ":")) + "\n").encode("utf-8")


def smoke_raw_hashes(run_directory: Path) -> dict[str, str]:
    """Bind every original fit artifact before publishing a smoke marker."""
    return {
        name: hashlib.sha256((run_directory / name).read_bytes()).hexdigest()
        for name in SMOKE_RAW_FILES
    }


def stop_server(process: subprocess.Popen[bytes]) -> None:
    """Stop only a server process group started by this smoke."""
    for stop_signal, timeout in (
        (signal.SIGTERM, SERVER_TERM_SECONDS),
        (signal.SIGKILL, SERVER_KILL_SECONDS),
    ):
        try:
            os.killpg(process.pid, stop_signal)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            if stop_signal == signal.SIGKILL:
                raise


def wait_for_first_health(
    port: int, process: subprocess.Popen[bytes], deadline: float,
) -> None:
    """Wait for a stable first engine before another GPU profiler starts."""
    consecutive_healthy = 0
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("first vLLM replica exited before health")
        try:
            remaining = deadline - time.monotonic()
            with urlopen(
                f"http://127.0.0.1:{port}/health",
                timeout=max(0.001, min(2, remaining)),
            ) as response:
                consecutive_healthy = consecutive_healthy + 1 if response.status == 200 else 0
        except (URLError, TimeoutError):
            consecutive_healthy = 0
        if consecutive_healthy >= 2:
            if process.poll() is not None:
                raise RuntimeError("first vLLM replica exited during health")
            return
        time.sleep(min(1, max(0, deadline - time.monotonic())))
    raise TimeoutError("first vLLM replica did not become healthy in time")


def both_healthy(
    processes: dict[int, subprocess.Popen[bytes]], started: float, deadline: float,
) -> float:
    """Require both servers to answer health checks before their common deadline."""
    while time.monotonic() < deadline:
        if any(process.poll() is not None for process in processes.values()):
            raise RuntimeError("a vLLM replica exited before joint health")
        healthy_ports: set[int] = set()
        for port in PORTS:
            try:
                remaining = deadline - time.monotonic()
                with urlopen(
                    f"http://127.0.0.1:{port}/health",
                    timeout=max(0.001, min(2, remaining)),
                ) as response:
                    if response.status == 200:
                        healthy_ports.add(port)
            except (URLError, TimeoutError):
                pass
        if len(healthy_ports) == len(PORTS):
            if any(process.poll() is not None for process in processes.values()):
                raise RuntimeError("a vLLM replica exited during joint health")
            return time.monotonic() - started
        time.sleep(min(1, max(0, deadline - time.monotonic())))
    raise TimeoutError("both vLLM replicas did not become healthy in time")


def stream_completion(port: int) -> tuple[float, list[str]]:
    """Require generated content and a terminal marker from one replica."""
    request_body = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": "Reply with one word: ready"}],
        "temperature": 0,
        "max_tokens": 16,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    started = time.monotonic()
    first_content_seconds: float | None = None
    events: list[str] = []
    connection = HTTPConnection("127.0.0.1", port, timeout=HTTP_READ_SECONDS)
    try:
        connection.request(
            "POST", "/v1/chat/completions",
            body=json.dumps(request_body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"vLLM replica {port} returned HTTP {response.status}")
        for raw_line in response:
            if time.monotonic() - started > STREAM_WALL_SECONDS:
                raise TimeoutError("vLLM smoke stream exceeded its wall deadline")
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            events.append(line)
            event = line.removeprefix("data: ")
            if event == "[DONE]":
                break
            payload = json.loads(event)
            if not isinstance(payload, dict):
                raise ValueError("vLLM emitted a non-object event")
            choices = payload.get("choices")
            if not isinstance(choices, list):
                raise ValueError("vLLM event has no choices")
            if choices:
                choice = choices[0]
                if not isinstance(choice, dict) or not isinstance(choice.get("delta"), dict):
                    raise ValueError("vLLM event has no delta")
                delta = choice["delta"]
                if first_content_seconds is None and (
                    delta.get("content") or delta.get("reasoning_content")
                ):
                    first_content_seconds = time.monotonic() - started
    finally:
        connection.close()
    if first_content_seconds is None or not events or events[-1] != "data: [DONE]":
        raise ValueError("vLLM smoke stream lacked content or completion marker")
    return first_content_seconds, events


def read_metrics(port: int) -> str:
    """Keep each replica's metrics separate."""
    with urlopen(
        f"http://127.0.0.1:{port}/metrics", timeout=METRICS_READ_SECONDS
    ) as response:
        if response.status != 200:
            raise RuntimeError(f"vLLM replica {port} metrics returned HTTP {response.status}")
        snapshot = response.read().decode("utf-8")
    if not any(line.startswith("vllm:") for line in snapshot.splitlines()):
        raise ValueError(f"vLLM replica {port} has no metric samples")
    return snapshot


def capture_fit(
    processes: dict[int, subprocess.Popen[bytes]], run_directory: Path,
    startup_seconds: float,
) -> dict[str, object]:
    """Collect two live streams and separate metrics while both stay healthy."""
    first_content_seconds: dict[str, float] = {}
    for port in PORTS:
        if any(process.poll() is not None for process in processes.values()):
            raise RuntimeError("a vLLM replica exited during smoke")
        first_content, events = stream_completion(port)
        first_content_seconds[str(port)] = first_content
        (run_directory / f"replica-{port}.sse").write_text(
            "\n\n".join(events) + "\n\n", encoding="utf-8"
        )
        (run_directory / f"replica-{port}.prom").write_text(
            read_metrics(port), encoding="utf-8"
        )
    if any(process.poll() is not None for process in processes.values()):
        raise RuntimeError("a vLLM replica exited before fit confirmation")
    return {
        "startup_seconds": startup_seconds,
        "first_content_seconds": first_content_seconds,
    }


def sample_gpu(
    samples: list[dict[str, int | float]], failures: list[str], stop: Event,
) -> None:
    """Sample total GPU use while the two servers start and serve."""
    while not stop.is_set():
        try:
            samples.append(collect_gpu_sample())
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            failures.append(str(error))
        stop.wait(1)


@contextmanager
def gpu_archive(run_directory: Path) -> Iterator[list[dict[str, int | float]]]:
    """Save a one-second GPU trace even when startup or a stream fails."""
    gpu_samples = [collect_gpu_sample()]
    sample_failures: list[str] = []
    stop_sampling = Event()
    sampler = Thread(
        target=sample_gpu, args=(gpu_samples, sample_failures, stop_sampling)
    )
    sampler.start()
    try:
        yield gpu_samples
    finally:
        stop_sampling.set()
        sampler.join(timeout=SAMPLE_JOIN_SECONDS)
        (run_directory / "gpu.jsonl").write_text(
            "".join(json.dumps(sample, sort_keys=True) + "\n" for sample in gpu_samples),
            encoding="utf-8",
        )
        if sample_failures:
            (run_directory / "gpu-errors.json").write_text(
                json.dumps(sample_failures, indent=2) + "\n", encoding="utf-8"
            )
    if sampler.is_alive() or sample_failures:
        raise RuntimeError("GPU memory sampling failed during fit smoke")


@contextmanager
def running_replicas(
    model_path: Path, run_directory: Path,
) -> Iterator[tuple[dict[int, subprocess.Popen[bytes]], float]]:
    """Start both owned engines sequentially under one startup deadline."""
    started = time.monotonic()
    deadline = started + STARTUP_TIMEOUT_SECONDS
    with ExitStack() as stack:
        processes: dict[int, subprocess.Popen[bytes]] = {}
        logs = {
            port: stack.enter_context((run_directory / f"replica-{port}.log").open("wb"))
            for port in PORTS
        }
        for port in PORTS:
            processes[port] = subprocess.Popen(  # pylint: disable=consider-using-with
                vllm_command(model_path, port), stdout=logs[port],
                stderr=subprocess.STDOUT, start_new_session=True,
                env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            )
            stack.callback(stop_server, processes[port])
            if port == PORTS[0]:
                wait_for_first_health(port, processes[port], deadline)
        startup_seconds = both_healthy(processes, started, deadline)
        yield processes, startup_seconds


def execute_fit(model_path: Path, run_directory: Path) -> dict[str, object]:
    """Require both live servers and preserve startup-through-service GPU use."""
    started = time.monotonic()
    with gpu_archive(run_directory) as gpu_samples:
        with running_replicas(model_path, run_directory) as (processes, startup_seconds):
            evidence = capture_fit(processes, run_directory, startup_seconds)
    memory_totals = {sample["memory_total_mib"] for sample in gpu_samples}
    if len(memory_totals) != 1:
        raise ValueError("GPU memory capacity changed during fit smoke")
    return {
        **evidence,
        "peak_sampled_memory_used_mib": max(
            sample["memory_used_mib"] for sample in gpu_samples
        ),
        "memory_total_mib": gpu_samples[0]["memory_total_mib"],
        "gpu_sample_count": len(gpu_samples),
        "gpu_sample_interval_seconds": 1,
        "container_execution_seconds": time.monotonic() - started,
    }


def run_smoke(model_path: Path, results_root: Path) -> dict[str, object]:
    """Preserve a unique raw bundle and fail unless two replicas fit together."""
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"pinned model snapshot is missing at {model_path}")
    run_id = f"{time.time_ns()}-{uuid4().hex[:8]}"
    run_directory = results_root / "smoke" / run_id
    run_directory.mkdir(parents=True, exist_ok=False)
    runtime_bytes = encoded_runtime_identity()
    runtime_sha256 = hashlib.sha256(runtime_bytes).hexdigest()
    (run_directory / "runtime.json").write_bytes(runtime_bytes)
    (run_directory / "configuration.json").write_text(
        json.dumps({
            "model": MODEL_NAME,
            "model_revision": MODEL_REVISION,
            "vllm_version": VLLM_VERSION,
            "transformers_version": TRANSFORMERS_VERSION,
            "gpu": GPU_NAME,
            "gpu_memory_utilization_per_replica": GPU_MEMORY_UTILIZATION,
            "source_sha256": source_hash(),
            "runtime_sha256": runtime_sha256,
            "startup_timeout_seconds": STARTUP_TIMEOUT_SECONDS,
            "smoke_timeout_seconds": SMOKE_TIMEOUT_SECONDS,
            "server_commands": [vllm_command(model_path, port) for port in PORTS],
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    summary: dict[str, object] = {
        "run_id": run_id,
        "status": "fit_confirmed",
        "model": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "vllm_version": VLLM_VERSION,
        "transformers_version": TRANSFORMERS_VERSION,
        "gpu": GPU_NAME,
        "source_sha256": source_hash(),
        "runtime_sha256": runtime_sha256,
        **execute_fit(model_path, run_directory),
        "raw_sha256": smoke_raw_hashes(run_directory),
    }
    temporary_summary = run_directory / "summary.json.tmp"
    try:
        with temporary_summary.open("xb") as summary_file:
            summary_file.write(
                (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
            )
            summary_file.flush()
            os.fsync(summary_file.fileno())
        os.replace(temporary_summary, run_directory / "summary.json")
    finally:
        temporary_summary.unlink(missing_ok=True)
    return summary


def read_smoke_evidence(
    results_root: Path, run_id: str, model_path: Path = MODEL_PATH,
) -> dict[str, object]:
    """Recompute the original fit evidence without relying on current code bytes."""
    if re.fullmatch(r"[0-9]+-[0-9a-f]{8}", run_id) is None:
        raise ValueError("invalid P2 smoke run ID")
    run_directory = results_root / "smoke" / run_id
    if not run_directory.resolve().is_relative_to((results_root / "smoke").resolve()):
        raise ValueError("P2 smoke marker escapes results Volume")
    summary = json.loads((run_directory / "summary.json").read_text(encoding="utf-8"))
    configuration = json.loads(
        (run_directory / "configuration.json").read_text(encoding="utf-8")
    )
    expected = {
        "model": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "vllm_version": VLLM_VERSION,
        "transformers_version": TRANSFORMERS_VERSION,
        "gpu": GPU_NAME,
    }
    if (not isinstance(summary, dict) or not isinstance(configuration, dict)
            or summary.get("run_id") != run_id
            or summary.get("status") != "fit_confirmed"):
        raise ValueError("P2 smoke marker does not match pinned live configuration")
    if (any(summary.get(key) != field or configuration.get(key) != field
            for key, field in expected.items())
            or configuration.get("gpu_memory_utilization_per_replica")
            != GPU_MEMORY_UTILIZATION
            or configuration.get("server_commands") != [
                vllm_command(model_path, port) for port in PORTS
            ]):
        raise ValueError("P2 smoke marker does not match pinned live configuration")
    if (summary.get("source_sha256") != configuration.get("source_sha256")
            or summary.get("runtime_sha256") != configuration.get("runtime_sha256")
            or hashlib.sha256((run_directory / "runtime.json").read_bytes()).hexdigest()
            != summary.get("runtime_sha256")
            or summary.get("raw_sha256") != smoke_raw_hashes(run_directory)):
        raise ValueError("P2 smoke raw artifact digest mismatch")
    gpu_samples = [json.loads(line) for line in (run_directory / "gpu.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()]
    if (len(gpu_samples) < 2 or len(gpu_samples) != summary.get("gpu_sample_count")
            or max(sample["memory_used_mib"] for sample in gpu_samples)
            != summary.get("peak_sampled_memory_used_mib")
            or len({sample["memory_total_mib"] for sample in gpu_samples}) != 1
            or gpu_samples[0]["memory_total_mib"] != summary.get("memory_total_mib")):
        raise ValueError("P2 smoke GPU evidence does not match its marker")
    if any(
        not isinstance(sample.get("memory_used_mib"), int)
        or not isinstance(sample.get("memory_total_mib"), int)
        or not 0 <= sample["memory_used_mib"] <= sample["memory_total_mib"]
        for sample in gpu_samples
    ):
        raise ValueError("P2 smoke GPU sample is invalid")
    first_content = summary.get("first_content_seconds")
    if (not isinstance(first_content, dict)
            or any(not isinstance(first_content.get(str(port)), (int, float))
                   or not math.isfinite(first_content[str(port)])
                   or first_content[str(port)] <= 0 for port in PORTS)):
        raise ValueError("P2 smoke lacks successful first-content timing")
    for port in PORTS:
        if (not (run_directory / f"replica-{port}.log").is_file()
                or not (run_directory / f"replica-{port}.sse").read_text(
                    encoding="utf-8"
                ).rstrip().endswith("data: [DONE]")
                or "vllm:" not in (run_directory / f"replica-{port}.prom").read_text(
                    encoding="utf-8"
                )):
            raise ValueError(f"P2 smoke lacks replica {port} evidence")
    return summary


def validated_smoke_marker(
    results_root: Path, run_id: str, model_path: Path = MODEL_PATH,
) -> dict[str, object]:
    """Gate a new paid point on the same current image and package runtime."""
    summary = read_smoke_evidence(results_root, run_id, model_path)
    if (summary["source_sha256"] != source_hash()
            or (results_root / "smoke" / run_id / "runtime.json").read_bytes()
            != encoded_runtime_identity()):
        raise ValueError("P2 smoke runtime differs from current serving runtime")
    return summary


def timed_configuration(
    options: PointOptions, encoded_requests: bytes, tokenizer,
    smoke_marker: tuple[dict[str, object], str], model_path: Path = MODEL_PATH,
) -> dict[str, object]:
    """Key one live point without claiming a simulator runtime."""
    benchmark = importlib.import_module("p2_benchmark")

    buckets, lengths = benchmark.verify_prefix_families(encoded_requests, tokenizer)
    return {
        **asdict(options),
        "runtime": "modal_l4_two_vllm_replicas",
        "model": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "tokenizer_revision": MODEL_REVISION,
        "vllm_version": VLLM_VERSION,
        "transformers_version": TRANSFORMERS_VERSION,
        "guidellm_version": GUIDELLM_VERSION,
        "guidellm_wrapper_sha256": hashlib.sha256(
            benchmark.GUIDELLM_WRAPPER.read_bytes()
        ).hexdigest(),
        "benchmark_source_sha256": hashlib.sha256(
            Path(benchmark.__file__).read_bytes()
        ).hexdigest(),
        "router_source_sha256": hashlib.sha256(
            Path(benchmark.__file__).with_name("p2_router.py").read_bytes()
        ).hexdigest(),
        "fastapi_version": FASTAPI_VERSION,
        "httpx_version": HTTPX_VERSION,
        "uvicorn_version": UVICORN_VERSION,
        "gpu": GPU_NAME,
        "model_path": str(model_path),
        "gpu_memory_utilization_per_replica": GPU_MEMORY_UTILIZATION,
        "server_commands": [vllm_command(model_path, port) for port in PORTS],
        "source_sha256": source_hash(),
        "request_sha256": hashlib.sha256(encoded_requests).hexdigest(),
        "prefix_family_order": list(benchmark.FAMILY_ORDER),
        "trace_wave_size": benchmark.TRACE_WAVE_SIZE,
        "trace_shuffle_seed": benchmark.TRACE_SHUFFLE_SEED,
        "prefix_family_buckets": buckets,
        "input_token_lengths": lengths,
        "prefix_token_count": benchmark.PREFIX_TOKENS,
        "max_inflight_gap": benchmark.MAX_INFLIGHT_GAP,
        "metrics_interval_seconds": benchmark.SCRAPE_INTERVAL_SECONDS,
        "ttft_slo_seconds": benchmark.TTFT_SLO_SECONDS,
        "itl_slo_seconds": benchmark.ITL_SLO_SECONDS,
        "p95_min_samples": benchmark.MIN_P95_SAMPLES,
        "load_model": "closed_loop_fixed_requests",
        "smoke_run_id": smoke_marker[0]["run_id"],
        "smoke_summary_sha256": smoke_marker[1],
        "smoke_raw_sha256": smoke_marker[0]["raw_sha256"],
        "smoke_runtime_sha256": smoke_marker[0]["runtime_sha256"],
        "raw_schema": "p2_modal_live_v1",
    }


def gpu_window_summary(
    raw_directory: Path, profile_started_unix: float, profile_ended_unix: float,
) -> dict[str, int | float]:
    """Summarize only GPU samples inside GuideLLM's measured window."""
    report = json.loads((raw_directory / "guidellm.json").read_text(encoding="utf-8"))
    scheduler = report["benchmarks"][0]["scheduler_metrics"]
    measured_start = scheduler["measure_start_time"]
    measured_end = scheduler["measure_end_time"]
    if not profile_started_unix <= measured_start < measured_end <= profile_ended_unix:
        raise ValueError("GPU profile does not bracket GuideLLM's measured window")
    return summarize_gpu_samples(
        raw_directory / "gpu.jsonl", measured_start, measured_end
    )


def live_raw_hashes(raw_directory: Path) -> dict[str, str]:
    """Bind fit marker, GPU samples, and both server logs to the live row."""
    return {
        name: hashlib.sha256((raw_directory / name).read_bytes()).hexdigest()
        for name in LIVE_RAW_FILES
    }


def validate_live_point(row: dict[str, object], row_path: Path) -> None:
    """Extend the shared router evidence check with real GPU raw artifacts."""
    benchmark = importlib.import_module("p2_benchmark")

    benchmark.validate_point(row, row_path)
    raw_directory = row_path.parent / row["raw_directory"]
    if row.get("live_raw_sha256") != live_raw_hashes(raw_directory):
        raise ValueError("P2 live raw artifact digest mismatch")
    configuration = row["configuration"]
    if (hashlib.sha256((raw_directory / "fit-smoke.json").read_bytes()).hexdigest()
            != configuration["smoke_summary_sha256"]):
        raise ValueError("P2 live fit marker digest mismatch")
    smoke_root = row_path.parents[2] / "smoke" / configuration["smoke_run_id"]
    original_summary = (smoke_root / "summary.json").read_bytes()
    smoke_summary = read_smoke_evidence(
        row_path.parents[2], configuration["smoke_run_id"],
        Path(configuration["model_path"]),
    )
    if (hashlib.sha256(original_summary).hexdigest()
            != configuration["smoke_summary_sha256"]
            or smoke_summary["raw_sha256"] != configuration["smoke_raw_sha256"]
            or smoke_summary["runtime_sha256"]
            != configuration["smoke_runtime_sha256"]):
        raise ValueError("P2 live original smoke binding mismatch")
    if row.get("gpu_telemetry") != gpu_window_summary(
        raw_directory, row["profile_started_unix"], row["profile_ended_unix"]
    ):
        raise ValueError("P2 live GPU telemetry summary mismatch")


def capture_live_point(
    model_path: Path, raw_directory: Path, options: PointOptions, tokenizer,
) -> dict[str, object]:
    """Run the fixed local router point only while both real replicas live."""
    benchmark = importlib.import_module("p2_benchmark")

    with gpu_archive(raw_directory):
        with running_replicas(model_path, raw_directory) as (processes, startup_seconds):
            backend_urls = tuple(f"http://127.0.0.1:{port}" for port in PORTS)
            capture = asyncio.run(benchmark.capture_point(
                backend_urls, options, raw_directory, tokenizer
            ))
            if any(process.poll() is not None for process in processes.values()):
                raise RuntimeError("a vLLM replica exited during the live point")
    return {**capture, "server_startup_seconds": startup_seconds}


def run_timed_point(
    policy: str, smoke_run_id: str, model_path: Path, results_root: Path,
) -> dict[str, object]:
    """Run one resumable 128-request live point after a matching fit smoke."""
    benchmark = importlib.import_module("p2_benchmark")

    if policy not in ("round_robin", "prefix_affinity"):
        raise ValueError("P2 live policy must be round_robin or prefix_affinity")
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"pinned model snapshot is missing at {model_path}")
    smoke_binding = (
        validated_smoke_marker(results_root, smoke_run_id, model_path),
        (results_root / "smoke" / smoke_run_id / "summary.json").read_bytes(),
    )
    options = benchmark.PointOptions(
        policy, TIMED_CONCURRENCY, 0, TIMED_REQUEST_COUNT,
        TIMED_OUTPUT_TOKENS, TIMED_PROFILE_TIMEOUT_SECONDS,
    )
    encoded_requests = benchmark.requests_jsonl(options)
    transformers = importlib.import_module("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(model_path), local_files_only=True
    )
    configuration = timed_configuration(
        options, encoded_requests, tokenizer,
        (smoke_binding[0], hashlib.sha256(smoke_binding[1]).hexdigest()), model_path,
    )
    row_path = benchmark.point_path(results_root, configuration)
    if row_path.exists():
        row = benchmark.existing_point(row_path)
        validate_live_point(row, row_path)
        return row
    raw_directory = benchmark.create_raw_directory(
        row_path, configuration, encoded_requests
    )
    (raw_directory / "fit-smoke.json").write_bytes(smoke_binding[1])
    capture = capture_live_point(
        model_path, raw_directory, options, tokenizer
    )
    row = benchmark.build_point_row(configuration, row_path, raw_directory, capture)
    row.pop("actual_modal_cost_dollars", None)
    row["server_startup_seconds"] = capture["server_startup_seconds"]
    row["gpu_telemetry"] = gpu_window_summary(
        raw_directory, capture["profile_started_unix"], capture["profile_ended_unix"]
    )
    row["live_raw_sha256"] = live_raw_hashes(raw_directory)
    benchmark.publish_point(row, row_path, validate=validate_live_point)
    return row


def run_overhead(
    smoke_run_id: str, model_path: Path, results_root: Path,
) -> dict[str, object]:
    """Measure warm direct/proxy TTFT on the fitted two-replica L4 runtime."""
    overhead = importlib.import_module("p2_overhead")
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"pinned model snapshot is missing at {model_path}")
    smoke = validated_smoke_marker(results_root, smoke_run_id, model_path)
    tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(
        str(model_path), local_files_only=True
    )
    payload = overhead.fixed_payload()
    if len(overhead.token_ids(tokenizer, payload["messages"])) != 509:
        raise ValueError("overhead prompt is not the fixed 509-token P2 shape")
    run_directory = (
        results_root / "overhead" / f"{time.time_ns()}-{uuid4().hex[:8]}"
    )
    run_directory.mkdir(parents=True, exist_ok=False)
    with running_replicas(model_path, run_directory) as (processes, startup_seconds):
        measurement = asyncio.run(overhead.measure_pairs(
            tuple(f"http://127.0.0.1:{port}" for port in PORTS), payload,
            lambda messages: overhead.token_ids(tokenizer, messages),
        ))
        replica_exit_codes = {
            str(port): process.poll() for port, process in processes.items()
        }
        if any(code is not None for code in replica_exit_codes.values()):
            measurement = {
                **measurement,
                "run_error": "; ".join(filter(None, (
                    measurement["run_error"],
                    "vLLM replica exited during overhead measurement",
                ))),
            }
    configuration = {
        "runtime": "modal_l4_two_vllm_replicas",
        "model": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "vllm_version": VLLM_VERSION,
        "gpu": GPU_NAME,
        "gpu_memory_utilization_per_replica": GPU_MEMORY_UTILIZATION,
        "server_commands": [vllm_command(model_path, port) for port in PORTS],
        "backend_urls": tuple(f"http://127.0.0.1:{port}" for port in PORTS),
        "source_sha256": source_hash(),
        "overhead_source_sha256": overhead.source_hashes(),
        "runtime_sha256": hashlib.sha256(encoded_runtime_identity()).hexdigest(),
        "smoke_run_id": smoke["run_id"],
        "smoke_summary_sha256": hashlib.sha256(
            (results_root / "smoke" / smoke_run_id / "summary.json").read_bytes()
        ).hexdigest(),
        "smoke_raw_sha256": smoke["raw_sha256"],
        "payload_sha256": hashlib.sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest(),
        "input_tokens": 509,
        "output_tokens": 1,
        "pair_count": overhead.PAIR_COUNT,
        "warmup_pairs": overhead.WARMUP_PAIRS,
        "target_seconds": overhead.OVERHEAD_TARGET_SECONDS,
        "ttft_start": "before request send",
        "ttft_end": "first nonempty generated-token SSE event",
    }
    summary = overhead.summarize_measurement(measurement, overhead.PAIR_COUNT)
    result_path = overhead.save_measurement(run_directory, {
        "run_id": run_directory.name,
        "configuration": configuration,
        "configuration_sha256": hashlib.sha256(json.dumps(
            configuration, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest(),
        "server_startup_seconds": startup_seconds,
        "replica_exit_codes": replica_exit_codes,
        "measurement": measurement,
        "summary": summary,
        "raw_sha256": {
            f"replica-{port}.log": hashlib.sha256(
                (run_directory / f"replica-{port}.log").read_bytes()
            ).hexdigest()
            for port in PORTS
        },
    })
    if not summary["complete"]:
        raise RuntimeError(
            f"overhead measurement incomplete: {measurement['run_error']}; {result_path}"
        )
    return {
        "run_id": run_directory.name,
        "result_path": str(result_path.relative_to(results_root)),
        "summary": summary,
    }


@app.function(
    image=download_image, cpu=1, memory=2048,
    volumes={str(MODEL_MOUNT): model_volume}, timeout=1800,
    min_containers=0, max_containers=1, scaledown_window=5,
)
def stage_weights() -> None:
    """Stage the pinned small model on a remote CPU container."""
    hub = importlib.import_module("huggingface_hub")
    hub.snapshot_download(
        repo_id=MODEL_NAME, revision=MODEL_REVISION, local_dir=str(MODEL_PATH)
    )
    model_volume.commit()


@app.function(
    image=serving_image, cpu=1, memory=4096, timeout=180,
    min_containers=0, max_containers=1, scaledown_window=5,
)
def image_preflight() -> dict[str, str]:
    """Verify the serving image without allocating a GPU."""
    return image_versions()


@app.function(
    image=serving_image, gpu=GPU_NAME, cpu=4, memory=16384,
    volumes={str(MODEL_MOUNT): model_volume, str(RESULTS_MOUNT): results_volume},
    timeout=SMOKE_TIMEOUT_SECONDS,
    min_containers=0, max_containers=1, scaledown_window=5,
)
def smoke_l4() -> dict[str, object]:
    """Check two simultaneous local replicas and persist raw evidence."""
    try:
        return run_smoke(MODEL_PATH, RESULTS_MOUNT)
    finally:
        results_volume.commit()


@app.function(
    image=serving_image, gpu=GPU_NAME, cpu=4, memory=16384,
    volumes={str(MODEL_MOUNT): model_volume, str(RESULTS_MOUNT): results_volume},
    timeout=TIMED_FUNCTION_TIMEOUT_SECONDS,
    min_containers=0, max_containers=1, scaledown_window=5,
    single_use_containers=True,
)
def timed_l4(policy: str, smoke_run_id: str) -> dict[str, object]:
    """Run one cold two-replica policy point after a validated fit marker."""
    results_volume.reload()
    try:
        return run_timed_point(policy, smoke_run_id, MODEL_PATH, RESULTS_MOUNT)
    finally:
        results_volume.commit()


@app.function(
    image=serving_image, gpu=GPU_NAME, cpu=4, memory=16384,
    volumes={str(MODEL_MOUNT): model_volume, str(RESULTS_MOUNT): results_volume},
    timeout=OVERHEAD_FUNCTION_TIMEOUT_SECONDS,
    min_containers=0, max_containers=1, scaledown_window=5,
    single_use_containers=True,
)
def overhead_l4(smoke_run_id: str) -> dict[str, object]:
    """Measure one bounded localhost overhead point after a current fit smoke."""
    results_volume.reload()
    try:
        return run_overhead(smoke_run_id, MODEL_PATH, RESULTS_MOUNT)
    finally:
        results_volume.commit()
