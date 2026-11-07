"""Remote weight staging and one bounded, private Modal L4 serving smoke."""

# pylint: disable=too-many-lines

from __future__ import annotations

import importlib
import hashlib
import json
import math
import os
import resource
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen
from uuid import uuid4

import modal
from p1_gpu import active_gpu_window, collect_gpu_sample, summarize_gpu_samples
from harness import (
    ITL_SLO_SECONDS,
    TTFT_SLO_SECONDS,
    WORKLOAD_TOKENS,
    configuration_hash,
    parse_guidellm_report,
    slo_goodput,
)

MODEL_SPECS = {
    "bf16": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "fp8": ("Qwen/Qwen3-8B-FP8", "220b46e3b2180893580a4454f21f22d3ebb187d3"),
    "awq": ("Qwen/Qwen3-8B-AWQ", "4da05a8edb55c6046cce958586c33b61da07bb79"),
}
MODEL_NAME, MODEL_REVISION = MODEL_SPECS["bf16"]
VLLM_VERSION = "0.21.0"
TRANSFORMERS_VERSION = "4.57.6"
HUB_VERSION = "2.4.0"
GPU_NAME = "L4"
IS_THINKING_ENABLED = False
BASELINE_MAX_NUM_SEQS = 8
SHARED_PREFIX_TOKENS = 128
POINT_WORKLOAD_TOKENS = {**WORKLOAD_TOKENS, "chat_prefix": (384, 256)}
NGRAM_SPECULATION = {
    "method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4,
}
POINT_SETTINGS = {
    "baseline": ("off", "off", BASELINE_MAX_NUM_SEQS),
    "prefix_cache_on": ("on", "off", BASELINE_MAX_NUM_SEQS),
    "ngram": ("off", "ngram", BASELINE_MAX_NUM_SEQS),
    "max_num_seqs_4": ("off", "off", 4),
    "max_num_seqs_16": ("off", "off", 16),
}
MODEL_MOUNT = Path("/models")
MODEL_PATH = MODEL_MOUNT / f"qwen3-8b-{MODEL_REVISION[:12]}"
RESULTS_MOUNT = Path("/results")
SERVER_URL = "http://127.0.0.1:8000"
SERVER_STARTUP_TIMEOUT_SECONDS = 480
GPU_FUNCTION_TIMEOUT_SECONDS = 600
POINT_FUNCTION_TIMEOUT_SECONDS = 1920
GUIDELLM_VERSION = "0.8.1"
MEASURED_SECONDS = 60
DISCARD_SECONDS = 2
ZERO_WARMUP_PROFILE = {"mode": "prefer_duration", "percent": 0.0, "value": None}
GPU_TELEMETRY_SCHEMA = 2
MIN_P95_SAMPLES = 100
COUNTER_NAMES = (
    "vllm:num_preemptions_total",
    "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total",
)
GAUGE_NAMES = (
    "vllm:num_requests_waiting",
    "vllm:num_requests_running",
    "vllm:kv_cache_usage_perc",
)
RAW_FILES = (
    "configuration.json",
    "discard.guidellm.json",
    "discard.log",
    "measured.guidellm.json",
    "measured.log",
    "metrics.before.prom",
    "metrics.after.prom",
    "metrics.jsonl",
    "gpu.jsonl",
    "server.log",
)
P3_RAW_FILES = (*RAW_FILES, "hardware.json", "rates.json")
P3_GPU_NAME = "A10"
P3_GPU_MODEL = "NVIDIA A10"
P3_GPU_MODELS = (P3_GPU_MODEL, "NVIDIA A10G")
P3_CPU_CORES = 4
P3_MEMORY_GIB = 16

app = modal.App("llm-serving-p1-l4-smoke")
p3_app = modal.App("llm-serving-p3-a10")
model_volume = modal.Volume.from_name("llm-serving-p1-models", create_if_missing=True)
results_volume = modal.Volume.from_name(
    "llm-serving-p1-results-v2", create_if_missing=True, version=2
)
download_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    f"huggingface_hub=={HUB_VERSION}"
).add_local_python_source("harness", "p1_gpu")
serving_image = modal.Image.from_registry(
    "nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12"
).uv_pip_install(f"vllm=={VLLM_VERSION}").uv_pip_install(
    f"guidellm=={GUIDELLM_VERSION}", f"transformers=={TRANSFORMERS_VERSION}"
).add_local_python_source("harness", "p1_gpu")


def model_spec(model_format: str) -> tuple[str, str, Path]:
    """Select one pinned Qwen snapshot without resolving weights locally."""
    try:
        model_name, revision = MODEL_SPECS[model_format]
    except KeyError as error:
        raise ValueError(f"unknown model format: {model_format}") from error
    model_slug = model_name.rsplit("/", maxsplit=1)[1].lower()
    return model_name, revision, MODEL_MOUNT / f"{model_slug}-{revision[:12]}"


def vllm_command(
    model_path: Path, model_name: str = MODEL_NAME, setting: str = "baseline",
) -> list[str]:
    """Use only the pinned model snapshot mounted inside the Modal container."""
    cache_mode, speculation_mode, max_num_seqs = POINT_SETTINGS[setting]
    command = [
        "vllm",
        "serve",
        str(model_path),
        "--served-model-name",
        model_name,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        str(max_num_seqs),
        "--default-chat-template-kwargs",
        json.dumps({"enable_thinking": IS_THINKING_ENABLED}, separators=(",", ":")),
        "--enable-prefix-caching" if cache_mode == "on" else "--no-enable-prefix-caching",
    ]
    if speculation_mode == "ngram":
        command.extend((
            "--speculative-config",
            json.dumps(NGRAM_SPECULATION, separators=(",", ":")),
        ))
    return command


def point_configuration(  # pylint: disable=too-many-arguments,too-many-locals
    workload: str, concurrency: int, repeat: int, model_format: str = "bf16",
    setting: str = "baseline", *, measured_seconds: int = MEASURED_SECONDS,
    gpu: str = GPU_NAME,
) -> dict[str, object]:
    """Identify one immutable model point before spending GPU time."""
    if workload not in POINT_WORKLOAD_TOKENS:
        raise ValueError(f"unknown workload: {workload}")
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 0:
        raise ValueError("repeat must be a nonnegative integer")
    if (isinstance(measured_seconds, bool) or not isinstance(measured_seconds, int)
            or measured_seconds not in (MEASURED_SECONDS, 300, 600, 900, 1200)):
        raise ValueError("measured_seconds must be 60, 300, 600, 900, or 1200")
    if setting not in POINT_SETTINGS:
        raise ValueError(f"unknown setting: {setting}")
    if gpu not in (GPU_NAME, P3_GPU_NAME):
        raise ValueError(f"unknown GPU: {gpu}")
    if gpu == P3_GPU_NAME:
        if model_format not in ("bf16", "awq") or setting != "baseline" or workload not in (
            "chat", "rag"
        ):
            raise ValueError("P3 accepts only BF16/AWQ chat/RAG baselines")
    cache_mode, speculation_mode, max_num_seqs = POINT_SETTINGS[setting]
    if cache_mode == "on" and workload != "chat_prefix":
        raise ValueError("prefix caching treatment needs the shared-prefix workload")
    model_name, revision, model_path = model_spec(model_format)
    prompt_tokens, output_tokens = POINT_WORKLOAD_TOKENS[workload]
    prefix_tokens = SHARED_PREFIX_TOKENS if workload == "chat_prefix" else 0
    configuration = {
        "model_format": model_format,
        "model": model_name,
        "model_revision": revision,
        "model_path": str(model_path),
        "vllm_version": VLLM_VERSION,
        "transformers_version": TRANSFORMERS_VERSION,
        "guidellm_version": GUIDELLM_VERSION,
        "gpu": gpu,
        "dtype": "bfloat16",
        "thinking_enabled": IS_THINKING_ENABLED,
        "server_command": vllm_command(model_path, model_name, setting),
        "workload": workload,
        "setting": setting,
        "cache_mode": cache_mode,
        "speculation_mode": speculation_mode,
        "max_num_seqs": max_num_seqs,
        "concurrency": concurrency,
        "repeat": repeat,
        "prompt_tokens": prompt_tokens,
        "prefix_tokens": prefix_tokens,
        "prefix_count": 1 if prefix_tokens else 0,
        "target_prompt_tokens": prompt_tokens + prefix_tokens,
        "output_tokens": output_tokens,
        "seed": 42,
        "discard_seconds": DISCARD_SECONDS,
        "measured_seconds": measured_seconds,
        "gpu_telemetry_schema": GPU_TELEMETRY_SCHEMA,
        "ttft_slo_seconds": TTFT_SLO_SECONDS,
        "itl_slo_seconds": ITL_SLO_SECONDS,
    }
    if gpu == P3_GPU_NAME:
        configuration["cpu_cores"] = P3_CPU_CORES
        configuration["memory_gib"] = P3_MEMORY_GIB
    return configuration


def validate_rate_snapshot(rate_snapshot: dict[str, object] | None) -> None:
    """Require explicit unit rates and their observation time before A10 spending."""
    if not isinstance(rate_snapshot, dict) or set(rate_snapshot) != {
        "gpu_dollars_per_second", "cpu_dollars_per_core_second",
        "memory_dollars_per_gib_second", "observed_utc", "source",
    }:
        raise ValueError("P3 requires a complete rate snapshot")
    if rate_snapshot["source"] != "https://modal.com/pricing":
        raise ValueError("P3 rate source must be Modal pricing")
    for field in ("gpu_dollars_per_second", "cpu_dollars_per_core_second",
                  "memory_dollars_per_gib_second"):
        amount = rate_snapshot[field]
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(
            amount
        ) or amount <= 0:
            raise ValueError(f"invalid P3 rate: {field}")
    observed = rate_snapshot["observed_utc"]
    if not isinstance(observed, str):
        raise ValueError("invalid P3 rate observation time")
    try:
        observed_at = datetime.fromisoformat(observed.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("invalid P3 rate observation time") from error
    if observed_at.tzinfo is None or observed_at.utcoffset() != timezone.utc.utcoffset(None):
        raise ValueError("P3 rate observation time must be UTC")


def p3_all_in_hourly_dollars(
    rate_snapshot: dict[str, object], cpu_cores: int = P3_CPU_CORES,
    memory_gib: int = P3_MEMORY_GIB,
) -> float:
    """Include the A10, four CPU cores, and 16 GiB at per-second unit prices."""
    validate_rate_snapshot(rate_snapshot)
    return 3600 * (
        rate_snapshot["gpu_dollars_per_second"]
        + cpu_cores * rate_snapshot["cpu_dollars_per_core_second"]
        + memory_gib * rate_snapshot["memory_dollars_per_gib_second"]
    )


def point_path(results_root: Path, configuration: dict[str, object]) -> Path:
    """Keep workload, load, repeat, and all pinned settings in the key."""
    point_name = (
        f"{configuration['workload']}-c{configuration['concurrency']}"
        f"-r{configuration['repeat']}"
    )
    phase = "p3" if configuration["gpu"] == P3_GPU_NAME else "p1"
    return results_root / phase / configuration_hash(configuration) / f"{point_name}.json"


def point_guidellm_command(
    configuration: dict[str, object], report_path: Path, duration_seconds: int,
) -> list[str]:
    """Run one fixed-concurrency strategy against the local vLLM endpoint."""
    data_specification = (
        "kind=synthetic_text,"
        f"prompt_tokens={configuration['prompt_tokens']},"
        f"output_tokens={configuration['output_tokens']}"
    )
    if configuration["prefix_count"]:
        data_specification += (
            f",prefix_count={configuration['prefix_count']},"
            f"prefix_tokens={configuration['prefix_tokens']}"
        )
    return [
        "guidellm", "run",
        "--backend", (
            f"kind=openai_http,target={SERVER_URL},model={configuration['model']},"
            "stream=true,validate_backend=false"
        ),
        "--tokenizer", f"kind=huggingface_auto,model={configuration['model_path']}",
        "--profile", f"kind=concurrent,streams={configuration['concurrency']},warmup=0",
        "--constraint", f"kind=max_duration,seconds={duration_seconds}",
        "--data", data_specification,
        "--seed", "kind=static,value=42",
        "--metrics", "kind=generative,sample_size=0",
        "--output", f"kind=json,path={report_path}",
        "--disable-console-interactive",
    ]


def run_image_preflight() -> dict[str, object]:
    """Check the installed serving image and the exact GuideLLM runner options."""
    package_check = subprocess.run(
        ["/.uv/uv", "pip", "check", "--python", sys.executable],
        capture_output=True, text=True, timeout=60, check=False,
    )
    if package_check.returncode != 0:
        raise RuntimeError(
            "serving image package check failed: "
            f"{(package_check.stdout + package_check.stderr)[-2000:]}"
        )
    versions = {
        "vllm": metadata.version("vllm"),
        "guidellm": metadata.version("guidellm"),
        "transformers": metadata.version("transformers"),
    }
    if versions != {
        "vllm": VLLM_VERSION,
        "guidellm": GUIDELLM_VERSION,
        "transformers": TRANSFORMERS_VERSION,
    }:
        raise ValueError(f"serving image versions changed: {versions}")
    importlib.import_module("vllm")
    importlib.import_module("guidellm")
    help_result = subprocess.run(
        ["guidellm", "run", "--help"],
        capture_output=True, text=True, timeout=30, check=False,
    )
    if help_result.returncode != 0:
        raise RuntimeError(
            "GuideLLM run help failed: "
            f"{(help_result.stdout + help_result.stderr)[-2000:]}"
        )
    guide_options = sorted({
        token for token in point_guidellm_command(
            point_configuration("chat", 1, 0), Path("/tmp/preflight.json"),
            MEASURED_SECONDS,
        ) if token.startswith("--")
    })
    missing_options = [option for option in guide_options if option not in help_result.stdout]
    if missing_options:
        raise ValueError(f"GuideLLM CLI missing options: {missing_options}")
    return {
        "vllm_version": versions["vllm"],
        "guidellm_version": versions["guidellm"],
        "transformers_version": versions["transformers"],
        "package_check": package_check.stdout[-2000:],
        "verified_guide_options": guide_options,
        "guidellm_run_help_excerpt": help_result.stdout[:4000],
    }


def wait_for_health(process: subprocess.Popen[bytes]) -> float:
    """Wait for the local server while retaining time for request and cleanup."""
    started = time.monotonic()
    deadline = started + SERVER_STARTUP_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        exit_code = process.poll()
        if exit_code is not None:
            raise RuntimeError(f"vLLM exited before health check with code {exit_code}")
        try:
            with urlopen(f"{SERVER_URL}/health", timeout=2) as response:
                if response.status == 200:
                    return time.monotonic() - started
        except (URLError, TimeoutError):
            pass
        time.sleep(1)
    raise TimeoutError("vLLM did not become healthy within the smoke deadline")


def stream_chat_completion() -> tuple[float, float, list[str]]:
    """Return first content latency and raw server-sent events for one request."""
    request_body = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": "Reply with one word: ready"}],
        "temperature": 0,
        "max_tokens": 32,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": IS_THINKING_ENABLED},
    }
    request = Request(
        f"{SERVER_URL}/v1/chat/completions",
        data=json.dumps(request_body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    started = time.monotonic()
    first_content_seconds: float | None = None
    raw_events: list[str] = []
    has_done = False
    with urlopen(request, timeout=30) as response:
        if response.status != 200:
            raise RuntimeError(f"vLLM returned HTTP {response.status}")
        for raw_line in response:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            event = line.removeprefix("data: ")
            raw_events.append(line)
            if event == "[DONE]":
                has_done = True
                break
            payload = json.loads(event)
            if not isinstance(payload, dict):
                raise ValueError("vLLM emitted a non-object stream event")
            choices = payload.get("choices")
            if not isinstance(choices, list):
                raise ValueError("vLLM stream event has no choices array")
            if not choices:
                continue
            first_choice = choices[0]
            if not isinstance(first_choice, dict):
                raise ValueError("vLLM stream choice is not an object")
            delta = first_choice.get("delta")
            if not isinstance(delta, dict):
                raise ValueError("vLLM stream choice has no delta object")
            if first_content_seconds is None and (
                delta.get("content") or delta.get("reasoning_content")
            ):
                first_content_seconds = time.monotonic() - started
    if first_content_seconds is None or not has_done:
        raise ValueError("vLLM stream lacked content or completion marker")
    return first_content_seconds, time.monotonic() - started, raw_events


def read_metrics() -> str:
    """Capture real vLLM exposition without assuming metric names yet."""
    with urlopen(f"{SERVER_URL}/metrics", timeout=10) as response:
        if response.status != 200:
            raise RuntimeError(f"vLLM metrics returned HTTP {response.status}")
        snapshot = response.read().decode("utf-8")
    for line in snapshot.splitlines():
        if not line.startswith("vllm:"):
            continue
        sample_fields = (
            line.rpartition("}")[2].split()
            if "{" in line
            else line.split()[1:]
        )
        if len(sample_fields) not in (1, 2):
            continue
        try:
            if not math.isfinite(float(sample_fields[0])):
                continue
            if len(sample_fields) == 2:
                int(sample_fields[1])
        except ValueError:
            continue
        return snapshot
    raise ValueError("vLLM metrics snapshot has no vllm samples")


def stop_server(process: subprocess.Popen[bytes]) -> None:
    """Stop the process group started for this single smoke run."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def prometheus_values(snapshot: str, metric_names: tuple[str, ...]) -> dict[str, float | None]:
    """Sum a counter's labeled series or take the largest gauge series."""
    samples: dict[str, list[float]] = {name: [] for name in metric_names}
    for line in snapshot.splitlines():
        if not line or line.startswith("#"):
            continue
        sample_name = line.split("{", maxsplit=1)[0].split(" ", maxsplit=1)[0]
        if sample_name not in samples:
            continue
        sample_text = line.rpartition("}")[2] if "{" in line else line[len(sample_name):]
        try:
            sample = float(sample_text.split()[0])
        except (IndexError, ValueError) as error:
            raise ValueError(f"invalid metric sample: {sample_name}") from error
        if not math.isfinite(sample) or sample < 0:
            raise ValueError(f"invalid metric sample: {sample_name}")
        samples[sample_name].append(sample)
    is_counter = metric_names == COUNTER_NAMES
    return {
        name: (sum(values) if is_counter else max(values)) if values else None
        for name, values in samples.items()
    }


def metric_counter_deltas(before: str, after: str) -> dict[str, float | None]:
    """Attribute only counter increases inside the measured profile bracket."""
    before_values = prometheus_values(before, COUNTER_NAMES)
    after_values = prometheus_values(after, COUNTER_NAMES)
    deltas: dict[str, float | None] = {}
    for name in COUNTER_NAMES:
        start = before_values[name]
        end = after_values[name]
        if start is None or end is None:
            deltas[name] = None
        elif end < start:
            raise ValueError(f"metrics counter decreased during point: {name}")
        else:
            deltas[name] = end - start
    return deltas


def run_profile(
    command: list[str], log_path: Path, timeout_seconds: int,
    scrape_path: Path | None = None,
    gpu_path: Path | None = None,
) -> tuple[float, float, int]:
    """Bound GuideLLM and preserve measured-window vLLM and GPU samples."""
    scrape_failures = 0
    with log_path.open("wb") as log_file:
        process = subprocess.Popen(  # pylint: disable=consider-using-with
            command, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )
        started_unix = time.time()
        deadline = time.monotonic() + timeout_seconds
        try:
            with (scrape_path.open("a", encoding="utf-8") if scrape_path else open(
                os.devnull, "w", encoding="utf-8"
            )) as captures_file, (gpu_path.open("a", encoding="utf-8") if gpu_path else open(
                os.devnull, "w", encoding="utf-8"
            )) as gpu_file:
                while process.poll() is None:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("GuideLLM profile exceeded its deadline")
                    if scrape_path:
                        try:
                            snapshot = read_metrics()
                        except (URLError, TimeoutError, ConnectionError):
                            scrape_failures += 1
                        else:
                            captures_file.write(json.dumps({
                                "unix_time_seconds": time.time(), "prometheus": snapshot,
                            }) + "\n")
                            captures_file.flush()
                    if gpu_path:
                        gpu_file.write(json.dumps(collect_gpu_sample()) + "\n")
                        gpu_file.flush()
                    time.sleep(0.2 if scrape_path is None else 1)
            if process.returncode != 0:
                raise subprocess.CalledProcessError(process.returncode, command)
            return started_unix, time.time(), scrape_failures
        finally:
            if process.poll() is None:
                stop_server(process)
            else:
                process.wait(timeout=1)


def capture_metric(snapshot_path: Path, archive_path: Path) -> tuple[str, float]:
    """Persist an endpoint scrape with the timestamp used for the point bracket."""
    snapshot = read_metrics()
    captured_unix = time.time()
    snapshot_path.write_text(snapshot, encoding="utf-8")
    with archive_path.open("a", encoding="utf-8") as captures_file:
        captures_file.write(json.dumps({
            "unix_time_seconds": captured_unix, "prometheus": snapshot,
        }) + "\n")
    return snapshot, captured_unix


def raw_hashes(raw_directory: Path, gpu: str = GPU_NAME) -> dict[str, str]:
    """Bind every required artifact to the completion row."""
    return {
        name: hashlib.sha256((raw_directory / name).read_bytes()).hexdigest()
        for name in (P3_RAW_FILES if gpu == P3_GPU_NAME else RAW_FILES)
    }


def observed_a10_name() -> str:
    """Check the allocated device before the server starts."""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=15, check=True,
    )
    names = result.stdout.splitlines()
    if len(names) != 1 or names[0] not in P3_GPU_MODELS:
        raise ValueError(f"expected one A10 device, observed {names}")
    return names[0]


def gauge_peaks(archive: list[dict[str, object]]) -> dict[str, float | None]:
    """Recover the highest observed queue and cache gauges."""
    peaks: dict[str, float | None] = dict.fromkeys(GAUGE_NAMES)
    for capture in archive:
        snapshot = capture["prometheus"]
        if not isinstance(snapshot, str):
            raise ValueError("invalid metrics archive")
        for name, sample in prometheus_values(snapshot, GAUGE_NAMES).items():
            if sample is not None:
                peaks[name] = max(peaks[name] or 0, sample)
    return peaks


def p95_is_sufficient(parsed: dict[str, object]) -> bool:
    """Require more than one tail observation before reporting goodput."""
    return min(
        parsed["successful_requests"], parsed["ttft_sample_count"],
        parsed["itl_sample_count"],
    ) >= MIN_P95_SAMPLES


def validate_report_evidence(
    row: dict[str, object], raw_directory: Path, configuration: dict[str, object],
) -> None:
    """Recompute the benchmark and SLO summary from GuideLLM JSON."""
    report = json.loads((raw_directory / "measured.guidellm.json").read_text(
        encoding="utf-8"
    ))
    discard = json.loads((raw_directory / "discard.guidellm.json").read_text(
        encoding="utf-8"
    ))
    if (
        discard["metadata"]["guidellm_version"] != GUIDELLM_VERSION
        or discard["config"]["spec"]["profile"]["streams"] != [
            configuration["concurrency"]
        ]
        or discard["config"]["spec"]["profile"]["warmup"] != ZERO_WARMUP_PROFILE
        or discard["config"]["spec"]["constraints"][0]["seconds"] != DISCARD_SECONDS
    ):
        raise ValueError("discard profile mismatch")
    scenario = report["config"]["spec"]
    target_data = scenario["data"][0]
    expected_scenario = (
        (report["metadata"]["guidellm_version"], GUIDELLM_VERSION),
        (target_data["kind"], "synthetic_text"),
        (target_data["prompt_tokens"], configuration["prompt_tokens"]),
        (target_data["output_tokens"], configuration["output_tokens"]),
        (scenario["profile"]["streams"], [configuration["concurrency"]]),
        (scenario["profile"]["warmup"], ZERO_WARMUP_PROFILE),
        (scenario["constraints"][0]["seconds"], configuration["measured_seconds"]),
        (scenario["backend"]["model"], configuration["model"]),
        (scenario["tokenizer"]["model"], configuration["model_path"]),
    )
    if any(actual != expected for actual, expected in expected_scenario):
        raise ValueError("raw GuideLLM scenario mismatch")
    if (
        target_data.get("prefix_buckets") != ([{
            "bucket_weight": 100,
            "prefix_count": configuration["prefix_count"],
            "prefix_tokens": configuration["prefix_tokens"],
        }] if configuration["prefix_count"] else None)
        or target_data.get("prefix_count") is not None
        or target_data.get("prefix_tokens") is not None
    ):
        raise ValueError("raw GuideLLM prefix scenario mismatch")
    parsed = parse_guidellm_report(report)
    for field_name, reported_value in parsed.items():
        if row.get(field_name) != reported_value:
            raise ValueError(f"raw GuideLLM summary mismatch: {field_name}")
    if parsed["measured_duration_seconds"] < configuration["measured_seconds"] - 0.5:
        raise ValueError("GuideLLM measurement window was too short")
    total_requests = report["benchmarks"][0]["metrics"]["request_totals"]["total"]
    if row.get("total_requests") != total_requests:
        raise ValueError("raw request total mismatch")
    is_sufficient = p95_is_sufficient(parsed)
    if row.get("p95_evidence") != ("sufficient" if is_sufficient else "provisional"):
        raise ValueError("p95 evidence classification mismatch")
    expected_goodput = slo_goodput([parsed]) if is_sufficient else None
    if row.get("goodput_tokens_per_second") != expected_goodput:
        raise ValueError("goodput mismatch")
    expected_qualification = expected_goodput > 0 if is_sufficient else None
    if row.get("slo_qualified") != expected_qualification:
        raise ValueError("SLO qualification mismatch")


def validate_metrics_evidence(row: dict[str, object], raw_directory: Path) -> None:
    """Recompute start/end counter deltas and observed gauge peaks."""
    archive = [json.loads(line) for line in (raw_directory / "metrics.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()]
    before = (raw_directory / "metrics.before.prom").read_text(encoding="utf-8")
    after = (raw_directory / "metrics.after.prom").read_text(encoding="utf-8")
    if len(archive) < 2:
        raise ValueError("metrics bracket missing")
    if archive[0]["prometheus"] != before or archive[-1]["prometheus"] != after:
        raise ValueError("metrics bracket snapshots mismatch")
    if (
        archive[0]["unix_time_seconds"] > row["profile_started_unix"]
        or archive[-1]["unix_time_seconds"] < row["profile_ended_unix"]
    ):
        raise ValueError("metrics bracket timestamps mismatch")
    in_window = [
        capture for capture in archive[1:-1]
        if row["profile_started_unix"] <= capture["unix_time_seconds"]
        <= row["profile_ended_unix"]
    ]
    if not in_window:
        raise ValueError("no successful in-window metrics scrape")
    if not any(
        all(sample is not None for sample in prometheus_values(
            capture["prometheus"], GAUGE_NAMES
        ).values())
        for capture in in_window
    ):
        raise ValueError(f"required in-window metrics gauges missing: {GAUGE_NAMES}")
    for phase, snapshot in (
        ("before", before), ("after", after),
        ("in-window", in_window[0]["prometheus"]),
    ):
        missing = [
            name for name, sample in prometheus_values(snapshot, COUNTER_NAMES).items()
            if sample is None
        ]
        if missing:
            raise ValueError(f"required {phase} metrics counters missing: {missing}")
    if any(
        left["unix_time_seconds"] > right["unix_time_seconds"]
        for left, right in zip(archive, archive[1:])
    ):
        raise ValueError("metrics archive timestamps decreased")
    if row.get("counter_deltas") != metric_counter_deltas(before, after):
        raise ValueError("metrics counter deltas mismatch")
    if row.get("gauge_peaks") != gauge_peaks(archive):
        raise ValueError("metrics gauge peaks mismatch")


def validate_p3_evidence(
    row: dict[str, object], configuration: dict[str, object], raw_directory: Path,
) -> None:
    """Bind the priced A10 configuration to an observed physical device."""
    rates = json.loads((raw_directory / "rates.json").read_text(encoding="utf-8"))
    validate_rate_snapshot(rates)
    if row.get("rate_snapshot") != rates:
        raise ValueError("P3 rate snapshot evidence mismatch")
    if (configuration.get("cpu_cores") != P3_CPU_CORES
            or configuration.get("memory_gib") != P3_MEMORY_GIB):
        raise ValueError("P3 resource allocation mismatch")
    if row.get("all_in_compute_dollars_per_hour") != p3_all_in_hourly_dollars(
        rates, configuration["cpu_cores"],
        configuration["memory_gib"],
    ):
        raise ValueError("P3 all-in compute rate mismatch")
    hardware_name = json.loads((raw_directory / "hardware.json").read_text(
        encoding="utf-8"
    ))
    actual_gpu_name = row.get("actual_gpu_name")
    if actual_gpu_name not in P3_GPU_MODELS or hardware_name != {
        "actual_gpu_name": actual_gpu_name,
    }:
        raise ValueError("P3 hardware evidence mismatch")


def validate_point_row(row: dict[str, object], row_path: Path) -> None:
    """Reject a completion marker whose immutable raw bundle no longer agrees."""
    configuration = row.get("configuration")
    if not isinstance(configuration, dict) or point_path(
        row_path.parents[2], configuration
    ) != row_path:
        raise ValueError("point configuration/path mismatch")
    if row.get("config_hash") != configuration_hash(configuration):
        raise ValueError("point configuration hash mismatch")
    if (
        row.get("workload") != configuration["workload"]
        or row.get("target_concurrency") != configuration["concurrency"]
        or row.get("repeat") != configuration["repeat"]
        or row.get("target_prompt_tokens") != configuration["target_prompt_tokens"]
        or row.get("target_output_tokens") != configuration["output_tokens"]
    ):
        raise ValueError("point target mismatch")
    raw_relative = row.get("raw_directory")
    if not isinstance(raw_relative, str):
        raise ValueError("missing raw directory")
    raw_directory = (row_path.parent / raw_relative).resolve()
    if not raw_directory.is_relative_to((row_path.parent / "raw").resolve()):
        raise ValueError("raw directory escapes point")
    try:
        if configuration["gpu"] == P3_GPU_NAME:
            validate_p3_evidence(row, configuration, raw_directory)
        if row.get("raw_sha256") != raw_hashes(raw_directory, configuration["gpu"]):
            raise ValueError("raw artifact digest mismatch")
        if json.loads((raw_directory / "configuration.json").read_text(
            encoding="utf-8"
        )) != configuration:
            raise ValueError("raw configuration mismatch")
        validate_report_evidence(row, raw_directory, configuration)
        validate_metrics_evidence(row, raw_directory)
        report = json.loads((raw_directory / "measured.guidellm.json").read_text(
            encoding="utf-8"
        ))
        measured_start, measured_end = active_gpu_window(
            report, row["profile_started_unix"], row["profile_ended_unix"],
            configuration["measured_seconds"],
        )
        if row.get("gpu_telemetry") != summarize_gpu_samples(
            raw_directory / "gpu.jsonl", measured_start, measured_end,
        ):
            raise ValueError("GPU telemetry summary mismatch")
    except (KeyError, IndexError, TypeError, OSError, json.JSONDecodeError) as error:
        raise ValueError("incomplete or corrupt P1 raw evidence") from error


def existing_point(row_path: Path) -> dict[str, object] | None:
    """Return only a complete existing point; corruption blocks a paid rerun."""
    if not row_path.exists():
        return None
    try:
        row = json.loads(row_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("corrupt P1 completion row") from error
    if not isinstance(row, dict):
        raise ValueError("P1 completion row is not an object")
    validate_point_row(row, row_path)
    return row


def publish_point(row: dict[str, object], row_path: Path) -> None:
    """Create the marker once, after the raw Volume commit has completed."""
    row_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(row, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    temporary_path = row_path.with_name(f".{row_path.name}.{uuid4().hex}.tmp")
    try:
        with temporary_path.open("xb") as row_file:
            row_file.write(encoded)
            row_file.flush()
            os.fsync(row_file.fileno())
        os.link(temporary_path, row_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def run_smoke(model_path: Path, results_root: Path) -> dict[str, str | float | int]:
    """Write a small, uniquely named evidence bundle on a mounted Volume."""
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"pinned model snapshot is missing at {model_path}")
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    run_directory = results_root / "smoke" / run_id
    run_directory.mkdir(parents=True, exist_ok=False)
    log_path = run_directory / "server.log"
    started = time.monotonic()
    with (
        log_path.open("wb") as log_file,
        subprocess.Popen(
            vllm_command(model_path),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        ) as process,
    ):
        try:
            startup_seconds = wait_for_health(process)
            first_content_seconds, request_seconds, raw_events = stream_chat_completion()
            (run_directory / "stream.sse").write_text(
                "\n\n".join(raw_events) + "\n\n", encoding="utf-8"
            )
            metrics_snapshot = read_metrics()
            (run_directory / "metrics.prom").write_text(metrics_snapshot, encoding="utf-8")
        finally:
            stop_server(process)
    summary: dict[str, str | float | int] = {
        "run_id": run_id,
        "model": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "vllm_version": VLLM_VERSION,
        "gpu": GPU_NAME,
        "server_startup_seconds": startup_seconds,
        "first_content_seconds": first_content_seconds,
        "request_seconds": request_seconds,
        "container_execution_seconds": time.monotonic() - started,
        "stream_event_count": len(raw_events),
        "metrics_bytes": len(metrics_snapshot.encode("utf-8")),
    }
    temporary_summary = run_directory / "summary.json.tmp"
    temporary_summary.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary_summary.replace(run_directory / "summary.json")
    return summary


def capture_measured_profile(
    configuration: dict[str, object], raw_directory: Path,
) -> dict[str, object]:
    """Bracket exactly the recorded GuideLLM profile with vLLM scrapes."""
    archive_path = raw_directory / "metrics.jsonl"
    before, before_unix = capture_metric(raw_directory / "metrics.before.prom", archive_path)
    usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    duration = configuration["measured_seconds"]
    command = point_guidellm_command(
        configuration, raw_directory / "measured.guidellm.json", duration
    )
    profile_started, profile_ended, scrape_failures = run_profile(
        command, raw_directory / "measured.log", duration + 90, archive_path,
        raw_directory / "gpu.jsonl",
    )
    usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    after, after_unix = capture_metric(raw_directory / "metrics.after.prom", archive_path)
    return {
        "profile_started_unix": profile_started,
        "profile_ended_unix": profile_ended,
        "metrics_before_unix": before_unix,
        "metrics_after_unix": after_unix,
        "metrics_scrape_failures": scrape_failures,
        "counter_deltas": metric_counter_deltas(before, after),
        "generator_cpu_seconds": (
            usage_after.ru_utime + usage_after.ru_stime
            - usage_before.ru_utime - usage_before.ru_stime
        ),
    }


def execute_point_profiles(
    configuration: dict[str, object], raw_directory: Path,
) -> dict[str, object]:
    """Keep the discard and measured profile on one owned server process."""
    launched_unix = time.time()
    started = time.monotonic()
    with (raw_directory / "server.log").open("wb") as log_file:
        server = subprocess.Popen(  # pylint: disable=consider-using-with
            configuration["server_command"],
            stdout=log_file, stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )
        try:
            readiness_seconds = wait_for_health(server)
            discard_command = point_guidellm_command(
                configuration, raw_directory / "discard.guidellm.json", DISCARD_SECONDS
            )
            run_profile(discard_command, raw_directory / "discard.log", 90)
            capture = capture_measured_profile(configuration, raw_directory)
        finally:
            stop_server(server)
    return {
        **capture,
        "server_launched_unix": launched_unix,
        "server_readiness_seconds": readiness_seconds,
        "point_wall_seconds": time.monotonic() - started,
    }


def build_point_row(
    configuration: dict[str, object], row_path: Path, raw_directory: Path,
    capture: dict[str, object], attempt_id: str,
) -> dict[str, object]:
    """Summarize raw evidence while withholding thin p95 goodput claims."""
    report = json.loads((raw_directory / "measured.guidellm.json").read_text(
        encoding="utf-8"
    ))
    parsed = parse_guidellm_report(report)
    archive = [json.loads(line) for line in (raw_directory / "metrics.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()]
    measured_start, measured_end = active_gpu_window(
        report, capture["profile_started_unix"], capture["profile_ended_unix"],
        configuration["measured_seconds"],
    )
    is_sufficient = p95_is_sufficient(parsed)
    rates = (json.loads((raw_directory / "rates.json").read_text(encoding="utf-8"))
             if configuration["gpu"] == P3_GPU_NAME else None)
    return {
        "configuration": configuration,
        "config_hash": configuration_hash(configuration),
        "point_name": row_path.stem,
        "workload": configuration["workload"],
        "target_concurrency": configuration["concurrency"],
        "repeat": configuration["repeat"],
        "target_prompt_tokens": configuration["target_prompt_tokens"],
        "target_output_tokens": configuration["output_tokens"],
        "attempt_id": attempt_id,
        "raw_directory": str(raw_directory.relative_to(row_path.parent)),
        "raw_sha256": raw_hashes(raw_directory, configuration["gpu"]),
        "gauge_peaks": gauge_peaks(archive),
        "gpu_telemetry": summarize_gpu_samples(
            raw_directory / "gpu.jsonl", measured_start, measured_end,
        ),
        "total_requests": report["benchmarks"][0]["metrics"]["request_totals"]["total"],
        "p95_evidence": "sufficient" if is_sufficient else "provisional",
        "goodput_tokens_per_second": slo_goodput([parsed]) if is_sufficient else None,
        "slo_qualified": slo_goodput([parsed]) > 0 if is_sufficient else None,
        "cost_dollars_per_million_output_tokens": None,
        **({"rate_snapshot": rates,
            "all_in_compute_dollars_per_hour": p3_all_in_hourly_dollars(rates)}
           if rates is not None else {}),
        **capture,
        **parsed,
    }


def run_benchmark_point(
    configuration: dict[str, object], model_path: Path, results_root: Path,
    volume: modal.Volume, rate_snapshot: dict[str, object] | None = None,
) -> dict[str, object]:
    """Run one discarded profile and one bounded measured point."""
    if configuration["gpu"] == P3_GPU_NAME:
        validate_rate_snapshot(rate_snapshot)
    volume.reload()
    row_path = point_path(results_root, configuration)
    previous = existing_point(row_path)
    if previous is not None:
        return previous
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"pinned model snapshot is missing at {model_path}")
    attempt_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex}"
    raw_directory = row_path.parent / "raw" / f"{row_path.stem}-{attempt_id}"
    raw_directory.mkdir(parents=True, exist_ok=False)
    if configuration["gpu"] == P3_GPU_NAME:
        hardware_name = observed_a10_name()
        (raw_directory / "hardware.json").write_text(
            json.dumps({"actual_gpu_name": hardware_name}) + "\n", encoding="utf-8"
        )
        (raw_directory / "rates.json").write_text(
            json.dumps(rate_snapshot, sort_keys=True) + "\n", encoding="utf-8"
        )
    (raw_directory / "configuration.json").write_text(
        json.dumps(configuration, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    capture = execute_point_profiles(configuration, raw_directory)
    if configuration["gpu"] == P3_GPU_NAME:
        capture["actual_gpu_name"] = hardware_name
    row = build_point_row(configuration, row_path, raw_directory, capture, attempt_id)
    validate_point_row(row, row_path)
    volume.commit()
    previous = existing_point(row_path)
    if previous is not None:
        return previous
    publish_point(row, row_path)
    volume.commit()
    return row


@app.function(
    image=download_image,
    cpu=1,
    memory=2048,
    volumes={str(MODEL_MOUNT): model_volume},
    timeout=1800,
    min_containers=0,
    max_containers=1,
    scaledown_window=5,
)
def stage_weights(model_format: str = "bf16") -> None:
    """Download on a CPU worker so model files never touch the Mac or paid GPU."""
    model_name, revision, model_path = model_spec(model_format)
    hub = importlib.import_module("huggingface_hub")
    hub.snapshot_download(
        repo_id=model_name,
        revision=revision,
        local_dir=str(model_path),
    )
    model_volume.commit()


@app.function(
    image=serving_image,
    cpu=1,
    memory=4096,
    timeout=180,
    min_containers=0,
    max_containers=1,
    scaledown_window=5,
)
def image_preflight() -> dict[str, object]:
    """Verify the remote serving image without an L4 or model mount."""
    return run_image_preflight()


@app.function(
    image=serving_image,
    gpu=GPU_NAME,
    cpu=4,
    memory=16384,
    volumes={str(MODEL_MOUNT): model_volume, str(RESULTS_MOUNT): results_volume},
    timeout=GPU_FUNCTION_TIMEOUT_SECONDS,
    min_containers=0,
    max_containers=1,
    scaledown_window=5,
)
def smoke_l4() -> dict[str, str | float | int]:
    """Run one local-only vLLM request and persist the raw smoke evidence."""
    try:
        return run_smoke(MODEL_PATH, RESULTS_MOUNT)
    finally:
        results_volume.commit()


@app.function(
    image=serving_image,
    gpu=GPU_NAME,
    cpu=4,
    memory=16384,
    volumes={str(MODEL_MOUNT): model_volume, str(RESULTS_MOUNT): results_volume},
    timeout=POINT_FUNCTION_TIMEOUT_SECONDS,
    min_containers=0,
    max_containers=1,
    scaledown_window=5,
)
def benchmark_point(  # pylint: disable=too-many-arguments
    workload: str = "chat", concurrency: int = 1, repeat: int = 0,
    model_format: str = "bf16", setting: str = "baseline",
    *, measured_seconds: int = MEASURED_SECONDS) -> dict[str, object]:
    """Execute one resumable point; no local weights or exposed server."""
    try:
        configuration = point_configuration(
            workload, concurrency, repeat, model_format, setting,
            measured_seconds=measured_seconds)
        return run_benchmark_point(
            configuration, Path(str(configuration["model_path"])),
            RESULTS_MOUNT, results_volume
        )
    except Exception:  # pylint: disable=broad-exception-caught
        results_volume.commit()
        raise


@p3_app.function(
    image=serving_image,
    gpu=P3_GPU_NAME,
    cpu=P3_CPU_CORES,
    memory=P3_MEMORY_GIB * 1024,
    volumes={str(MODEL_MOUNT): model_volume, str(RESULTS_MOUNT): results_volume},
    timeout=POINT_FUNCTION_TIMEOUT_SECONDS,
    min_containers=0,
    max_containers=1,
    scaledown_window=5,
)
def benchmark_a10(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    workload: str, concurrency: int, repeat: int, model_format: str,
    measured_seconds: int, rate_snapshot: dict[str, object],
) -> dict[str, object]:
    """Run one P3 point on an A10 with explicit price and hardware evidence."""
    try:
        validate_rate_snapshot(rate_snapshot)
        configuration = point_configuration(
            workload, concurrency, repeat, model_format,
            measured_seconds=measured_seconds, gpu=P3_GPU_NAME,
        )
        return run_benchmark_point(
            configuration, Path(str(configuration["model_path"])),
            RESULTS_MOUNT, results_volume, rate_snapshot,
        )
    except Exception:  # pylint: disable=broad-exception-caught
        results_volume.commit()
        raise
