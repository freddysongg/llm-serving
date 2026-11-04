"""Run and record a local GuideLLM benchmark against the inference simulator."""

import argparse
import hashlib
import json
import math
import os
import resource
import subprocess
import tempfile
import time
from importlib import metadata
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from http.client import RemoteDisconnected
from pathlib import Path
from typing import Iterator, Literal
from urllib.error import URLError
from urllib.request import urlopen

TTFT_SLO_SECONDS = 3.0
ITL_SLO_SECONDS = 0.150
SIMULATOR_IMAGE = "llm-d-inference-sim:v1.0.0-local"
MODEL_NAME = "Qwen/Qwen3-8B"
WORKLOAD_TOKENS = {"chat": (512, 256), "rag": (3_000, 200)}
STREAM_COUNTS = (1, 2, 4, 8)
WARMUP_SECONDS = 2
SIMULATOR_FLAGS = (
    "--model=Qwen/Qwen3-8B", "--max-model-len=4096",
    "--latency-calculator=per-token", "--prefill-overhead=50ms",
    "--prefill-time-per-token=500us", "--inter-token-latency=20ms",
    "--time-factor-under-load=2", "--seed=42",
)
Workload = Literal["chat", "rag"]
RESULT_TEXT_FIELDS = (
    "config_hash", "point_name", "run_id", "guidellm_run_id", "guidellm_version",
    "workload", "raw_guidellm_report", "raw_metrics_snapshot", "raw_metrics_scrapes",
    "guidellm_log",
)
RESULT_COUNT_FIELDS = (
    "successful_requests", "errored_requests", "incomplete_requests", "total_requests",
    "target_concurrency", "target_prompt_tokens", "target_output_tokens",
    "request_total_prompt_tokens", "request_total_output_tokens",
    "ttft_sample_count", "itl_sample_count", "metrics_scrape_failures",
)
RESULT_METRIC_FIELDS = (
    "ttft_p50_seconds", "ttft_p95_seconds", "itl_p50_seconds", "itl_p95_seconds",
    "output_tokens_per_second", "goodput_tokens_per_second",
    "measured_duration_seconds", "warmup_duration_seconds", "generator_cpu_seconds",
)
RESULT_OPTIONAL_METRIC_FIELDS = (
    "metrics_peak_waiting_requests", "metrics_peak_running_requests",
    "metrics_peak_kv_cache_usage_fraction", "cost_dollars_per_million_output_tokens",
)
RESULT_ARTIFACT_SUFFIXES = {
    "raw_guidellm_report": ".guidellm.json",
    "raw_metrics_snapshot": ".prom",
    "raw_metrics_scrapes": ".metrics.jsonl",
    "guidellm_log": ".log",
}
PEAK_METRICS = {
    "metrics_peak_waiting_requests": "vllm:num_requests_waiting",
    "metrics_peak_running_requests": "vllm:num_requests_running",
    "metrics_peak_kv_cache_usage_fraction": "vllm:kv_cache_usage_perc",
}
REQUIRED_RESULT_FIELDS = frozenset(
    (*RESULT_TEXT_FIELDS, *RESULT_COUNT_FIELDS, *RESULT_METRIC_FIELDS,
     *RESULT_OPTIONAL_METRIC_FIELDS, "configuration", "slo_qualified")
)


def configuration_hash(configuration: Mapping[str, object]) -> str:
    """Hash the exact configuration used for a benchmark curve."""
    encoded_configuration = json.dumps(
        configuration, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded_configuration).hexdigest()


def dollars_per_million_output_tokens(
    hourly_cost_dollars: float, output_tokens_per_second: float
) -> float:
    """Estimate steady-state compute cost at an observed output rate."""
    if not math.isfinite(hourly_cost_dollars) or hourly_cost_dollars < 0:
        raise ValueError("hourly cost must be finite and nonnegative")
    if not math.isfinite(output_tokens_per_second) or output_tokens_per_second <= 0:
        raise ValueError("output token rate must be finite and positive")
    return hourly_cost_dollars * 1_000_000 / (3_600 * output_tokens_per_second)


def slo_goodput(curve_points: Iterable[Mapping[str, float]]) -> float:
    """Return the fastest measured point satisfying both latency limits."""
    best_output_rate = 0.0
    for curve_point in curve_points:
        ttft_p95_seconds = curve_point["ttft_p95_seconds"]
        itl_p95_seconds = curve_point["itl_p95_seconds"]
        output_tokens_per_second = curve_point["output_tokens_per_second"]
        if any(
            not math.isfinite(metric) or metric < 0
            for metric in (ttft_p95_seconds, itl_p95_seconds, output_tokens_per_second)
        ):
            raise ValueError("curve metrics must be finite and nonnegative")
        if ttft_p95_seconds <= TTFT_SLO_SECONDS and itl_p95_seconds <= ITL_SLO_SECONDS:
            best_output_rate = max(best_output_rate, output_tokens_per_second)
    return best_output_rate


def result_path(results_directory: Path, config_hash: str, point_name: str) -> Path:
    """Map a configuration and point to one result file."""
    if (
        config_hash in {"", ".", ".."}
        or point_name in {"", ".", ".."}
        or Path(config_hash).name != config_hash
        or Path(point_name).name != point_name
    ):
        raise ValueError("result keys must be path components")
    return results_directory / config_hash / f"{point_name}.json"


def is_nonnegative_number(candidate: object) -> bool:
    """Accept finite JSON numbers while excluding booleans."""
    return (
        isinstance(candidate, (int, float))
        and not isinstance(candidate, bool)
        and math.isfinite(candidate)
        and candidate >= 0
    )


def validate_result_field_types(result_row: Mapping[str, object]) -> None:
    """Check the required row fields against their JSON value types."""
    for field_name in RESULT_TEXT_FIELDS:
        if not isinstance(result_row[field_name], str) or not result_row[field_name]:
            raise ValueError(f"invalid result field: {field_name}")
    for field_name in RESULT_COUNT_FIELDS:
        if (
            not isinstance(result_row[field_name], int)
            or isinstance(result_row[field_name], bool)
            or result_row[field_name] < 0
        ):
            raise ValueError(f"invalid result field: {field_name}")
    for field_name in RESULT_METRIC_FIELDS:
        if not is_nonnegative_number(result_row[field_name]):
            raise ValueError(f"invalid result field: {field_name}")
    for field_name in RESULT_OPTIONAL_METRIC_FIELDS:
        if result_row[field_name] is not None and not is_nonnegative_number(result_row[field_name]):
            raise ValueError(f"invalid result field: {field_name}")


def validate_result_artifacts(
    result_row: Mapping[str, object], path: Path,
) -> dict[str, Path]:
    """Keep raw captures tied to the same result point and directory."""
    result_directory = path.parent.resolve()
    artifact_paths = {}
    for field_name, suffix in RESULT_ARTIFACT_SUFFIXES.items():
        declared_path = Path(result_row[field_name])
        actual_path = (
            declared_path if declared_path.is_absolute() else path.parent / declared_path
        ).resolve()
        expected_path = (path.parent / "raw" / f"{path.stem}{suffix}").resolve()
        if (
            actual_path != expected_path
            or not actual_path.is_relative_to(result_directory)
            or not actual_path.is_file()
        ):
            raise ValueError(f"invalid or missing raw artifact: {field_name}")
        artifact_paths[field_name] = actual_path
    return artifact_paths


def validate_result_provenance(
    result_row: Mapping[str, object], artifacts: Mapping[str, Path],
) -> None:
    """Reconcile stored summaries with their GuideLLM and metrics captures."""
    report = json.loads(artifacts["raw_guidellm_report"].read_text(encoding="utf-8"))
    for field_name, reported_value in parse_guidellm_report(report).items():
        if result_row[field_name] != reported_value:
            raise ValueError(f"raw GuideLLM report mismatch: {field_name}")
    scenario = report["config"]["spec"]
    datasets = scenario["data"]
    if (
        not isinstance(datasets, list)
        or len(datasets) != 1
        or datasets[0]["kind"] != "synthetic_text"
    ):
        raise ValueError("raw GuideLLM report mismatch: workload")
    for field_name in ("prompt_tokens", "output_tokens"):
        if datasets[0][field_name] != result_row[f"target_{field_name}"]:
            raise ValueError(f"raw GuideLLM report mismatch: target_{field_name}")
    configuration = result_row["configuration"]
    if (
        scenario["backend"]["kind"] != "openai_http"
        or scenario["tokenizer"]["kind"] != "huggingface_auto"
        or scenario["backend"]["model"] != configuration["model"]
        or scenario["tokenizer"]["model"] != configuration["model"]
        or scenario["seed"] != {"kind": "static", "value": configuration["seed"]}
    ):
        raise ValueError("raw GuideLLM report mismatch: scenario configuration")
    if (
        scenario["profile"]["kind"] != "concurrent"
        or scenario["metrics"]["kind"] != "generative"
        or scenario["profile"]["streams"] != [result_row["target_concurrency"]]
        or scenario["profile"]["warmup"]["value"] != configuration["warmup_seconds"]
    ):
        raise ValueError("raw GuideLLM report mismatch: scenario configuration")
    constraints = scenario["constraints"]
    if (
        len(constraints) != 1
        or constraints[0]["kind"] != "max_duration"
        or constraints[0]["seconds"] != (
            configuration["duration_seconds"] + configuration["warmup_seconds"]
        )
    ):
        raise ValueError("raw GuideLLM report mismatch: scenario configuration")
    reported_streams = report["benchmarks"][0]["config"]["strategy"]["streams"]
    if (
        report["benchmarks"][0]["config"]["strategy"]["type_"] != "concurrent"
        or not isinstance(reported_streams, int)
        or isinstance(reported_streams, bool)
        or reported_streams != result_row["target_concurrency"]
    ):
        raise ValueError("raw GuideLLM report mismatch: target_concurrency")
    peaks, last_snapshot = parse_metrics_archive(artifacts["raw_metrics_scrapes"])
    if artifacts["raw_metrics_snapshot"].read_text(encoding="utf-8") != last_snapshot:
        raise ValueError("final metrics snapshot differs from scrape archive")
    for field_name, metric_name in PEAK_METRICS.items():
        if result_row[field_name] != peaks[metric_name]:
            raise ValueError(f"metrics archive peak mismatch: {field_name}")


def validate_result_row(
    result_row: Mapping[str, object], config_hash: str, point_name: str, path: Path,
) -> None:
    """Enforce the one complete row contract for writes and resume."""
    if path != result_path(path.parent.parent, config_hash, point_name):
        raise ValueError("result path does not match row keys")
    if not isinstance(result_row, Mapping):
        raise ValueError("result must be an object")
    if result_row.get("config_hash") != config_hash or result_row.get("point_name") != point_name:
        raise ValueError("result key mismatch")
    if missing_fields := REQUIRED_RESULT_FIELDS - result_row.keys():
        raise ValueError(f"result lacks required fields: {sorted(missing_fields)}")
    validate_result_field_types(result_row)
    configuration = result_row["configuration"]
    if not isinstance(configuration, Mapping) or configuration_hash(configuration) != config_hash:
        raise ValueError("result configuration/hash mismatch")
    if result_row["guidellm_version"] != configuration.get("guidellm_version"):
        raise ValueError("result GuideLLM version mismatch")
    if (
        result_row["workload"] not in WORKLOAD_TOKENS
        or point_name != f"{result_row['workload']}-{result_row['target_concurrency']}"
        or result_row["run_id"] != result_row["guidellm_run_id"]
        or (result_row["target_prompt_tokens"], result_row["target_output_tokens"])
        != WORKLOAD_TOKENS[result_row["workload"]]
    ):
        raise ValueError("result point identity mismatch")
    if (
        result_row["target_concurrency"] == 0
        or result_row["total_requests"] == 0
        or result_row["total_requests"] != sum(
            result_row[field_name]
            for field_name in ("successful_requests", "errored_requests", "incomplete_requests")
        )
        or result_row["ttft_sample_count"] == 0
        or result_row["itl_sample_count"] == 0
    ):
        raise ValueError("result counts or latency summaries are inconsistent")
    if (
        result_row["measured_duration_seconds"] == 0
        or result_row["ttft_p50_seconds"] > result_row["ttft_p95_seconds"]
        or result_row["itl_p50_seconds"] > result_row["itl_p95_seconds"]
    ):
        raise ValueError("result counts or latency summaries are inconsistent")
    is_qualified = (
        result_row["ttft_p95_seconds"] <= TTFT_SLO_SECONDS
        and result_row["itl_p95_seconds"] <= ITL_SLO_SECONDS
    )
    if (
        result_row["slo_qualified"] is not is_qualified
        or result_row["goodput_tokens_per_second"]
        != (result_row["output_tokens_per_second"] if is_qualified else 0)
    ):
        raise ValueError("result goodput is inconsistent with latency SLO")
    validate_result_provenance(result_row, validate_result_artifacts(result_row, path))


def has_recorded_result(path: Path, config_hash: str, point_name: str) -> bool:
    """Treat an existing valid row as a completed sweep point."""
    if not path.exists():
        return False
    validate_result_row(
        json.loads(path.read_text(encoding="utf-8")), config_hash, point_name, path
    )
    return True


def write_result(path: Path, result_row: Mapping[str, object]) -> bool:
    """Persist a point atomically, skipping a row that was already recorded."""
    config_hash = path.parent.name
    point_name = path.stem
    validate_result_row(result_row, config_hash, point_name, path)
    if has_recorded_result(path, config_hash, point_name):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(result_row, temporary_file, allow_nan=False, sort_keys=True)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return True


def wait_for_simulator(base_url: str, timeout_seconds: float = 30.0) -> None:
    """Wait for the simulator's documented readiness endpoint."""
    deadline = time.monotonic() + timeout_seconds
    last_error: URLError | RemoteDisconnected | ConnectionResetError | None = None
    while time.monotonic() < deadline:
        try:
            with urlopen(f"{base_url}/health/ready", timeout=2) as response:
                if response.status == 200:
                    with urlopen(f"{base_url}/metrics", timeout=2) as metrics_response:
                        if metrics_response.status == 200:
                            return
        except (URLError, RemoteDisconnected, ConnectionResetError) as error:
            last_error = error
        time.sleep(0.25)
    raise TimeoutError("simulator did not become ready") from last_error


def read_metrics_snapshot(base_url: str) -> str:
    """Capture the simulator's Prometheus metrics without interpreting them."""
    with urlopen(f"{base_url}/metrics", timeout=5) as response:
        return response.read().decode("utf-8")


def metric_sample(snapshot: str, metric_name: str) -> float | None:
    """Read one simulator gauge from a Prometheus exposition snapshot."""
    samples = []
    for line in snapshot.splitlines():
        if line.startswith(f"{metric_name}{{") or line.startswith(f"{metric_name} "):
            samples.append(float(line.rsplit(" ", maxsplit=1)[1]))
    return max(samples) if samples else None


def update_metric_peaks(
    peaks: Mapping[str, float | None], snapshot: str,
) -> dict[str, float | None]:
    """Return gauge maxima after one captured Prometheus snapshot."""
    updated_peaks = dict(peaks)
    for metric_name, previous_peak in peaks.items():
        sample = metric_sample(snapshot, metric_name)
        if sample is not None:
            updated_peaks[metric_name] = max(previous_peak or 0.0, sample)
    return updated_peaks


def parse_metrics_archive(path: Path) -> tuple[dict[str, float | None], str]:
    """Replay timestamped scrapes to recover peaks and the final snapshot."""
    peaks: dict[str, float | None] = dict.fromkeys(PEAK_METRICS.values())
    last_snapshot = ""
    with path.open("r", encoding="utf-8") as captures_file:
        for line in captures_file:
            capture = json.loads(line)
            if (
                not isinstance(capture, dict)
                or not is_nonnegative_number(capture.get("unix_time_seconds"))
                or not isinstance(capture.get("prometheus"), str)
                or not capture["prometheus"]
            ):
                raise ValueError("invalid metrics archive capture")
            last_snapshot = capture["prometheus"]
            peaks = update_metric_peaks(peaks, last_snapshot)
    if not last_snapshot:
        raise ValueError("metrics archive has no successful scrapes")
    return peaks, last_snapshot


def parse_guidellm_report(report: Mapping[str, object]) -> dict[str, object]:
    """Keep measured-window rates distinct from request-total token counts."""
    benchmarks = report["benchmarks"]
    if report["metadata"]["guidellm_version"] != metadata.version("guidellm"):
        raise ValueError("GuideLLM report version differs from installed tool")
    if not isinstance(benchmarks, list) or len(benchmarks) != 1:
        raise ValueError("expected one GuideLLM benchmark per point")
    benchmark = benchmarks[0]
    metrics = benchmark["metrics"]
    request_totals = metrics["request_totals"]
    if request_totals["total"] < 1:
        raise ValueError("benchmark produced no requests")
    latency_fields = {
        "ttft": "time_to_first_token_ms",
        "itl": "inter_token_latency_ms",
    }
    parsed: dict[str, object] = {
        "guidellm_version": report["metadata"]["guidellm_version"],
        "guidellm_run_id": benchmark["config"]["run_id"],
        "measured_duration_seconds": benchmark["duration"],
        "warmup_duration_seconds": benchmark["warmup_duration"],
        "successful_requests": request_totals["successful"],
        "errored_requests": request_totals["errored"],
        "incomplete_requests": request_totals["incomplete"],
        "output_tokens_per_second": metrics["output_tokens_per_second"]["total"]["mean"],
        "request_total_prompt_tokens": round(
            metrics["prompt_token_count"]["total"]["total_sum"]
        ),
        "request_total_output_tokens": round(
            metrics["output_token_count"]["total"]["total_sum"]
        ),
    }
    for prefix, metric_name in latency_fields.items():
        measured_samples = metrics[metric_name]["total"]
        if measured_samples["count"] < 1:
            raise ValueError(f"no measured {prefix} samples")
        parsed[f"{prefix}_p50_seconds"] = measured_samples["percentiles"]["p50"] / 1_000
        parsed[f"{prefix}_p95_seconds"] = measured_samples["percentiles"]["p95"] / 1_000
        parsed[f"{prefix}_sample_count"] = measured_samples["count"]
    if parsed["measured_duration_seconds"] <= 0:
        raise ValueError("benchmark has no measurement window")
    if (
        not math.isfinite(parsed["output_tokens_per_second"])
        or parsed["output_tokens_per_second"] < 0
    ):
        raise ValueError("invalid output token rate")
    return parsed


def guidellm_command(
    base_url: str, workload: Workload, stream_count: int,
    duration_seconds: int, report_path: Path,
) -> list[str]:
    """Build one independently resumable GuideLLM concurrency point."""
    if workload not in WORKLOAD_TOKENS:
        raise ValueError(f"unknown workload: {workload}")
    if stream_count < 1 or duration_seconds < 1:
        raise ValueError("streams and duration must be positive")
    prompt_tokens, output_tokens = WORKLOAD_TOKENS[workload]
    return [
        "guidellm", "run",
        "--backend", (
            f"kind=openai_http,target={base_url},model={MODEL_NAME},validate_backend=false"
        ),
        "--tokenizer", f"kind=huggingface_auto,model={MODEL_NAME}",
        "--profile", (
            f"kind=concurrent,streams={stream_count},warmup={WARMUP_SECONDS}"
        ),
        "--constraint", f"kind=max_duration,seconds={duration_seconds + WARMUP_SECONDS}",
        "--data", (
            f"kind=synthetic_text,prompt_tokens={prompt_tokens},output_tokens={output_tokens}"
        ),
        "--seed", "kind=static,value=42",
        "--metrics", "kind=generative,sample_size=0",
        "--output", f"kind=json,path={report_path}",
        "--disable-console-interactive",
    ]


def observe_metrics(
    base_url: str, process: subprocess.Popen, captures_path: Path,
) -> tuple[dict[str, float | None], str, int]:
    """Persist each successful scrape while tracking the peak simulator gauges."""
    peaks: dict[str, float | None] = dict.fromkeys(PEAK_METRICS.values())
    last_snapshot = ""
    scrape_failures = 0
    with captures_path.open("w", encoding="utf-8") as captures_file:
        while True:
            try:
                snapshot = read_metrics_snapshot(base_url)
            except (URLError, RemoteDisconnected, ConnectionResetError, TimeoutError):
                scrape_failures += 1
            else:
                last_snapshot = snapshot
                captures_file.write(json.dumps({
                    "unix_time_seconds": time.time(), "prometheus": snapshot,
                }) + "\n")
                peaks = update_metric_peaks(peaks, snapshot)
            if process.poll() is not None:
                break
            time.sleep(1)
    if not last_snapshot:
        raise RuntimeError("all simulator metric scrapes failed")
    return peaks, last_snapshot, scrape_failures


def run_guidellm_point(
    base_url: str, workload: Workload, stream_count: int,
    duration_seconds: int, raw_directory: Path,
) -> dict[str, object]:
    """Run one profile while sampling the simulator's queue and cache gauges."""
    raw_directory.mkdir(parents=True, exist_ok=True)
    point_name = f"{workload}-{stream_count}"
    artifacts = {
        "report": raw_directory / f"{point_name}.guidellm.json",
        "log": raw_directory / f"{point_name}.log",
        "metrics": raw_directory / f"{point_name}.prom",
        "scrapes": raw_directory / f"{point_name}.metrics.jsonl",
    }
    before_usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    command = guidellm_command(
        base_url, workload, stream_count, duration_seconds, artifacts["report"]
    )
    with artifacts["log"].open("w", encoding="utf-8") as log_file:
        with subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT) as process:
            try:
                peaks, final_snapshot, scrape_failures = observe_metrics(
                    base_url, process, artifacts["scrapes"]
                )
            finally:
                if process.poll() is None:
                    process.terminate()
        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, command)
    artifacts["metrics"].write_text(final_snapshot, encoding="utf-8")
    after_usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return parse_guidellm_report(
        json.loads(artifacts["report"].read_text(encoding="utf-8"))
    ) | {
        "generator_cpu_seconds": (
            after_usage.ru_utime + after_usage.ru_stime
            - before_usage.ru_utime - before_usage.ru_stime
        ),
        "metrics_peak_waiting_requests": peaks["vllm:num_requests_waiting"],
        "metrics_peak_running_requests": peaks["vllm:num_requests_running"],
        "metrics_peak_kv_cache_usage_fraction": peaks["vllm:kv_cache_usage_perc"],
        "metrics_scrape_failures": scrape_failures,
        "raw_guidellm_report": str(artifacts["report"].relative_to(raw_directory.parent)),
        "raw_metrics_snapshot": str(artifacts["metrics"].relative_to(raw_directory.parent)),
        "raw_metrics_scrapes": str(artifacts["scrapes"].relative_to(raw_directory.parent)),
        "guidellm_log": str(artifacts["log"].relative_to(raw_directory.parent)),
    }


@contextmanager
def run_simulator() -> Iterator[str]:
    """Start a local simulator and stop only the container this call created."""
    started_container = subprocess.run(
        [
            "docker", "run", "--rm", "--detach", "--pull=never",
            "--publish", "127.0.0.1::8000", SIMULATOR_IMAGE,
            *SIMULATOR_FLAGS,
        ],
        check=True, capture_output=True, text=True,
    )
    container_id = started_container.stdout.strip()
    if not container_id:
        raise ValueError("Docker did not return a container ID")
    try:
        mapped_port = subprocess.run(
            ["docker", "port", container_id, "8000/tcp"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        if not mapped_port.startswith("127.0.0.1:"):
            raise ValueError(f"unexpected Docker port mapping: {mapped_port}")
        host_port = int(mapped_port.removeprefix("127.0.0.1:"))
        if not 0 < host_port < 65536:
            raise ValueError(f"invalid Docker port mapping: {mapped_port}")
        base_url = f"http://127.0.0.1:{host_port}"
        wait_for_simulator(base_url)
        yield base_url
    finally:
        subprocess.run(
            ["docker", "stop", container_id],
            check=True, capture_output=True, text=True,
        )


def load_curve(results_directory: Path, config_hash: str, workload: Workload) -> list[dict]:
    """Load completed points for one workload in increasing concurrency order."""
    rows = []
    for stream_count in STREAM_COUNTS:
        point_name = f"{workload}-{stream_count}"
        path = result_path(results_directory, config_hash, point_name)
        if has_recorded_result(path, config_hash, point_name):
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    return rows


def plot_curve(results_directory: Path, config_hash: str, workload: Workload) -> None:
    """Plot measured throughput, SLO latencies, and failed-request rate."""
    rows = load_curve(results_directory, config_hash, workload)
    if not rows:
        return
    import matplotlib  # pylint: disable=import-outside-toplevel

    matplotlib.use("Agg")
    from matplotlib import pyplot  # pylint: disable=import-outside-toplevel

    streams = [row["target_concurrency"] for row in rows]
    figure, axes = pyplot.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    throughput_ax, ttft_ax, itl_ax, errors_ax = axes.flat
    throughput_ax.plot(streams, [row["output_tokens_per_second"] for row in rows], marker="o")
    throughput_ax.axhline(
        slo_goodput(rows),
        color="green", linestyle="--", label="SLO goodput",
    )
    throughput_ax.set_ylabel("Output tokens/s")
    throughput_ax.legend()
    ttft_ax.plot(streams, [row["ttft_p95_seconds"] for row in rows], marker="o")
    ttft_ax.axhline(TTFT_SLO_SECONDS, color="red", linestyle="--")
    ttft_ax.set_ylabel("p95 TTFT (s)")
    itl_ax.plot(streams, [row["itl_p95_seconds"] * 1_000 for row in rows], marker="o")
    itl_ax.axhline(ITL_SLO_SECONDS * 1_000, color="red", linestyle="--")
    itl_ax.set_ylabel("p95 ITL (ms)")
    errors_ax.plot(
        streams,
        [row["errored_requests"] / row["total_requests"] for row in rows],
        marker="o",
    )
    errors_ax.set_ylabel("Failed request fraction")
    for axis in axes.flat:
        axis.set_xlabel("Target concurrency")
        axis.set_xticks(streams)
        axis.grid(alpha=0.25)
    figure.suptitle(f"{workload.upper()} simulator curve (harness validation only)")
    figure.savefig(results_directory / config_hash / f"{workload}-curve.png", dpi=150)
    pyplot.close(figure)


def record_point(
    base_url: str, configuration: Mapping[str, object],
    results_directory: Path, workload: Workload, stream_count: int,
) -> None:
    """Run a missing point and atomically commit its complete result row."""
    config_hash = configuration_hash(configuration)
    point_name = f"{workload}-{stream_count}"
    parsed = run_guidellm_point(
        base_url, workload, stream_count, configuration["duration_seconds"],
        results_directory / config_hash / "raw",
    )
    is_qualified = (
        parsed["ttft_p95_seconds"] <= TTFT_SLO_SECONDS
        and parsed["itl_p95_seconds"] <= ITL_SLO_SECONDS
    )
    row = {
        **parsed,
        "config_hash": config_hash,
        "configuration": configuration,
        "point_name": point_name,
        "run_id": parsed["guidellm_run_id"],
        "workload": workload,
        "target_concurrency": stream_count,
        "target_prompt_tokens": WORKLOAD_TOKENS[workload][0],
        "target_output_tokens": WORKLOAD_TOKENS[workload][1],
        "total_requests": (
            parsed["successful_requests"] + parsed["errored_requests"]
            + parsed["incomplete_requests"]
        ),
        "slo_qualified": is_qualified,
        "goodput_tokens_per_second": (
            parsed["output_tokens_per_second"] if is_qualified else 0.0
        ),
        "cost_dollars_per_million_output_tokens": None,
    }
    write_result(result_path(results_directory, config_hash, point_name), row)
    print(f"Recorded {point_name}: {parsed['output_tokens_per_second']:.1f} tokens/s")


def main() -> None:
    """Run missing simulator points and render the available curves."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-seconds", type=int, default=60)
    parser.add_argument("--streams", type=int, nargs="+", default=STREAM_COUNTS)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    arguments = parser.parse_args()
    if arguments.duration_seconds < 1 or any(
        stream_count not in STREAM_COUNTS for stream_count in arguments.streams
    ):
        parser.error(f"duration must be positive and streams must be in {STREAM_COUNTS}")
    stream_counts = sorted(set(arguments.streams))
    image_id = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", SIMULATOR_IMAGE],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    configuration = {
        "simulator_image": SIMULATOR_IMAGE,
        "simulator_image_id": image_id,
        "simulator_flags": SIMULATOR_FLAGS,
        "guidellm_version": metadata.version("guidellm"),
        "metrics_capture_format": "jsonl-v1",
        "artifact_path_format": "row-relative-v1",
        "guidellm_backend_validation": False,
        "model": MODEL_NAME,
        "workload_tokens": WORKLOAD_TOKENS,
        "duration_seconds": arguments.duration_seconds,
        "warmup_seconds": WARMUP_SECONDS,
        "seed": 42,
        "ttft_slo_seconds": TTFT_SLO_SECONDS,
        "itl_slo_seconds": ITL_SLO_SECONDS,
    }
    config_hash = configuration_hash(configuration)
    points = [
        (workload, stream_count, f"{workload}-{stream_count}")
        for workload in WORKLOAD_TOKENS
        for stream_count in stream_counts
    ]
    pending_points = [
        (workload, stream_count, point_name)
        for workload, stream_count, point_name in points
        if not has_recorded_result(
            result_path(arguments.results_dir, config_hash, point_name),
            config_hash, point_name,
        )
    ]
    if pending_points:
        with run_simulator() as base_url:
            for workload, stream_count, point_name in pending_points:
                print(f"Running {point_name}", flush=True)
                record_point(base_url, configuration, arguments.results_dir, workload, stream_count)
    for workload in WORKLOAD_TOKENS:
        plot_curve(arguments.results_dir, config_hash, workload)
    print(f"Results: {arguments.results_dir / config_hash}")


if __name__ == "__main__":
    main()
