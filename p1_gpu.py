"""Bounded GPU samples for a measured P1 serving point."""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import time
from pathlib import Path

GPU_QUERY = (
    "nvidia-smi",
    "--query-gpu=utilization.gpu,memory.used,memory.total",
    "--format=csv,noheader,nounits",
)


def active_gpu_window(
    report: dict[str, object], process_started_unix: float,
    process_ended_unix: float, expected_seconds: int,
) -> tuple[float, float]:
    """Bind GPU statistics to GuideLLM's recorded active measurement interval."""
    try:
        scheduler = report["benchmarks"][0]["scheduler_metrics"]
        measured_start = scheduler["measure_start_time"]
        measured_end = scheduler["measure_end_time"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("GuideLLM active measurement timestamps missing") from error
    if any(isinstance(timestamp, bool) or not isinstance(timestamp, (int, float))
           or not math.isfinite(timestamp)
           for timestamp in (process_started_unix, process_ended_unix,
                             measured_start, measured_end)):
        raise ValueError("GuideLLM active measurement timestamps invalid")
    measured_seconds = measured_end - measured_start
    if not (process_started_unix <= measured_start < measured_end <= process_ended_unix
            and expected_seconds - 0.5 <= measured_seconds <= expected_seconds + 5):
        raise ValueError("GuideLLM active measurement window is outside the profile")
    return measured_start, measured_end


def collect_gpu_sample() -> dict[str, int | float]:
    """Read one L4 snapshot without leaving a sampler process running."""
    result = subprocess.run(
        GPU_QUERY, capture_output=True, text=True, timeout=3, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {result.stderr[-2000:]}")
    rows = result.stdout.strip().splitlines()
    if len(rows) != 1:
        raise ValueError("expected one GPU telemetry row")
    fields = rows[0].split(",")
    if len(fields) != 3:
        raise ValueError("GPU telemetry row has the wrong field count")
    try:
        utilization, memory_used, memory_total = (int(field.strip()) for field in fields)
    except ValueError as error:
        raise ValueError("GPU telemetry row contains a nonnumeric sample") from error
    if not (utilization in range(101) and memory_total > 0
            and memory_used in range(memory_total + 1)):
        raise ValueError("GPU telemetry row contains an out-of-range sample")
    return {
        "unix_time_seconds": time.time(),
        "utilization_percent": utilization,
        "memory_used_mib": memory_used,
        "memory_total_mib": memory_total,
    }


def summarize_gpu_samples(
    archive_path: Path, measurement_started_unix: float, measurement_ended_unix: float,
) -> dict[str, int | float]:
    """Validate the full archive and summarize only GuideLLM's active window."""
    if not (math.isfinite(measurement_started_unix)
            and math.isfinite(measurement_ended_unix)
            and measurement_started_unix < measurement_ended_unix):
        raise ValueError("invalid GPU telemetry measurement window")
    samples = [
        json.loads(line) for line in archive_path.read_text(encoding="utf-8").splitlines()
    ]
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("GPU telemetry sample is not an object")
        timestamp = sample.get("unix_time_seconds")
        utilization = sample.get("utilization_percent")
        memory_used = sample.get("memory_used_mib")
        memory_total = sample.get("memory_total_mib")
        if (isinstance(timestamp, bool)
                or not isinstance(timestamp, (int, float))
                or not math.isfinite(timestamp)):
            raise ValueError("GPU telemetry has an invalid timestamp")
        if (
            any(isinstance(field, bool) or not isinstance(field, int)
                for field in (utilization, memory_used, memory_total))
            or not (utilization in range(101) and memory_total > 0
                    and memory_used in range(memory_total + 1))
        ):
            raise ValueError("GPU telemetry has an invalid sample")
    timestamps = [sample["unix_time_seconds"] for sample in samples]
    if any(right <= left for left, right in zip(timestamps, timestamps[1:])):
        raise ValueError("GPU telemetry timestamps are not increasing")
    measured_samples = [
        sample for sample in samples
        if measurement_started_unix <= sample["unix_time_seconds"]
        < measurement_ended_unix
    ]
    if len(measured_samples) < (measurement_ended_unix - measurement_started_unix) / 2:
        raise ValueError("GPU telemetry has too few measured samples")
    measured_times = [sample["unix_time_seconds"] for sample in measured_samples]
    if (measured_times[0] > measurement_started_unix + 5
            or measured_times[-1] < measurement_ended_unix - 5
            or any(right - left > 5
                   for left, right in zip(measured_times, measured_times[1:]))):
        raise ValueError("GPU telemetry does not cover the measured window")
    memory_totals = {sample["memory_total_mib"] for sample in samples}
    if len(memory_totals) != 1:
        raise ValueError("GPU telemetry memory capacity changed")
    return {
        "sample_count": len(measured_samples),
        "measurement_started_unix": measurement_started_unix,
        "measurement_ended_unix": measurement_ended_unix,
        "mean_utilization_percent": statistics.fmean(
            sample["utilization_percent"] for sample in measured_samples
        ),
        "peak_utilization_percent": max(
            sample["utilization_percent"] for sample in measured_samples
        ),
        "mean_memory_used_mib": statistics.fmean(
            sample["memory_used_mib"] for sample in measured_samples
        ),
        "peak_memory_used_mib": max(
            sample["memory_used_mib"] for sample in measured_samples
        ),
        "memory_total_mib": memory_totals.pop(),
    }
