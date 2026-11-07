"""Run bounded A10 baseline points with an explicit Modal rate snapshot."""

from datetime import datetime, timedelta, timezone

from modal_l4 import (
    P3_GPU_NAME, benchmark_a10, p3_app, point_configuration, validate_rate_snapshot,
)

POINT_WAIT_SECONDS = 3600
BASELINE_POINTS = tuple(
    (model_format, workload, concurrency, repeat, 60)
    for model_format in ("bf16", "awq")
    for workload in ("chat", "rag")
    for concurrency in (1, 2, 4, 8, 16)
    for repeat in (0, 1)
)
SELECTED_POINTS = tuple(
    (model_format, workload, concurrency, repeat, duration)
    for model_format, workload, concurrency, duration in (
        ("bf16", "chat", 8, 300),
        ("awq", "chat", 8, 300),
        ("awq", "rag", 4, 300),
        ("bf16", "rag", 2, 1200),
        ("bf16", "rag", 4, 600),
    )
    for repeat in (0, 1)
)


def rate_snapshot(  # pylint: disable=too-many-arguments
    gpu_dollars_per_second: float, cpu_dollars_per_core_second: float,
    memory_dollars_per_gib_second: float, observed_utc: str,
) -> dict[str, object]:
    """Record the verified unit prices used for this paid run."""
    snapshot = {
        "gpu_dollars_per_second": gpu_dollars_per_second,
        "cpu_dollars_per_core_second": cpu_dollars_per_core_second,
        "memory_dollars_per_gib_second": memory_dollars_per_gib_second,
        "observed_utc": observed_utc,
        "source": "https://modal.com/pricing",
    }
    validate_rate_snapshot(snapshot)
    observed_at = datetime.fromisoformat(observed_utc.replace("Z", "+00:00"))
    if not timedelta(0) <= datetime.now(timezone.utc) - observed_at <= timedelta(days=1):
        raise ValueError("P3 rate snapshot must be observed within the past day")
    return snapshot


def run_points(  # pylint: disable=too-many-arguments
    points: tuple[tuple[str, str, int, int, int], ...], start_index: int,
    max_points: int, rates: dict[str, object],
) -> None:
    """Validate the whole chunk before scheduling its first paid point."""
    validate_rate_snapshot(rates)
    if isinstance(start_index, bool) or not isinstance(start_index, int) or not (
        0 <= start_index < len(points)
    ):
        raise ValueError("start_index must identify a P3 point")
    if isinstance(max_points, bool) or not isinstance(max_points, int) or not (
        1 <= max_points <= 20 and start_index + max_points <= len(points)
    ):
        raise ValueError("max_points must fit a chunk of at most 20 points")
    selected = points[start_index:start_index + max_points]
    for model_format, workload, concurrency, repeat, duration in selected:
        point_configuration(
            workload, concurrency, repeat, model_format,
            measured_seconds=duration, gpu=P3_GPU_NAME,
        )
    for model_format, workload, concurrency, repeat, duration in selected:
        print(f"Running A10 {model_format} {workload} c{concurrency} r{repeat} {duration}s")
        point_call = benchmark_a10.spawn(
            workload=workload, concurrency=concurrency, repeat=repeat,
            model_format=model_format, measured_seconds=duration, rate_snapshot=rates,
        )
        try:
            row = point_call.get(timeout=POINT_WAIT_SECONDS)
        except (TimeoutError, KeyboardInterrupt):
            point_call.cancel(terminate_containers=True)
            raise
        print(f"Completed {row['point_name']} ({row['p95_evidence']})")


@p3_app.local_entrypoint()
def a10_sweep(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    matrix: str, start_index: int, max_points: int,
    gpu_dollars_per_second: float, cpu_dollars_per_core_second: float,
    memory_dollars_per_gib_second: float, observed_utc: str,
) -> None:
    """Run a short curve chunk or the selected long repeat pairs."""
    if matrix not in ("baseline", "selected"):
        raise ValueError("matrix must be baseline or selected")
    rates = rate_snapshot(
        gpu_dollars_per_second, cpu_dollars_per_core_second,
        memory_dollars_per_gib_second, observed_utc,
    )
    run_points(
        BASELINE_POINTS if matrix == "baseline" else SELECTED_POINTS,
        start_index, max_points, rates,
    )
