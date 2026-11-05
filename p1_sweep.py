"""Run bounded P1 experiment chunks in one Modal app."""

from modal_l4 import app, benchmark_point, point_configuration

POINT_WAIT_SECONDS = 3600
VALIDATION_POINT_WAIT_SECONDS = 6000
BASELINE_POINTS = tuple(
    (workload, concurrency, repeat)
    for workload in ("chat", "rag")
    for concurrency in (1, 2, 4, 8, 16)
    for repeat in (0, 1)
)
FULL_POINTS = (
    tuple((model_format, "baseline", *point)
          for model_format in ("bf16", "fp8", "awq")
          for point in BASELINE_POINTS)
    + tuple(("bf16", setting, "chat_prefix", concurrency, repeat)
            for setting in ("baseline", "prefix_cache_on")
            for concurrency in (1, 2, 4, 8, 16)
            for repeat in (0, 1))
    + tuple(("bf16", setting, workload, concurrency, repeat)
            for setting in ("ngram", "max_num_seqs_4", "max_num_seqs_16")
            for workload in ("chat", "rag")
            for concurrency in (1, 2, 4, 8, 16)
            for repeat in (0, 1))
)


def run_points(
    points: tuple[tuple[str, str, str, int, int], ...],
    start_index: int, max_points: int, measured_seconds: int | None = None,
    wait_seconds: int = POINT_WAIT_SECONDS,
) -> None:
    """Submit one resumable point at a time and stop on its first failure."""
    if (isinstance(start_index, bool) or not isinstance(start_index, int)
            or not 0 <= start_index < len(points)):
        raise ValueError("start_index must identify a point")
    if (isinstance(max_points, bool) or not isinstance(max_points, int)
            or not 1 <= max_points <= len(BASELINE_POINTS)
            or start_index + max_points > len(points)):
        raise ValueError("max_points must fit a chunk of at most 20 points")
    for model_format, setting, workload, concurrency, repeat in points[
        start_index:start_index + max_points
    ]:
        print(f"Running {model_format} {setting} {workload} c{concurrency} r{repeat}")
        point_arguments = {
            "workload": workload, "concurrency": concurrency, "repeat": repeat,
            "model_format": model_format, "setting": setting,
        }
        if measured_seconds is not None:
            point_arguments["measured_seconds"] = measured_seconds
        point_call = benchmark_point.spawn(**point_arguments)
        try:
            row = point_call.get(timeout=wait_seconds)
        except (TimeoutError, KeyboardInterrupt):
            point_call.cancel(terminate_containers=True)
            raise
        print(f"Completed {row['point_name']} ({row['p95_evidence']})")


def run_baseline_sweep(start_index: int, max_points: int) -> None:
    """Preserve the BF16 baseline chunk entrypoint."""
    run_points(FULL_POINTS[:len(BASELINE_POINTS)], start_index, max_points)


def run_full_sweep(start_index: int, max_points: int) -> None:
    """Run one bounded chunk of the full P1 matrix."""
    run_points(FULL_POINTS, start_index, max_points)


def run_validation_pair(
    model_format: str, workload: str, setting: str,
    concurrency: int, measured_seconds: int,
) -> None:
    """Run two long repeats only after validating the selected point."""
    point_configuration(
        workload, concurrency, 0, model_format, setting,
        measured_seconds=measured_seconds,
    )
    if measured_seconds == 60:
        raise ValueError("validation_pair requires 300, 600, 900, or 1200 measured seconds")
    points = tuple(
        (model_format, setting, workload, concurrency, repeat)
        for repeat in (0, 1)
    )
    run_points(points, 0, 2, measured_seconds, VALIDATION_POINT_WAIT_SECONDS)


def run_validation_batch(pair_indices: str, measured_seconds: int) -> None:
    """Run selected long repeat pairs in one bounded app."""
    indices = tuple(int(index) for index in pair_indices.split(","))
    if (not 1 <= len(indices) <= 10 or len(set(indices)) != len(indices)
            or any(index < 0 or index >= len(FULL_POINTS) - 1 or index % 2
                   for index in indices)):
        raise ValueError("pair_indices must contain 1 to 10 distinct even matrix indices")
    if measured_seconds == 60:
        raise ValueError("validation_batch requires 300, 600, 900, or 1200 measured seconds")
    points = tuple(point for index in indices for point in FULL_POINTS[index:index + 2])
    for model_format, setting, workload, concurrency, repeat in points:
        point_configuration(
            workload, concurrency, repeat, model_format, setting,
            measured_seconds=measured_seconds,
        )
    run_points(points, 0, len(points), measured_seconds, VALIDATION_POINT_WAIT_SECONDS)


@app.local_entrypoint()
def baseline_sweep(start_index: int, max_points: int, matrix: str = "baseline") -> None:
    """Choose the BF16 baseline or full matrix within one Modal app."""
    if matrix == "baseline":
        run_baseline_sweep(start_index, max_points)
    elif matrix == "full":
        run_full_sweep(start_index, max_points)
    else:
        raise ValueError("matrix must be baseline or full")
