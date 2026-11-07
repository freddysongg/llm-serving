"""Analyze small published P1 rows without copying benchmark raw bundles."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import modal

from harness import (
    ITL_SLO_SECONDS,
    TTFT_SLO_SECONDS,
    configuration_hash,
    dollars_per_million_output_tokens,
    slo_goodput,
)

RESULTS_VOLUME = "llm-serving-p1-results-v2"
L4_HOURLY_DOLLARS = 0.8 + 4 * 0.0473 + 16 * 0.008
MIN_P95_SAMPLES = 100
EXPECTED_CONCURRENCIES = (1, 2, 4, 8, 16)
ROW_PATH = re.compile(r"p1/[0-9a-f]{64}/[^/]+\.json\Z")
GROUP_FIELDS = ("model_format", "model_revision", "workload", "setting")
COUNTER_FIELDS = {
    "preemption_delta": "vllm:num_preemptions_total",
    "prefix_cache_hit_delta": "vllm:prefix_cache_hits_total",
    "prefix_cache_query_delta": "vllm:prefix_cache_queries_total",
}
PLOT_FIELDS = (
    ("output_tokens_per_second", "Measured output tokens/s", 1),
    ("ttft_p95_seconds", "p95 TTFT (s)", 1),
    ("itl_p95_seconds", "p95 ITL (ms)", 1_000),
    ("error_rate", "Errored request fraction", 1),
    ("preemption_delta", "Preemptions", 1),
    ("prefix_cache_hit_delta", "Prefix cache hits", 1),
    ("prefix_cache_query_delta", "Prefix cache queries", 1),
    ("mean_gpu_utilization_percent", "Mean GPU utilization (%)", 1),
    ("peak_waiting_requests", "Peak waiting requests", 1),
)


def is_published_row_path(path: str) -> bool:
    """Select completion markers, excluding nearby raw JSON artifacts."""
    return ROW_PATH.fullmatch(path.lstrip("/")) is not None


def load_volume_rows(volume: modal.Volume) -> list[dict[str, object]]:
    """Read only published completion markers from the remote results Volume."""
    rows = []
    for entry in volume.iterdir("p1", recursive=True):
        if is_published_row_path(entry.path):
            encoded = b"".join(volume.read_file(entry.path))
            rows.append(decode_row(encoded, entry.path))
    return rows


def load_local_rows(rows_directory: Path) -> list[dict[str, object]]:
    """Read a local copy of completion markers when explicitly supplied."""
    p1_directory = rows_directory if rows_directory.name == "p1" else rows_directory / "p1"
    if not p1_directory.is_dir():
        raise ValueError(f"P1 row directory does not exist: {p1_directory}")
    rows = []
    for row_path in sorted(p1_directory.rglob("*.json")):
        relative_path = f"p1/{row_path.relative_to(p1_directory).as_posix()}"
        if is_published_row_path(relative_path):
            rows.append(decode_row(row_path.read_bytes(), relative_path))
    return rows


def decode_row(encoded: bytes, path: str) -> dict[str, object]:
    """Check marker identity and the small fields used in offline analysis."""
    row = json.loads(encoded)
    if not isinstance(row, dict):
        raise ValueError(f"P1 row is not an object: {path}")
    validate_row_identity(row, path)
    validate_row_measurements(row, path)
    validate_row_diagnostics(row, path)
    return row


def validate_row_identity(row: dict[str, object], path: str) -> None:
    """Reject a marker with a different immutable configuration or target."""
    configuration = row.get("configuration")
    if not isinstance(configuration, dict):
        raise ValueError(f"P1 row has no configuration: {path}")
    point_name = (
        f"{configuration.get('workload')}-c{configuration.get('concurrency')}"
        f"-r{configuration.get('repeat')}"
    )
    expected_path = f"p1/{configuration_hash(configuration)}/{point_name}.json"
    if path.lstrip("/") != expected_path or row.get("config_hash") != configuration_hash(
        configuration
    ):
        raise ValueError(f"P1 row identity mismatch: {path}")
    if row.get("point_name") != point_name or any(
        row.get(field) != configuration.get(config_field)
        for field, config_field in (
            ("workload", "workload"),
            ("target_concurrency", "concurrency"),
            ("repeat", "repeat"),
        )
    ):
        raise ValueError(f"P1 row target mismatch: {path}")
    if configuration.get("gpu") != "L4" or any(
        not isinstance(configuration.get(field), str) or not configuration[field]
        for field in GROUP_FIELDS
    ):
        raise ValueError(f"P1 row has unsupported group or GPU: {path}")
    if configuration.get("ttft_slo_seconds") != TTFT_SLO_SECONDS or configuration.get(
        "itl_slo_seconds"
    ) != ITL_SLO_SECONDS:
        raise ValueError(f"P1 row has different latency limits: {path}")


def validate_row_measurements(row: dict[str, object], path: str) -> None:
    """Reject inconsistent or non-finite measurements before summarizing."""
    if not isinstance(row.get("target_concurrency"), int) or isinstance(
        row["target_concurrency"], bool
    ) or row["target_concurrency"] < 1:
        raise ValueError(f"P1 row has invalid concurrency: {path}")
    if not isinstance(row.get("repeat"), int) or isinstance(row["repeat"], bool) or row[
        "repeat"
    ] not in (0, 1):
        raise ValueError(f"P1 row has invalid repeat: {path}")
    for field in ("successful_requests", "errored_requests", "incomplete_requests",
                  "total_requests", "ttft_sample_count", "itl_sample_count"):
        count = row.get(field)
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"P1 row has invalid {field}: {path}")
    if row["total_requests"] < 1 or row["total_requests"] != sum(
        row[field] for field in ("successful_requests", "errored_requests", "incomplete_requests")
    ):
        raise ValueError(f"P1 row request counts disagree: {path}")
    for field in ("output_tokens_per_second", "ttft_p95_seconds", "itl_p95_seconds"):
        metric = row.get(field)
        if isinstance(metric, bool) or not isinstance(metric, (int, float)) or not math.isfinite(
            metric
        ) or metric < 0:
            raise ValueError(f"P1 row has invalid {field}: {path}")
    is_sufficient = min(
        row["successful_requests"], row["ttft_sample_count"], row["itl_sample_count"]
    ) >= MIN_P95_SAMPLES
    if row.get("p95_evidence") != ("sufficient" if is_sufficient else "provisional"):
        raise ValueError(f"P1 row p95 evidence disagrees with sample counts: {path}")


def validate_row_diagnostics(row: dict[str, object], path: str) -> None:
    """Require the published diagnostic fields used in the offline plots."""
    for field in ("counter_deltas", "gauge_peaks", "gpu_telemetry"):
        if not isinstance(row.get(field), dict):
            raise ValueError(f"P1 row lacks {field}: {path}")
    diagnostic_values = [row["counter_deltas"].get(name) for name in COUNTER_FIELDS.values()]
    diagnostic_values.extend((row["gauge_peaks"].get("vllm:num_requests_waiting"),
                              row["gpu_telemetry"].get("mean_utilization_percent")))
    if any(isinstance(metric, bool) or not isinstance(metric, (int, float))
           or not math.isfinite(metric) or metric < 0 for metric in diagnostic_values):
        raise ValueError(f"P1 row has invalid diagnostics: {path}")
    if row["gpu_telemetry"]["mean_utilization_percent"] > 100:
        raise ValueError(f"P1 row has invalid GPU utilization: {path}")


def analyze_rows(
    rows: Iterable[dict[str, object]], hourly_dollars: float = L4_HOURLY_DOLLARS,
) -> list[dict[str, object]]:
    """Find conservative two-repeat SLO goodput by experimental group."""
    grouped = defaultdict(list)
    for row in rows:
        configuration = row["configuration"]
        group_configuration = {
            field: setting for field, setting in configuration.items()
            if field not in ("concurrency", "repeat")
        }
        grouped[configuration_hash(group_configuration)].append(row)
    return [summarize_group(key, group_rows, hourly_dollars)
            for key, group_rows in sorted(grouped.items())]


def summarize_group(
    key: str, group_rows: list[dict[str, object]],
    hourly_dollars: float = L4_HOURLY_DOLLARS,
) -> dict:
    """Keep all measured points while gating one conservative winner."""
    group_configuration = {
        field: setting for field, setting in group_rows[0]["configuration"].items()
        if field not in ("concurrency", "repeat")
    }
    by_point = {}
    points = []
    for row in sorted(group_rows, key=lambda current: (
        current["target_concurrency"], current["repeat"]
    )):
        point_key = (row["target_concurrency"], row["repeat"])
        if point_key in by_point:
            raise ValueError(f"duplicate P1 point: {key} {point_key}")
        by_point[point_key] = row
        output_rate = row["output_tokens_per_second"]
        points.append({
            "concurrency": row["target_concurrency"],
            "repeat": row["repeat"],
            "output_tokens_per_second": output_rate,
            "ttft_p95_seconds": row["ttft_p95_seconds"],
            "itl_p95_seconds": row["itl_p95_seconds"],
            "successful_requests": row["successful_requests"],
            "errored_requests": row["errored_requests"],
            "incomplete_requests": row["incomplete_requests"],
            "total_requests": row["total_requests"],
            "error_rate": row["errored_requests"] / row["total_requests"],
            "p95_evidence": row["p95_evidence"],
            "counter_deltas": row["counter_deltas"],
            "gauge_peaks": row["gauge_peaks"],
            "gpu_telemetry": row["gpu_telemetry"],
            **{field: row["counter_deltas"][source]
               for field, source in COUNTER_FIELDS.items()},
            "mean_gpu_utilization_percent": row["gpu_telemetry"][
                "mean_utilization_percent"
            ],
            "peak_waiting_requests": row["gauge_peaks"]["vllm:num_requests_waiting"],
            "estimated_dollars_per_million_output_tokens": (
                dollars_per_million_output_tokens(hourly_dollars, output_rate)
                if output_rate > 0 else None
            ),
        })
    is_complete = all(
        (concurrency, repeat) in by_point
        for concurrency in EXPECTED_CONCURRENCIES for repeat in (0, 1)
    )
    is_evidence_sufficient = is_complete and all(
        by_point[(concurrency, repeat)]["p95_evidence"] == "sufficient"
        for concurrency in EXPECTED_CONCURRENCIES for repeat in (0, 1)
    )
    confirmed_points = confirmed_operating_points(by_point, hourly_dollars)
    grid_confirmed_points = [
        point for point in confirmed_points
        if point["concurrency"] in EXPECTED_CONCURRENCIES
    ]
    candidate = max(grid_confirmed_points, key=lambda point: (
        point["conservative_goodput_tokens_per_second"], -point["concurrency"]
    ), default=None)
    return {
        **{field: group_configuration[field] for field in GROUP_FIELDS},
        "group_hash": key,
        "group_configuration": group_configuration,
        "measured_seconds": group_configuration.get("measured_seconds"),
        "points": points,
        "out_of_grid_concurrencies": sorted({
            concurrency for concurrency, _ in by_point
            if concurrency not in EXPECTED_CONCURRENCIES
        }),
        "two_repeat_curve_complete": is_complete,
        "two_repeat_curve_evidence_sufficient": is_evidence_sufficient,
        "confirmed_operating_points": confirmed_points,
        "winner": candidate if is_evidence_sufficient else None,
        "provisional_winner": candidate if not is_evidence_sufficient else None,
    }


def confirmed_operating_points(
    by_point: dict[tuple[int, int], dict[str, object]],
    hourly_dollars: float = L4_HOURLY_DOLLARS,
) -> list[dict[str, object]]:
    """List rates supported by two sufficient SLO repeats at one concurrency."""
    confirmed = []
    for concurrency in sorted({point[0] for point in by_point}):
        repeat_rows = [by_point.get((concurrency, repeat)) for repeat in (0, 1)]
        if any(row is None or row["p95_evidence"] != "sufficient" for row in repeat_rows):
            continue
        if all(slo_goodput([row]) > 0 for row in repeat_rows):
            goodput = min(row["output_tokens_per_second"] for row in repeat_rows)
            confirmed.append({
                "concurrency": concurrency,
                "conservative_goodput_tokens_per_second": goodput,
                "estimated_dollars_per_million_output_tokens": (
                    dollars_per_million_output_tokens(hourly_dollars, goodput)
                ),
            })
    return confirmed


def plot_group(summary: dict[str, object], output_directory: Path) -> Path:
    """Plot both repeats, provisional status, and errors for one group."""
    import matplotlib  # pylint: disable=import-outside-toplevel

    matplotlib.use("Agg")
    from matplotlib import pyplot  # pylint: disable=import-outside-toplevel

    figure, axes = pyplot.subplots(3, 3, figsize=(12, 11), constrained_layout=True)
    for repeat, color in ((0, "tab:blue"), (1, "tab:orange")):
        plot_repeat(summary["points"], repeat, color, axes.flat)
    axes.flat[1].axhline(TTFT_SLO_SECONDS, color="red", linestyle="--")
    axes.flat[2].axhline(ITL_SLO_SECONDS * 1_000, color="red", linestyle="--")
    for axis, (_, label, _) in zip(axes.flat, PLOT_FIELDS):
        axis.set_ylabel(label)
        axis.set_xlabel("Target concurrency")
        axis.set_xticks(sorted({point["concurrency"] for point in summary["points"]}))
        axis.grid(alpha=0.25)
    axes.flat[0].legend(title="o sufficient; x provisional")
    figure.suptitle(" / ".join(str(summary[field]) for field in GROUP_FIELDS))
    output_path = group_plot_path(summary, output_directory)
    figure.savefig(output_path, dpi=120)
    pyplot.close(figure)
    return output_path


def group_plot_path(summary: dict[str, object], output_directory: Path) -> Path:
    """Name plots by group identity without trusting row strings as paths."""
    return output_directory / f"group-{summary['group_hash']}.png"


def plot_repeat(points: list[dict[str, object]], repeat: int, color: str,
                axes: Iterable) -> None:
    """Draw each repeat separately and mark thin p95 evidence with crosses."""
    repeat_points = sorted((point for point in points if point["repeat"] == repeat),
                           key=lambda point: point["concurrency"])
    if not repeat_points:
        return
    streams = [point["concurrency"] for point in repeat_points]
    for axis, (field, _, multiplier) in zip(axes, PLOT_FIELDS):
        axis.plot(streams, [point[field] * multiplier for point in repeat_points],
                  color=color, alpha=0.6, label=f"repeat {repeat}")
        for point in repeat_points:
            axis.scatter(point["concurrency"], point[field] * multiplier,
                         marker="x" if point["p95_evidence"] == "provisional" else "o",
                         color=color)


def main(argv: list[str] | None = None) -> int:
    """Write one small JSON summary and PNG per group; never fetch raw bundles."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows-dir", type=Path, help="local root containing p1/ rows")
    parser.add_argument("--output-dir", type=Path, default=Path("p1-analysis"))
    arguments = parser.parse_args(argv)
    rows = (load_local_rows(arguments.rows_dir) if arguments.rows_dir else load_volume_rows(
        modal.Volume.from_name(RESULTS_VOLUME)
    ))
    if not rows:
        print("No published P1 completion rows; analysis incomplete.", file=sys.stderr)
        return 2
    summaries = analyze_rows(rows)
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    for summary in summaries:
        plot_group(summary, arguments.output_dir)
    matrix_summaries = [summary for summary in summaries
                        if summary["measured_seconds"] == 60]
    if not matrix_summaries or any(not summary["two_repeat_curve_complete"]
                                   for summary in matrix_summaries):
        status = "incomplete_observed_curves"
    elif any(not summary["two_repeat_curve_evidence_sufficient"]
             for summary in matrix_summaries):
        status = "complete_observed_curves_insufficient_p95_evidence"
    elif any(summary["winner"] is not None for summary in matrix_summaries):
        status = "complete_observed_curves_with_slo_winner"
    else:
        status = "complete_observed_curves_no_slo_winner"
    report = {
        "status": status,
        "source": "local published rows" if arguments.rows_dir else RESULTS_VOLUME,
        "raw_validation": "publication-time only; raw bundles not downloaded or revalidated",
        "billing": "actual Modal workspace charges unavailable in row analysis",
        "estimated_hourly_l4_4cpu_16gib_dollars": L4_HOURLY_DOLLARS,
        "cost_basis": "steady-state compute estimate, not actual billed cost",
        "groups": summaries,
    }
    summary_path = arguments.output_dir / "summary.json"
    summary_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")
    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
