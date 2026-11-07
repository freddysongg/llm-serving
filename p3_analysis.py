"""Compare matched P1 L4 and P3 A10 points at one explicit price snapshot."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import modal

from harness import configuration_hash, dollars_per_million_output_tokens, slo_goodput
from modal_l4 import (
    P3_CPU_CORES, P3_GPU_MODELS, P3_GPU_NAME, P3_MEMORY_GIB, P3_RAW_FILES,
    p3_all_in_hourly_dollars, validate_rate_snapshot,
)
from p1_analysis import (
    RESULTS_VOLUME, analyze_rows, load_local_rows, load_volume_rows, plot_group,
    validate_row_diagnostics, validate_row_measurements,
)

P3_ROW_PATH = re.compile(r"p3/[0-9a-f]{64}/[^/]+\.json\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
COMPARISON_FORMATS = ("bf16", "awq")
COMPARISON_WORKLOADS = ("chat", "rag")
CONCURRENCIES = (1, 2, 4, 8, 16)


def comparable_configuration(configuration: dict[str, object]) -> dict[str, object]:
    """Remove hardware allocation fields before checking protocol equality."""
    return {name: setting for name, setting in configuration.items()
            if name not in ("gpu", "rate_snapshot", "cpu_cores", "memory_gib")}


def decode_p3_row(encoded: bytes, path: str) -> dict[str, object]:
    """Reject invalid A10 markers before pairing them with historical L4."""
    row = json.loads(encoded)
    if not isinstance(row, dict) or not P3_ROW_PATH.fullmatch(path.lstrip("/")):
        raise ValueError(f"invalid P3 marker: {path}")
    configuration = row.get("configuration")
    if not isinstance(configuration, dict) or configuration.get("gpu") != P3_GPU_NAME:
        raise ValueError(f"P3 hardware identity mismatch: {path}")
    validate_rate_snapshot(row.get("rate_snapshot"))
    point_name = (f"{configuration.get('workload')}-c{configuration.get('concurrency')}"
                  f"-r{configuration.get('repeat')}")
    expected_path = f"p3/{configuration_hash(configuration)}/{point_name}.json"
    if path.lstrip("/") != expected_path or row.get("config_hash") != configuration_hash(
        configuration
    ) or row.get("point_name") != point_name or any(
        row.get(field) != configuration.get(config_field)
        for field, config_field in (("workload", "workload"),
                                    ("target_concurrency", "concurrency"),
                                    ("repeat", "repeat"))
    ):
        raise ValueError(f"P3 point identity mismatch: {path}")
    if row.get("actual_gpu_name") not in P3_GPU_MODELS:
        raise ValueError(f"P3 actual GPU is missing or different: {path}")
    if (configuration.get("cpu_cores") != P3_CPU_CORES
            or configuration.get("memory_gib") != P3_MEMORY_GIB):
        raise ValueError(f"P3 resource allocation mismatch: {path}")
    if row.get("all_in_compute_dollars_per_hour") != p3_all_in_hourly_dollars(
        row["rate_snapshot"], configuration["cpu_cores"],
        configuration["memory_gib"],
    ):
        raise ValueError(f"P3 all-in rate disagrees with units: {path}")
    raw_hashes = row.get("raw_sha256")
    if not isinstance(raw_hashes, dict) or set(raw_hashes) != set(P3_RAW_FILES) or any(
        not isinstance(digest, str) or not SHA256.fullmatch(digest)
        for digest in raw_hashes.values()
    ):
        raise ValueError(f"P3 raw provenance is missing or corrupt: {path}")
    raw_directory = row.get("raw_directory")
    if not isinstance(raw_directory, str) or len(Path(raw_directory).parts) != 2 or (
        Path(raw_directory).parts[0] != "raw" or ".." in Path(raw_directory).parts
    ):
        raise ValueError(f"P3 raw path is invalid: {path}")
    validate_row_measurements(row, path)
    validate_row_diagnostics(row, path)
    return row


def load_p3_volume_rows(volume: modal.Volume) -> list[dict[str, object]]:
    """Read only completion markers, leaving large raw bundles remote."""
    rows = []
    try:
        entries = list(volume.iterdir("p3", recursive=True))
    except modal.exception.NotFoundError:
        return []
    for entry in entries:
        if P3_ROW_PATH.fullmatch(entry.path.lstrip("/")):
            rows.append(decode_p3_row(b"".join(volume.read_file(entry.path)), entry.path))
    return rows


def load_p3_local_rows(rows_directory: Path) -> list[dict[str, object]]:
    """Read a supplied local copy of P3 completion markers."""
    p3_directory = rows_directory / "p3"
    if not p3_directory.is_dir():
        return []
    rows = []
    for row_path in sorted(p3_directory.rglob("*.json")):
        relative_path = f"p3/{row_path.relative_to(p3_directory).as_posix()}"
        if P3_ROW_PATH.fullmatch(relative_path):
            rows.append(decode_p3_row(row_path.read_bytes(), relative_path))
    return rows


def comparison_hourly_rates(rates: dict[str, object]) -> dict[str, float]:
    """Price both GPUs using the same CPU, memory, and observation date."""
    validate_rate_snapshot({
        "gpu_dollars_per_second": rates["a10_gpu_dollars_per_second"],
        "cpu_dollars_per_core_second": rates["cpu_dollars_per_core_second"],
        "memory_dollars_per_gib_second": rates["memory_dollars_per_gib_second"],
        "observed_utc": rates["observed_utc"],
        "source": "https://modal.com/pricing",
    })
    l4_rate = rates["l4_gpu_dollars_per_second"]
    if isinstance(l4_rate, bool) or not isinstance(l4_rate, (int, float)) or not (
        math.isfinite(l4_rate) and l4_rate > 0
    ):
        raise ValueError("invalid L4 GPU rate")
    common = (P3_CPU_CORES * rates["cpu_dollars_per_core_second"]
              + P3_MEMORY_GIB * rates["memory_dollars_per_gib_second"])
    return {
        "L4": 3600 * (l4_rate + common),
        P3_GPU_NAME: 3600 * (rates["a10_gpu_dollars_per_second"] + common),
    }


def matched_rows(
    l4_rows: list[dict[str, object]], a10_rows: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[str]]:
    """Keep only exact same-protocol points and reject conflicting A10 captures."""
    l4_index = {}
    for row in l4_rows:
        configuration = row["configuration"]
        if configuration["model_format"] in COMPARISON_FORMATS and configuration[
            "setting"
        ] == "baseline" and configuration["workload"] in COMPARISON_WORKLOADS:
            key = configuration_hash(comparable_configuration(configuration))
            if key in l4_index:
                raise ValueError(f"duplicate L4 comparison point: {key}")
            l4_index[key] = row
    a10_index = {}
    for row in a10_rows:
        configuration = row["configuration"]
        if configuration["model_format"] not in COMPARISON_FORMATS or configuration[
            "setting"
        ] != "baseline" or configuration["workload"] not in COMPARISON_WORKLOADS:
            raise ValueError("P3 row is outside BF16/AWQ baselines")
        key = configuration_hash(comparable_configuration(configuration))
        if key in a10_index:
            raise ValueError(f"duplicate A10 comparison point: {key}")
        a10_index[key] = row
    matched_keys = sorted(l4_index.keys() & a10_index.keys())
    unmatched = sorted(a10_index.keys() - l4_index.keys())
    return ([l4_index[key] for key in matched_keys],
            [a10_index[key] for key in matched_keys], unmatched)


def comparison_points(  # pylint: disable=too-many-locals
    l4_rows: list[dict[str, object]], a10_rows: list[dict[str, object]],
    hourly_rates: dict[str, float],
) -> list[dict[str, object]]:
    """Report repeat spread and cost only for paired, p95-supported SLO points."""
    groups = defaultdict(dict)
    for gpu, rows in (("L4", l4_rows), (P3_GPU_NAME, a10_rows)):
        for row in rows:
            configuration = row["configuration"]
            group_config = {name: setting for name, setting in comparable_configuration(
                configuration
            ).items() if name != "repeat"}
            groups[configuration_hash(group_config)][(gpu, row["repeat"])] = row
    comparisons = []
    for group_hash, group_rows in sorted(groups.items()):
        representative = next(iter(group_rows.values()))["configuration"]
        summary = {
            "model_format": representative["model_format"],
            "workload": representative["workload"],
            "setting": representative["setting"],
            "concurrency": representative["concurrency"],
            "measured_seconds": representative["measured_seconds"],
            "matched_configuration_hash": group_hash,
            "hardware": {},
        }
        for gpu in ("L4", P3_GPU_NAME):
            repeats = [group_rows.get((gpu, repeat)) for repeat in (0, 1)]
            available = [row for row in repeats if row is not None]
            has_sufficient_pair = len(available) == 2 and all(
                row["p95_evidence"] == "sufficient" for row in available
            )
            is_qualified = has_sufficient_pair and all(
                slo_goodput([row]) > 0 for row in available
            )
            goodput = min(row["output_tokens_per_second"] for row in available) if (
                is_qualified
            ) else None
            summary["hardware"][gpu] = {
                "repeat_count": len(available),
                "p95_evidence_sufficient": has_sufficient_pair,
                "slo_qualified": is_qualified if has_sufficient_pair else None,
                "output_tokens_per_second_range": [
                    min(row["output_tokens_per_second"] for row in available),
                    max(row["output_tokens_per_second"] for row in available),
                ] if available else None,
                "p95_ttft_seconds": [row["ttft_p95_seconds"] for row in available],
                "p95_itl_seconds": [row["itl_p95_seconds"] for row in available],
                "errored_requests": [row["errored_requests"] for row in available],
                "observed_gpu_names_by_repeat": (
                    {str(row["repeat"]): row["actual_gpu_name"] for row in available}
                    if gpu == P3_GPU_NAME else None
                ),
                "conservative_goodput_tokens_per_second": goodput,
                "estimated_dollars_per_million_output_tokens": (
                    dollars_per_million_output_tokens(hourly_rates[gpu], goodput)
                    if goodput is not None else None
                ),
            }
        comparisons.append(summary)
    return comparisons


def analyze_matched(
    l4_rows: list[dict[str, object]], a10_rows: list[dict[str, object]],
    rates: dict[str, object],
) -> dict[str, object]:
    """Distinguish complete curves from selected qualified operating points."""
    hourly_rates = comparison_hourly_rates(rates)
    matched_l4, matched_a10, unmatched = matched_rows(l4_rows, a10_rows)
    a10_for_curves = [
        {**row, "configuration": comparable_configuration(row["configuration"]) | {
            "gpu": P3_GPU_NAME,
        }} for row in matched_a10
    ]
    curves = {
        "L4": analyze_rows(matched_l4, hourly_rates["L4"]),
        P3_GPU_NAME: analyze_rows(a10_for_curves, hourly_rates[P3_GPU_NAME]),
    }
    short_curves = [
        group for gpu_groups in curves.values() for group in gpu_groups
        if group["measured_seconds"] == 60
    ]
    is_complete = len(short_curves) == 8 and all(
        group["two_repeat_curve_complete"] for group in short_curves
    ) and not unmatched
    is_sufficient = is_complete and all(
        group["two_repeat_curve_evidence_sufficient"] for group in short_curves
    )
    status = ("incomplete_matched_curves" if not is_complete else
              "matched_curves_insufficient_p95_evidence" if not is_sufficient else
              "matched_curves_sufficient_p95_evidence")
    return {
        "status": status,
        "rate_snapshot": rates,
        "estimated_hourly_dollars": hourly_rates,
        "cost_basis": "steady-state compute estimate, not actual Modal charges",
        "actual_modal_charges": "separate billing record required",
        "raw_validation": "publication-time only; raw bundles not downloaded or revalidated",
        "matched_point_rows": len(matched_a10),
        "unmatched_a10_configuration_hashes": unmatched,
        "comparisons": comparison_points(matched_l4, matched_a10, hourly_rates),
        "curves": curves,
    }


def main(argv: list[str] | None = None) -> int:
    """Write matched summaries and curves from remote or supplied local rows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("p3-analysis"))
    for name in ("l4-gpu", "a10-gpu"):
        parser.add_argument(f"--{name}-dollars-per-second", type=float, required=True)
    parser.add_argument("--cpu-dollars-per-core-second", type=float, required=True)
    parser.add_argument("--memory-dollars-per-gib-second", type=float, required=True)
    parser.add_argument("--observed-utc", required=True)
    arguments = parser.parse_args(argv)
    rates = {
        "l4_gpu_dollars_per_second": arguments.l4_gpu_dollars_per_second,
        "a10_gpu_dollars_per_second": arguments.a10_gpu_dollars_per_second,
        "cpu_dollars_per_core_second": arguments.cpu_dollars_per_core_second,
        "memory_dollars_per_gib_second": arguments.memory_dollars_per_gib_second,
        "observed_utc": arguments.observed_utc,
        "source": "https://modal.com/pricing",
    }
    if arguments.rows_dir:
        l4_rows = load_local_rows(arguments.rows_dir)
        a10_rows = load_p3_local_rows(arguments.rows_dir)
    else:
        volume = modal.Volume.from_name(RESULTS_VOLUME)
        l4_rows = load_volume_rows(volume)
        a10_rows = load_p3_volume_rows(volume)
    if not a10_rows:
        print("No published P3 A10 completion rows.", file=sys.stderr)
        return 2
    report = analyze_matched(l4_rows, a10_rows, rates)
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    for gpu_groups in report["curves"].values():
        for summary in gpu_groups:
            plot_group(summary, arguments.output_dir)
    summary_path = arguments.output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(report, summary_file, indent=2, sort_keys=True)
        summary_file.write("\n")
    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
