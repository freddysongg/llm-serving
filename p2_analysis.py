"""Summarize validated, matched P2 simulator routing curves."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Iterable
from uuid import uuid4

from harness import ITL_SLO_SECONDS, TTFT_SLO_SECONDS, configuration_hash
from p2_benchmark import MIN_P95_SAMPLES, validate_point as validate_custom_point
from p2_reference import REFERENCE_POLICY, validate_point as validate_reference_point

POLICIES = ("round_robin", "least_waiting", "prefix_affinity", REFERENCE_POLICY)
CONCURRENCIES = (1, 2, 4, 8)
REPEATS = (0, 1)
REQUEST_COUNT = 128
OUTPUT_TOKENS = 256
MATCH_FIELDS = (
    "model", "model_revision", "tokenizer_revision", "transformers_version",
    "guidellm_version", "guidellm_wrapper_sha256", "shared_source_sha256",
    "simulator_image_id",
    "simulator_flags", "render_image", "request_sha256", "request_count",
    "output_tokens", "input_token_lengths", "prefix_family_order",
    "trace_shuffle_seed", "trace_wave_size", "system_phrase_repetitions",
    "render_chat_template_kwargs", "expected_prompt_tokens",
    "load_model", "ttft_slo_seconds", "itl_slo_seconds", "p95_min_samples",
)
HITS = "vllm:prefix_cache_hits_total"
QUERIES = "vllm:prefix_cache_queries_total"
PLOT_FIELDS = (
    ("output_tokens_per_second", "Output tokens/s", 1),
    ("ttft_p95_seconds", "p95 TTFT (s)", 1),
    ("itl_p95_seconds", "p95 ITL (ms)", 1_000),
    ("errored_requests", "Request errors", 1),
)


def load_rows(results_root: Path) -> list[tuple[Path, dict[str, object]]]:
    """Load only published markers after their owning runner checks raw evidence."""
    rows = []
    for namespace, validator in (
        ("p2", validate_custom_point),
        ("p2_reference", validate_reference_point),
    ):
        for row_path in sorted((results_root / namespace).glob("*/*.json")):
            row = json.loads(row_path.read_text(encoding="utf-8"))
            if not isinstance(row, dict):
                raise ValueError(f"P2 completion row is not an object: {row_path}")
            validator(row, row_path)
            rows.append((row_path, row))
    return rows


def configuration(row: dict[str, object]) -> dict[str, object]:
    """Read the identity already checked by the owning row validator."""
    settings = row.get("configuration")
    if not isinstance(settings, dict):
        raise ValueError("P2 row lacks configuration")
    return settings


def matched_configuration(settings: dict[str, object]) -> dict[str, object]:
    """Identify the fixed trace and simulator shared by every routing arm."""
    if settings.get("request_count") != REQUEST_COUNT or settings.get(
        "output_tokens"
    ) != OUTPUT_TOKENS:
        raise ValueError("P2 curve has a different request or output count")
    if any(field not in settings for field in MATCH_FIELDS):
        raise ValueError("P2 curve lacks a matched configuration field")
    return {field: settings[field] for field in MATCH_FIELDS}


def summarize_backend(backend: dict[str, object], index: int) -> dict[str, object]:
    """Preserve each replica's counter and queue evidence."""
    counters = backend["counter_deltas"]
    hits = counters[HITS]
    queries = counters[QUERIES]
    return {
        "index": index,
        "selected_requests": backend["selected_requests"],
        "cache_hit_tokens": hits,
        "cache_query_tokens": queries,
        "cache_hit_ratio": hits / queries if queries else None,
        "peak_waiting_requests": backend["peak_waiting_requests"],
        "peak_running_requests": backend["peak_running_requests"],
        "metrics_sample_count": backend["metrics_sample_count"],
    }


def summarize_run(row_path: Path, row: dict[str, object],
                  results_root: Path) -> dict[str, object]:
    """Keep measured-window rates separate from the complete offered set."""
    settings = configuration(row)
    backends = [summarize_backend(backend, index) for index, backend in enumerate(
        row["backend_metrics"]
    )]
    if len(backends) != 2:
        raise ValueError("P2 curve requires exactly two backend summaries")
    hits = sum(backend["cache_hit_tokens"] for backend in backends)
    queries = sum(backend["cache_query_tokens"] for backend in backends)
    is_sufficient = min(
        row["successful_requests"], row["ttft_sample_count"],
        row["itl_sample_count"],
    ) >= MIN_P95_SAMPLES
    if row["p95_evidence"] != ("sufficient" if is_sufficient else "provisional"):
        raise ValueError("P2 curve has inconsistent p95 evidence")
    return {
        "row_path": row_path.relative_to(results_root).as_posix(),
        "config_hash": row["config_hash"],
        "policy": settings["policy"],
        "concurrency": settings["concurrency"],
        "repeat": settings["repeat"],
        "offered_requests": row["offered_requests"],
        "measured_requests": row["measured_requests"],
        "successful_requests": row["successful_requests"],
        "errored_requests": row["errored_requests"],
        "incomplete_requests": row["incomplete_requests"],
        "ttft_sample_count": row["ttft_sample_count"],
        "itl_sample_count": row["itl_sample_count"],
        "ttft_p95_seconds": row["ttft_p95_seconds"],
        "itl_p95_seconds": row["itl_p95_seconds"],
        "output_tokens_per_second": row["output_tokens_per_second"],
        "goodput_tokens_per_second": row["goodput_tokens_per_second"],
        "p95_evidence": row["p95_evidence"],
        "slo_qualified": row["slo_qualified"],
        "metrics_scrape_failures": row["metrics_scrape_failures"],
        "backends": backends,
        "cache_hit_tokens": hits,
        "cache_query_tokens": queries,
        "cache_hit_ratio": hits / queries if queries else None,
        "peak_waiting_requests": max(backend["peak_waiting_requests"]
                                     for backend in backends),
        "peak_running_requests": max(backend["peak_running_requests"]
                                     for backend in backends),
    }


def metric_spread(runs: list[dict[str, object]], field: str) -> dict[str, float] | None:
    """Report the range only when both planned repeats exist."""
    if len(runs) != len(REPEATS):
        return None
    observations = [run[field] for run in runs]
    if any(observation is None for observation in observations):
        return None
    lowest = min(observations)
    highest = max(observations)
    return {"min": lowest, "max": highest, "span": highest - lowest}


def summarize_repeat_spread(runs: list[dict[str, object]]) -> list[dict[str, object]]:
    """Keep repeat variation visible at every policy and concurrency."""
    spread = []
    for policy, concurrency in product(POLICIES, CONCURRENCIES):
        repeats = [run for run in runs if run["policy"] == policy
                   and run["concurrency"] == concurrency]
        spread.append({
            "policy": policy,
            "concurrency": concurrency,
            "repeat_count": len(repeats),
            "output_tokens_per_second": metric_spread(
                repeats, "output_tokens_per_second"
            ),
            "ttft_p95_seconds": metric_spread(repeats, "ttft_p95_seconds"),
            "itl_p95_seconds": metric_spread(repeats, "itl_p95_seconds"),
            "goodput_tokens_per_second": metric_spread(
                repeats, "goodput_tokens_per_second"
            ),
            "cache_hit_ratio": metric_spread(repeats, "cache_hit_ratio"),
            "both_repeats_slo_qualified": (
                all(run["slo_qualified"] for run in repeats)
                if len(repeats) == len(REPEATS) and all(
                    run["p95_evidence"] == "sufficient" for run in repeats
                ) else None
            ),
        })
    return spread


def analyze_rows(rows: list[tuple[Path, dict[str, object]]],
                 results_root: Path) -> dict[str, object]:
    """Require one matched trace and expose gaps without selecting a winner."""
    expected = set(product(POLICIES, CONCURRENCIES, REPEATS))
    seen = set()
    shared = None
    custom_router_source = None
    policy_settings = {}
    runs = []
    for row_path, row in rows:
        settings = configuration(row)
        key = (settings.get("policy"), settings.get("concurrency"),
               settings.get("repeat"))
        if key not in expected or key in seen:
            raise ValueError(f"P2 curve has an unexpected or duplicate point: {key}")
        seen.add(key)
        if shared is None:
            shared = matched_configuration(settings)
        elif matched_configuration(settings) != shared:
            raise ValueError("P2 curves do not share a fixed workload and backend")
        group = {name: setting for name, setting in settings.items()
                 if name not in ("concurrency", "repeat")}
        policy = settings["policy"]
        if policy != REFERENCE_POLICY:
            source = settings.get("router_source_sha256")
            if not isinstance(source, str) or not source:
                raise ValueError("P2 custom router source hash missing")
            if custom_router_source is None:
                custom_router_source = source
            elif source != custom_router_source:
                raise ValueError("P2 custom router source changed across policies")
        if policy in policy_settings and group != policy_settings[policy]:
            raise ValueError(f"P2 policy settings changed across points: {policy}")
        policy_settings[policy] = group
        runs.append(summarize_run(row_path, row, results_root))
    runs.sort(key=lambda run: (POLICIES.index(run["policy"]),
                               run["concurrency"], run["repeat"]))
    return {
        "expected_point_count": len(expected),
        "observed_point_count": len(runs),
        "complete": seen == expected,
        "all_points_p95_sufficient": seen == expected and all(
            run["p95_evidence"] == "sufficient" for run in runs
        ),
        "missing_points": [
            {"policy": policy, "concurrency": concurrency, "repeat": repeat}
            for policy, concurrency, repeat in product(POLICIES, CONCURRENCIES, REPEATS)
            if (policy, concurrency, repeat) not in seen
        ],
        "matched_configuration": shared,
        "custom_router_source_sha256": custom_router_source,
        "policy_configuration_hashes": {
            policy: configuration_hash(settings)
            for policy, settings in sorted(policy_settings.items())
        },
        "runs": runs,
        "repeat_spread": summarize_repeat_spread(runs),
    }


def save_summary(summary: dict[str, object], output_path: Path) -> None:
    """Replace only the analysis view after writing a complete JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as summary_file:
            summary_file.write(json.dumps(summary, indent=2, sort_keys=True,
                                          allow_nan=False) + "\n")
            summary_file.flush()
            os.fsync(summary_file.fileno())
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)


def plot_repeat(axes: Iterable, points: list[dict[str, object]],
                repeat: int, color: str) -> None:
    """Distinguish provisional tail samples from sufficient points."""
    for axis, (field, _, multiplier) in zip(axes, PLOT_FIELDS):
        axis.plot([point["concurrency"] for point in points],
                  [point[field] * multiplier for point in points],
                  color=color, label=f"Repeat {repeat}")
        for point in points:
            axis.scatter(point["concurrency"], point[field] * multiplier,
                         marker="x" if point["p95_evidence"] == "provisional" else "o",
                         color=color)


def plot_policy(summary: dict[str, object], policy: str,
                output_directory: Path) -> Path:
    """Show both repeats and fixed latency targets across one policy curve."""
    import matplotlib  # pylint: disable=import-outside-toplevel

    matplotlib.use("Agg")
    from matplotlib import pyplot  # pylint: disable=import-outside-toplevel

    figure, axes = pyplot.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    output_path = output_directory / f"{policy}-curve.png"
    try:
        for repeat, color in ((0, "tab:blue"), (1, "tab:orange")):
            points = sorted((run for run in summary["runs"]
                             if run["policy"] == policy and run["repeat"] == repeat),
                            key=lambda run: run["concurrency"])
            if points:
                plot_repeat(axes.flat, points, repeat, color)
        axes[0, 1].axhline(TTFT_SLO_SECONDS, color="red", linestyle="--")
        axes[1, 0].axhline(ITL_SLO_SECONDS * 1_000, color="red", linestyle="--")
        for axis, (_, label, _) in zip(axes.flat, PLOT_FIELDS):
            axis.set_ylabel(label)
            axis.set_xlabel("Target concurrency")
            axis.set_xticks(CONCURRENCIES)
            axis.grid(alpha=0.25)
        if axes[0, 0].lines:
            axes[0, 0].legend(title="o sufficient; x provisional")
            figure.suptitle(f"P2 simulator / {policy}")
        else:
            figure.suptitle(f"P2 simulator / {policy} / no completed points")
        figure.savefig(output_path, dpi=120)
    finally:
        pyplot.close(figure)
    return output_path


def publish_bundle(staged_directory: Path, output_path: Path) -> None:
    """Restore the prior generated bundle if any final replacement fails."""
    targets = tuple(output_path.parent / f"{policy}-curve.png"
                    for policy in POLICIES) + (output_path,)
    backups = {}
    attempted = []
    rollback_errors = []
    try:
        for target in targets:
            if target.exists():
                with (target.open("rb") as source_file,
                      NamedTemporaryFile(prefix=f".{target.name}.", suffix=".bak",
                                         dir=output_path.parent, delete=False) as backup_file):
                    backups[target] = Path(backup_file.name)
                    shutil.copyfileobj(source_file, backup_file)
        try:
            for target in targets:
                attempted.append(target)
                os.replace(staged_directory / target.name, target)
        except OSError as publication_error:
            for target in reversed(attempted):
                try:
                    if target in backups:
                        os.replace(backups[target], target)
                    else:
                        target.unlink(missing_ok=True)
                except OSError as rollback_error:
                    rollback_errors.append(rollback_error)
            if rollback_errors:
                retained = ", ".join(str(backup) for backup in backups.values()
                                     if backup.exists())
                raise ExceptionGroup(
                    f"P2 artifact rollback incomplete; retained backups: {retained}",
                    [publication_error, *rollback_errors],
                ) from publication_error
            raise
    finally:
        if not rollback_errors:
            for backup in backups.values():
                backup.unlink(missing_ok=True)


def main() -> None:
    """Validate published rows and save the current curve analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/p2-curves"))
    parser.add_argument("--output", type=Path,
                        default=Path("results/p2-analysis/summary.json"))
    arguments = parser.parse_args()
    results_root = arguments.results_dir.resolve()
    summary = analyze_rows(load_rows(results_root), results_root)
    output_directory = arguments.output.parent
    output_directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".p2-analysis-", dir=output_directory) as directory:
        staged_directory = Path(directory)
        save_summary(summary, staged_directory / arguments.output.name)
        for policy in POLICIES:
            plot_policy(summary, policy, staged_directory)
        publish_bundle(staged_directory, arguments.output)
    print(arguments.output)


if __name__ == "__main__":
    main()
