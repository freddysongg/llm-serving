"""Checks for benchmark metric math and restart-safe result storage."""

import json
import os
import subprocess
import tempfile
import unittest
from contextlib import nullcontext
from importlib import metadata
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from harness import (
    MODEL_NAME,
    RESULT_ARTIFACT_SUFFIXES,
    REQUIRED_RESULT_FIELDS,
    WARMUP_SECONDS,
    WORKLOAD_TOKENS,
    configuration_hash,
    dollars_per_million_output_tokens,
    guidellm_command,
    has_recorded_result,
    load_curve,
    main,
    observe_metrics,
    parse_guidellm_report,
    record_point,
    result_path,
    run_simulator,
    slo_goodput,
    write_result,
)


def completed_chat_row(stream_count: int = 1) -> dict[str, object]:
    """Build a complete stored row for resume and plot input checks."""
    configuration = {
        "duration_seconds": 60,
        "guidellm_version": metadata.version("guidellm"),
        "metrics_capture_format": "jsonl-v1",
        "artifact_path_format": "row-relative-v1",
        "model": MODEL_NAME,
        "seed": 42,
        "warmup_seconds": WARMUP_SECONDS,
    }
    return {
        "config_hash": configuration_hash(configuration),
        "configuration": configuration,
        "point_name": f"chat-{stream_count}",
        "run_id": "run-1",
        "guidellm_run_id": "run-1",
        "guidellm_version": metadata.version("guidellm"),
        "workload": "chat",
        "target_concurrency": stream_count,
        "target_prompt_tokens": 512,
        "target_output_tokens": 256,
        "ttft_p50_seconds": 0.5,
        "ttft_p95_seconds": 1.0,
        "itl_p50_seconds": 0.05,
        "itl_p95_seconds": 0.1,
        "output_tokens_per_second": 10.0,
        "goodput_tokens_per_second": 10.0,
        "slo_qualified": True,
        "successful_requests": 2,
        "errored_requests": 0,
        "incomplete_requests": 0,
        "total_requests": 2,
        "request_total_prompt_tokens": 1_024,
        "request_total_output_tokens": 512,
        "ttft_sample_count": 2,
        "itl_sample_count": 100,
        "measured_duration_seconds": 60.0,
        "warmup_duration_seconds": 2.0,
        "generator_cpu_seconds": 1.0,
        "metrics_peak_waiting_requests": 0.0,
        "metrics_peak_running_requests": 1.0,
        "metrics_peak_kv_cache_usage_fraction": 0.0,
        "metrics_scrape_failures": 0,
        "cost_dollars_per_million_output_tokens": None,
        "raw_guidellm_report": "raw/chat-1.guidellm.json",
        "raw_metrics_snapshot": "raw/chat-1.prom",
        "raw_metrics_scrapes": "raw/chat-1.metrics.jsonl",
        "guidellm_log": "raw/chat-1.log",
    }


def prepare_row_artifacts(row: dict[str, object], result_file: Path) -> dict[str, object]:
    """Create the point's expected raw files in a temporary result tree."""
    prepared_row = dict(row)
    raw_directory = result_file.parent / "raw"
    raw_directory.mkdir(parents=True, exist_ok=True)
    for field_name, suffix in RESULT_ARTIFACT_SUFFIXES.items():
        artifact_path = raw_directory / f"{result_file.stem}{suffix}"
        prepared_row[field_name] = str(artifact_path.relative_to(result_file.parent))
    report = {
        "metadata": {"guidellm_version": row["guidellm_version"]},
        "config": {"spec": {
            "backend": {
                "kind": "openai_http", "model": row["configuration"]["model"],
            },
            "tokenizer": {
                "kind": "huggingface_auto", "model": row["configuration"]["model"],
            },
            "data": [{
                "kind": "synthetic_text",
                "prompt_tokens": row["target_prompt_tokens"],
                "output_tokens": row["target_output_tokens"],
            }],
            "seed": {"kind": "static", "value": row["configuration"]["seed"]},
            "profile": {
                "kind": "concurrent",
                "streams": [row["target_concurrency"]],
                "warmup": {"value": row["configuration"]["warmup_seconds"]},
            },
            "metrics": {"kind": "generative"},
            "constraints": [{
                "kind": "max_duration",
                "seconds": (
                    row["configuration"]["duration_seconds"]
                    + row["configuration"]["warmup_seconds"]
                ),
            }],
        }},
        "benchmarks": [{
            "config": {
                "run_id": row["guidellm_run_id"],
                "strategy": {
                    "type_": "concurrent", "streams": row["target_concurrency"],
                },
            },
            "duration": row["measured_duration_seconds"],
            "warmup_duration": row["warmup_duration_seconds"],
            "metrics": {
                "request_totals": {
                    field: row[f"{field}_requests"]
                    for field in ("successful", "errored", "incomplete", "total")
                },
                "output_tokens_per_second": {"total": {"mean": row["output_tokens_per_second"]}},
                "prompt_token_count": {"total": {"total_sum": row["request_total_prompt_tokens"]}},
                "output_token_count": {"total": {"total_sum": row["request_total_output_tokens"]}},
                "time_to_first_token_ms": {"total": {
                    "count": row["ttft_sample_count"],
                    "percentiles": {
                        "p50": row["ttft_p50_seconds"] * 1_000,
                        "p95": row["ttft_p95_seconds"] * 1_000,
                    },
                }},
                "inter_token_latency_ms": {"total": {
                    "count": row["itl_sample_count"],
                    "percentiles": {
                        "p50": row["itl_p50_seconds"] * 1_000,
                        "p95": row["itl_p95_seconds"] * 1_000,
                    },
                }},
            },
        }],
    }
    snapshot = "".join(
        f"{metric_name}{{model_name=\"qwen\"}} {row[field_name]}\n"
        for field_name, metric_name in (
            ("metrics_peak_waiting_requests", "vllm:num_requests_waiting"),
            ("metrics_peak_running_requests", "vllm:num_requests_running"),
            ("metrics_peak_kv_cache_usage_fraction", "vllm:kv_cache_usage_perc"),
        )
    )
    (result_file.parent / prepared_row["raw_guidellm_report"]).write_text(
        json.dumps(report), encoding="utf-8"
    )
    (result_file.parent / prepared_row["raw_metrics_snapshot"]).write_text(
        snapshot, encoding="utf-8"
    )
    (result_file.parent / prepared_row["raw_metrics_scrapes"]).write_text(
        json.dumps({"unix_time_seconds": 1.0, "prometheus": snapshot}) + "\n",
        encoding="utf-8",
    )
    (result_file.parent / prepared_row["guidellm_log"]).write_text("sample", encoding="utf-8")
    return prepared_row


def fake_guidellm_point(
    _base_url: str, workload: str, stream_count: int,
    _duration_seconds: int, raw_directory: Path, changes: dict[str, object] | None = None,
) -> dict[str, object]:
    """Return a complete mock point with matching raw artifact paths."""
    result_file = raw_directory.parent / f"{workload}-{stream_count}.json"
    row = completed_chat_row(stream_count)
    row["configuration"] = row["configuration"] | {"duration_seconds": _duration_seconds}
    row["workload"] = workload
    row["point_name"] = f"{workload}-{stream_count}"
    row["target_prompt_tokens"], row["target_output_tokens"] = WORKLOAD_TOKENS[workload]
    return prepare_row_artifacts(row | (changes or {}), result_file)


class MetricTests(unittest.TestCase):
    """Exercise SLO boundaries and cost units."""

    def test_configuration_hash_is_independent_of_key_order(self) -> None:
        """Equivalent mappings produce one stable resume key."""
        self.assertEqual(
            configuration_hash({"model": "qwen", "streams": 2}),
            configuration_hash({"streams": 2, "model": "qwen"}),
        )

    def test_goodput_uses_fastest_qualifying_point(self) -> None:
        """Boundary-qualified points compete by measured output rate."""
        curve_points = [
            {"ttft_p95_seconds": 3.0, "itl_p95_seconds": 0.15, "output_tokens_per_second": 40.0},
            {"ttft_p95_seconds": 3.1, "itl_p95_seconds": 0.10, "output_tokens_per_second": 80.0},
            {"ttft_p95_seconds": 2.0, "itl_p95_seconds": 0.10, "output_tokens_per_second": 30.0},
        ]
        self.assertEqual(slo_goodput(curve_points), 40.0)
        self.assertEqual(slo_goodput([]), 0.0)

    def test_goodput_rejects_invalid_metrics(self) -> None:
        """Nonfinite latency cannot make a point look SLO compliant."""
        with self.assertRaises(ValueError):
            slo_goodput(
                [{
                    "ttft_p95_seconds": float("nan"),
                    "itl_p95_seconds": 0.1,
                    "output_tokens_per_second": 1.0,
                }]
            )

    def test_request_error_is_reported_without_zeroing_latency_goodput(self) -> None:
        """Errors remain visible while the fixed SLO alone qualifies output rate."""
        configuration = completed_chat_row()["configuration"]
        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "harness.run_guidellm_point",
                side_effect=lambda *args: fake_guidellm_point(*args, changes={
                    "errored_requests": 1,
                    "total_requests": 3,
                    "ttft_p95_seconds": 2.5,
                    "output_tokens_per_second": 52.0,
                }),
            ):
                record_point("http://localhost", configuration, Path(directory), "chat", 1)
            path = result_path(Path(directory), configuration_hash(configuration), "chat-1")
            row = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(row["slo_qualified"])
        self.assertEqual(row["goodput_tokens_per_second"], 52.0)
        self.assertEqual(row["errored_requests"], 1)
        self.assertEqual(slo_goodput([row]), 52.0)

    def test_cost_uses_output_tokens_not_requests(self) -> None:
        """Dollar estimates use output token throughput and 3,600 seconds/hour."""
        self.assertAlmostEqual(dollars_per_million_output_tokens(3.6, 100.0), 10.0)
        for output_rate in (0.0, -1.0, float("inf")):
            with self.subTest(output_rate=output_rate), self.assertRaises(ValueError):
                dollars_per_million_output_tokens(1.0, output_rate)


class StorageTests(unittest.TestCase):
    """Exercise atomic writes and valid resume keys."""

    def test_result_keys_cannot_escape_directory(self) -> None:
        """A point name cannot select a path outside the result tree."""
        for invalid_key in ("", ".", "..", "../outside"):
            with self.subTest(invalid_key=invalid_key), self.assertRaises(ValueError):
                result_path(Path("results"), invalid_key, "chat-1")
            with self.subTest(invalid_key=invalid_key), self.assertRaises(ValueError):
                result_path(Path("results"), "abc", invalid_key)

    def test_resume_keeps_first_recorded_row(self) -> None:
        """An identical row skips; a conflicting claim cannot replace it."""
        with tempfile.TemporaryDirectory() as directory:
            first_row = completed_chat_row()
            result_file = result_path(Path(directory), first_row["config_hash"], "chat-1")
            first_row = prepare_row_artifacts(first_row, result_file)
            second_row = {
                **first_row, "output_tokens_per_second": 20,
                "goodput_tokens_per_second": 20,
            }
            self.assertFalse(has_recorded_result(result_file, first_row["config_hash"], "chat-1"))
            self.assertTrue(write_result(result_file, first_row))
            self.assertTrue(has_recorded_result(result_file, first_row["config_hash"], "chat-1"))
            self.assertFalse(write_result(result_file, first_row))
            with self.assertRaisesRegex(ValueError, "raw GuideLLM report mismatch"):
                write_result(result_file, second_row)
            self.assertEqual(json.loads(result_file.read_text(encoding="utf-8")), first_row)

    def test_corrupt_or_mismatched_row_is_not_skipped(self) -> None:
        """A mismatched row fails loudly instead of being accepted as complete."""
        with tempfile.TemporaryDirectory() as directory:
            result_file = result_path(Path(directory), "abc", "chat-1")
            result_file.parent.mkdir()
            result_file.write_text(
                '{"config_hash":"wrong","point_name":"chat-1"}', encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                has_recorded_result(result_file, "abc", "chat-1")

    def test_old_token_count_schema_is_rejected_on_resume(self) -> None:
        """An old row cannot silently satisfy the new token-count contract."""
        with tempfile.TemporaryDirectory() as directory:
            result_file = result_path(Path(directory), "abc", "chat-1")
            result_file.parent.mkdir()
            result_file.write_text(json.dumps({
                "config_hash": "abc", "point_name": "chat-1",
                "actual_output_tokens": 256,
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "lacks required fields"):
                has_recorded_result(result_file, "abc", "chat-1")

    def test_every_required_field_is_checked_on_write_and_resume(self) -> None:
        """A partial row cannot be written or silently treated as complete."""
        row = completed_chat_row()
        self.assertEqual(set(row), REQUIRED_RESULT_FIELDS)
        with tempfile.TemporaryDirectory() as directory:
            result_file = result_path(Path(directory), row["config_hash"], "chat-1")
            row = prepare_row_artifacts(row, result_file)
            for field_name in REQUIRED_RESULT_FIELDS:
                with self.subTest(field_name=field_name):
                    partial_row = {key: field for key, field in row.items() if key != field_name}
                    with self.assertRaises(ValueError):
                        write_result(result_file, partial_row)
                    result_file.write_text(json.dumps(partial_row), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        has_recorded_result(result_file, row["config_hash"], "chat-1")

    def test_configuration_hash_mismatch_is_rejected_on_write_and_resume(self) -> None:
        """The embedded configuration must reproduce the result key."""
        row = completed_chat_row()
        with tempfile.TemporaryDirectory() as directory:
            result_file = result_path(Path(directory), row["config_hash"], "chat-1")
            row = prepare_row_artifacts(row, result_file)
            mismatched_row = row | {"configuration": {"duration_seconds": 61}}
            with self.assertRaisesRegex(ValueError, "configuration/hash mismatch"):
                write_result(result_file, mismatched_row)
            result_file.write_text(json.dumps(mismatched_row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "configuration/hash mismatch"):
                has_recorded_result(result_file, row["config_hash"], "chat-1")

    def test_missing_plot_field_is_rejected_on_resume(self) -> None:
        """A matching-key row cannot be skipped if plotting would fail."""
        with tempfile.TemporaryDirectory() as directory:
            row = completed_chat_row()
            result_file = result_path(Path(directory), row["config_hash"], "chat-1")
            row = prepare_row_artifacts(row, result_file)
            row.pop("target_concurrency")
            result_file.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "target_concurrency"):
                has_recorded_result(result_file, row["config_hash"], "chat-1")

    def test_malformed_metric_is_rejected_on_resume(self) -> None:
        """A string latency cannot pass as a completed curve point."""
        with tempfile.TemporaryDirectory() as directory:
            row = completed_chat_row() | {"ttft_p95_seconds": "slow"}
            result_file = result_path(Path(directory), row["config_hash"], "chat-1")
            row = prepare_row_artifacts(row, result_file)
            result_file.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ttft_p95_seconds"):
                has_recorded_result(result_file, row["config_hash"], "chat-1")

    def test_missing_raw_report_is_rejected_on_resume(self) -> None:
        """A row with a missing report cannot be treated as complete."""
        with tempfile.TemporaryDirectory() as directory:
            row = completed_chat_row()
            result_file = result_path(Path(directory), row["config_hash"], "chat-1")
            row = prepare_row_artifacts(row, result_file)
            write_result(result_file, row)
            (result_file.parent / row["raw_guidellm_report"]).unlink()
            with self.assertRaisesRegex(ValueError, "raw_guidellm_report"):
                has_recorded_result(result_file, row["config_hash"], "chat-1")

    def test_fabricated_run_id_is_rejected_against_raw_report(self) -> None:
        """Matching row IDs still must agree with the GuideLLM report."""
        with tempfile.TemporaryDirectory() as directory:
            row = completed_chat_row()
            result_file = result_path(Path(directory), row["config_hash"], "chat-1")
            row = prepare_row_artifacts(row, result_file)
            write_result(result_file, row)
            fabricated_row = row | {"run_id": "fabricated", "guidellm_run_id": "fabricated"}
            result_file.write_text(json.dumps(fabricated_row), encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "raw GuideLLM report mismatch: guidellm_run_id"
            ):
                has_recorded_result(result_file, row["config_hash"], "chat-1")

    def test_raw_report_stream_count_matches_point_identity(self) -> None:
        """A saved load point must use the report's actual stream count."""
        with tempfile.TemporaryDirectory() as directory:
            row = completed_chat_row(stream_count=2)
            result_file = result_path(Path(directory), row["config_hash"], "chat-2")
            row = prepare_row_artifacts(row, result_file)
            report_path = result_file.parent / row["raw_guidellm_report"]
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["benchmarks"][0]["config"]["strategy"]["streams"] = 1
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "raw GuideLLM report mismatch: target_concurrency"
            ):
                write_result(result_file, row)
            result_file.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "raw GuideLLM report mismatch: target_concurrency"
            ):
                has_recorded_result(result_file, row["config_hash"], "chat-2")

    def test_raw_report_scenario_matches_workload_tokens(self) -> None:
        """A RAG result cannot use a chat-sized raw GuideLLM scenario."""
        with tempfile.TemporaryDirectory() as directory:
            row = completed_chat_row()
            row["workload"] = "rag"
            row["point_name"] = "rag-1"
            row["target_prompt_tokens"], row["target_output_tokens"] = WORKLOAD_TOKENS["rag"]
            result_file = result_path(Path(directory), row["config_hash"], "rag-1")
            row = prepare_row_artifacts(row, result_file)
            report_path = result_file.parent / row["raw_guidellm_report"]
            report = json.loads(report_path.read_text(encoding="utf-8"))
            for field_name, mismatched_target in (
                ("prompt_tokens", 512), ("output_tokens", 256)
            ):
                with self.subTest(field_name=field_name):
                    report["config"]["spec"]["data"][0][field_name] = mismatched_target
                    report_path.write_text(json.dumps(report), encoding="utf-8")
                    with self.assertRaisesRegex(
                        ValueError, "raw GuideLLM report mismatch: target_"
                    ):
                        write_result(result_file, row)
                    result_file.write_text(json.dumps(row), encoding="utf-8")
                    with self.assertRaisesRegex(
                        ValueError, "raw GuideLLM report mismatch: target_"
                    ):
                        has_recorded_result(result_file, row["config_hash"], "rag-1")
                    report["config"]["spec"]["data"][0][field_name] = row[
                        f"target_{field_name}"
                    ]

    def test_raw_report_scenario_types_match_runner(self) -> None:
        """A saved point cannot claim a different GuideLLM runner type."""
        with tempfile.TemporaryDirectory() as directory:
            row = completed_chat_row()
            result_file = result_path(Path(directory), row["config_hash"], "chat-1")
            row = prepare_row_artifacts(row, result_file)
            report_path = result_file.parent / row["raw_guidellm_report"]
            report = json.loads(report_path.read_text(encoding="utf-8"))
            scenario = report["config"]["spec"]
            strategy = report["benchmarks"][0]["config"]["strategy"]
            discriminators = (
                scenario["backend"], scenario["tokenizer"], scenario["profile"],
                scenario["metrics"], strategy,
            )
            for component in discriminators:
                field_name = "type_" if component is strategy else "kind"
                original_kind = component[field_name]
                with self.subTest(field_name=field_name, original_kind=original_kind):
                    component[field_name] = "unexpected"
                    report_path.write_text(json.dumps(report), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "raw GuideLLM report mismatch"):
                        write_result(result_file, row)
                    result_file.write_text(json.dumps(row), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "raw GuideLLM report mismatch"):
                        has_recorded_result(result_file, row["config_hash"], "chat-1")
                    component[field_name] = original_kind

    def test_fabricated_metric_peak_is_rejected_against_archive(self) -> None:
        """A stored peak cannot exceed the archived sampled gauges."""
        with tempfile.TemporaryDirectory() as directory:
            row = completed_chat_row()
            result_file = result_path(Path(directory), row["config_hash"], "chat-1")
            row = prepare_row_artifacts(row, result_file)
            write_result(result_file, row)
            fabricated_row = row | {"metrics_peak_waiting_requests": 5.0}
            result_file.write_text(json.dumps(fabricated_row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "metrics archive peak mismatch"):
                has_recorded_result(result_file, row["config_hash"], "chat-1")

    def test_raw_report_reconciles_latency_rate_status_and_tokens(self) -> None:
        """Each persisted GuideLLM summary must match the saved report."""
        with tempfile.TemporaryDirectory() as directory:
            row = completed_chat_row()
            result_file = result_path(Path(directory), row["config_hash"], "chat-1")
            row = prepare_row_artifacts(row, result_file)
            write_result(result_file, row)
            mutations = (
                {"ttft_p95_seconds": 1.2},
                {"output_tokens_per_second": 11.0, "goodput_tokens_per_second": 11.0},
                {"errored_requests": 1, "total_requests": 3},
                {"request_total_output_tokens": 600},
            )
            for changes in mutations:
                with self.subTest(changes=changes):
                    result_file.write_text(json.dumps(row | changes), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "raw GuideLLM report mismatch"):
                        has_recorded_result(result_file, row["config_hash"], "chat-1")

    def test_absolute_result_resumes_after_changing_working_directory(self) -> None:
        """Raw paths are interpreted beside their result row, not under cwd."""
        with tempfile.TemporaryDirectory() as directory:
            row = completed_chat_row()
            result_file = result_path(Path(directory), row["config_hash"], "chat-1")
            row = prepare_row_artifacts(row, result_file)
            self.assertTrue(write_result(result_file, row))
            original_directory = Path.cwd()
            try:
                os.chdir("/tmp")
                self.assertTrue(has_recorded_result(result_file, row["config_hash"], "chat-1"))
            finally:
                os.chdir(original_directory)

    def test_escaped_metrics_path_is_rejected_on_write_and_resume(self) -> None:
        """A row cannot reference a metrics file outside its result point."""
        with tempfile.TemporaryDirectory() as directory:
            row = completed_chat_row()
            result_file = result_path(Path(directory), row["config_hash"], "chat-1")
            row = prepare_row_artifacts(row, result_file)
            escaped_path = Path(directory) / "outside.prom"
            escaped_path.write_text("sample", encoding="utf-8")
            escaped_row = row | {"raw_metrics_snapshot": str(escaped_path)}
            with self.assertRaisesRegex(ValueError, "raw_metrics_snapshot"):
                write_result(result_file, escaped_row)
            result_file.write_text(json.dumps(escaped_row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "raw_metrics_snapshot"):
                has_recorded_result(result_file, row["config_hash"], "chat-1")

    def test_row_cannot_reside_under_another_configuration_directory(self) -> None:
        """The on-disk path must use the embedded configuration hash."""
        with tempfile.TemporaryDirectory() as directory:
            row = completed_chat_row()
            wrong_path = Path(directory) / "wrong" / "chat-1.json"
            row = prepare_row_artifacts(row, wrong_path)
            with self.assertRaisesRegex(ValueError, "result key mismatch"):
                write_result(wrong_path, row)
            wrong_path.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "result path does not match"):
                has_recorded_result(wrong_path, row["config_hash"], "chat-1")

    def test_failed_replace_cleans_up_temporary_file(self) -> None:
        """A failed atomic replacement leaves no partial row."""
        with tempfile.TemporaryDirectory() as directory:
            row = completed_chat_row()
            result_file = result_path(Path(directory), row["config_hash"], "chat-1")
            row = prepare_row_artifacts(row, result_file)
            with patch("harness.os.replace", side_effect=OSError("disk failure")):
                with self.assertRaises(OSError):
                    write_result(result_file, row)
            self.assertFalse(result_file.exists())
            self.assertEqual(list(result_file.parent.glob("*.tmp")), [])


class SelectionResumeTests(unittest.TestCase):
    """A CLI point selection does not change the identity of a point."""

    def test_subset_and_supported_set_extensions_reuse_chat_one(self) -> None:
        """Subset choice and later supported streams leave point keys stable."""
        inspect_result = subprocess.CompletedProcess([], 0, stdout="sha256:fake\n")
        with tempfile.TemporaryDirectory() as directory:
            with patch("harness.subprocess.run", return_value=inspect_result):
                with patch("harness.run_simulator", return_value=nullcontext("http://localhost")):
                    with patch(
                        "harness.run_guidellm_point", side_effect=fake_guidellm_point,
                    ) as run_point:
                        with patch("harness.plot_curve"), patch("builtins.print"):
                            for selection in (("1",), ("1", "2", "4", "8")):
                                command = [
                                    "harness.py", "--duration-seconds", "10",
                                    "--results-dir", directory, "--streams", *selection,
                                ]
                                with patch("sys.argv", command):
                                    main()
                            with patch("harness.STREAM_COUNTS", (1, 2, 4, 8, 16)):
                                extended_command = [
                                    "harness.py", "--duration-seconds", "10",
                                    "--results-dir", directory, "--streams",
                                    "1", "2", "4", "8", "16",
                                ]
                                with patch("sys.argv", extended_command):
                                    main()
            self.assertEqual(run_point.call_count, 10)
            self.assertEqual(
                sum(call.args[1:3] == ("chat", 1) for call in run_point.call_args_list),
                1,
            )
            self.assertEqual(len(list(Path(directory).glob("*/chat-1.json"))), 1)
            self.assertEqual(len(list(Path(directory).iterdir())), 1)


class SimulatorLifecycleTests(unittest.TestCase):
    """Check that failures and normal exits both release the created container."""

    def test_simulator_is_stopped_after_use(self) -> None:
        """Normal context exit stops the specific container it started."""
        docker_results = [
            subprocess.CompletedProcess([], 0, stdout="container-123\n"),
            subprocess.CompletedProcess([], 0, stdout="127.0.0.1:49153\n"),
            subprocess.CompletedProcess([], 0, stdout="container-123\n"),
        ]
        with patch("harness.subprocess.run", side_effect=docker_results) as docker_run:
            with patch("harness.wait_for_simulator") as readiness_check:
                with run_simulator() as base_url:
                    self.assertEqual(base_url, "http://127.0.0.1:49153")
        readiness_check.assert_called_once_with("http://127.0.0.1:49153")
        self.assertEqual(docker_run.call_args_list[-1].args[0], ["docker", "stop", "container-123"])

    def test_simulator_is_stopped_when_readiness_fails(self) -> None:
        """Startup failure also releases the created container."""
        docker_results = [
            subprocess.CompletedProcess([], 0, stdout="container-123\n"),
            subprocess.CompletedProcess([], 0, stdout="127.0.0.1:49153\n"),
            subprocess.CompletedProcess([], 0, stdout="container-123\n"),
        ]
        with patch("harness.subprocess.run", side_effect=docker_results) as docker_run:
            with patch("harness.wait_for_simulator", side_effect=TimeoutError):
                with self.assertRaises(TimeoutError), run_simulator():
                    pass
        self.assertEqual(docker_run.call_args_list[-1].args[0], ["docker", "stop", "container-123"])


class GuideLLMCommandTests(unittest.TestCase):
    """Keep each profile bound to one reproducible curve point."""

    def test_rag_point_uses_full_context_and_fixed_duration(self) -> None:
        """RAG keeps its target length and includes warmup outside measurement."""
        command = guidellm_command(
            "http://127.0.0.1:49153", "rag", 4, 60, Path("results/raw.json")
        )
        self.assertIn("kind=concurrent,streams=4,warmup=2", command)
        self.assertIn("kind=max_duration,seconds=62", command)
        self.assertIn("kind=synthetic_text,prompt_tokens=3000,output_tokens=200", command)
        self.assertIn("kind=huggingface_auto,model=Qwen/Qwen3-8B", command)

    def test_invalid_point_is_rejected(self) -> None:
        """A zero-concurrency profile is rejected before GuideLLM runs."""
        with self.assertRaises(ValueError):
            guidellm_command("http://localhost:8000", "chat", 0, 60, Path("raw.json"))


class GuideLLMReportTests(unittest.TestCase):
    """Use measured-window aggregates instead of request completion buckets."""

    def test_parser_uses_total_window_and_keeps_failure_counts(self) -> None:
        """Measured event aggregates survive warmup classification and failures."""
        report = {
            "metadata": {"guidellm_version": metadata.version("guidellm")},
            "benchmarks": [{
                "config": {"run_id": "test-run"},
                "duration": 60.0,
                "warmup_duration": 2.0,
                "metrics": {
                    "request_totals": {
                        "successful": 3, "errored": 1, "incomplete": 1, "total": 5,
                    },
                    "output_tokens_per_second": {"total": {"mean": 52.0}},
                    "prompt_token_count": {"total": {"total_sum": 2_000.0}},
                    "output_token_count": {"total": {"total_sum": 600.0}},
                    "time_to_first_token_ms": {
                        "successful": {"count": 0, "percentiles": {"p50": 0, "p95": 0}},
                        "total": {"count": 4, "percentiles": {"p50": 500, "p95": 3_000}},
                    },
                    "inter_token_latency_ms": {
                        "total": {"count": 500, "percentiles": {"p50": 20, "p95": 150}},
                    },
                },
            }],
        }
        parsed = parse_guidellm_report(report)
        self.assertEqual(parsed["ttft_p95_seconds"], 3.0)
        self.assertEqual(parsed["itl_p95_seconds"], 0.15)
        self.assertEqual(parsed["output_tokens_per_second"], 52.0)
        self.assertEqual(parsed["errored_requests"], 1)
        self.assertEqual(parsed["incomplete_requests"], 1)
        self.assertEqual(parsed["request_total_output_tokens"], 600)

    def test_parser_rejects_missing_latency_samples(self) -> None:
        """A run with no measured TTFT cannot become a valid SLO point."""
        report = {
            "metadata": {"guidellm_version": metadata.version("guidellm")},
            "benchmarks": [{
                "config": {"run_id": "test-run"},
                "duration": 1.0,
                "warmup_duration": 0.0,
                "metrics": {
                    "request_totals": {
                        "successful": 0, "errored": 1, "incomplete": 0, "total": 1,
                    },
                    "output_tokens_per_second": {"total": {"mean": 0.0}},
                    "prompt_token_count": {"total": {"total_sum": 0.0}},
                    "output_token_count": {"total": {"total_sum": 0.0}},
                    "time_to_first_token_ms": {
                        "total": {"count": 0, "percentiles": {"p50": 0, "p95": 0}},
                    },
                    "inter_token_latency_ms": {
                        "total": {"count": 0, "percentiles": {"p50": 0, "p95": 0}},
                    },
                },
            }],
        }
        with self.assertRaisesRegex(ValueError, "no measured ttft samples"):
            parse_guidellm_report(report)

    def test_parser_rejects_report_from_different_guidellm_version(self) -> None:
        """A different installed GuideLLM cannot silently share result identity."""
        report = {"metadata": {"guidellm_version": "0.0.0"}, "benchmarks": []}
        with patch("harness.metadata.version", return_value="9.9.9"):
            with self.assertRaisesRegex(ValueError, "report version differs"):
                parse_guidellm_report(report)

    def test_curve_inputs_are_sorted_and_ignore_missing_points(self) -> None:
        """Partial curves render only completed rows in concurrency order."""
        with tempfile.TemporaryDirectory() as directory:
            results_directory = Path(directory)
            for stream_count in (4, 1):
                point_name = f"chat-{stream_count}"
                row = completed_chat_row(stream_count)
                path = result_path(results_directory, row["config_hash"], point_name)
                row = prepare_row_artifacts(row, path)
                write_result(path, row)
            rows = load_curve(results_directory, row["config_hash"], "chat")
            self.assertEqual([row["target_concurrency"] for row in rows], [1, 4])

    def test_intermediate_metric_404_is_counted_without_losing_peak(self) -> None:
        """The archive retains a transient peak missing from the final snapshot."""
        process = Mock()
        process.poll.side_effect = [None, None, 0]
        not_found = HTTPError("http://localhost/metrics", 404, "not found", None, None)
        peak_snapshot = 'vllm:num_requests_waiting{model_name="qwen"} 3\n'
        final_snapshot = 'vllm:num_requests_waiting{model_name="qwen"} 0\n'
        with tempfile.TemporaryDirectory() as directory:
            captures_path = Path(directory) / "metrics.jsonl"
            with patch(
                "harness.read_metrics_snapshot",
                side_effect=[not_found, peak_snapshot, final_snapshot],
            ):
                with patch("harness.time.sleep"):
                    peaks, last_snapshot, failures = observe_metrics(
                        "http://localhost", process, captures_path
                    )
            captured_scrapes = [
                json.loads(line) for line in captures_path.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(failures, 1)
        self.assertEqual(peaks["vllm:num_requests_waiting"], 3.0)
        self.assertEqual(last_snapshot, final_snapshot)
        self.assertEqual(
            [scrape["prometheus"] for scrape in captured_scrapes],
            [peak_snapshot, final_snapshot],
        )

    def test_metric_timeout_is_counted_without_discarding_next_scrape(self) -> None:
        """A transient socket timeout does not abort the measured point."""
        process = Mock()
        process.poll.side_effect = [None, 0]
        snapshot = 'vllm:num_requests_waiting{model_name="qwen"} 2\n'
        with tempfile.TemporaryDirectory() as directory:
            captures_path = Path(directory) / "metrics.jsonl"
            with patch(
                "harness.read_metrics_snapshot",
                side_effect=[TimeoutError("timed out"), snapshot],
            ):
                with patch("harness.time.sleep"):
                    peaks, last_snapshot, failures = observe_metrics(
                        "http://localhost", process, captures_path
                    )
            captured_scrapes = [
                json.loads(line) for line in captures_path.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(failures, 1)
        self.assertEqual(peaks["vllm:num_requests_waiting"], 2.0)
        self.assertEqual(last_snapshot, snapshot)
        self.assertEqual([scrape["prometheus"] for scrape in captured_scrapes], [snapshot])

if __name__ == "__main__":
    unittest.main()
