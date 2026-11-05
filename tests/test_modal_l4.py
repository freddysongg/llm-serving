"""Local checks for the remote-only P1 L4 smoke path."""

import io
import json
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, call, patch
from importlib import metadata

from harness import parse_guidellm_report
from modal_l4 import (
    COUNTER_NAMES,
    GAUGE_NAMES,
    MEASURED_SECONDS,
    MODEL_NAME,
    MODEL_REVISION,
    MODEL_SPECS,
    POINT_FUNCTION_TIMEOUT_SECONDS,
    RAW_FILES,
    SERVER_STARTUP_TIMEOUT_SECONDS,
    SERVER_URL,
    VLLM_VERSION,
    capture_measured_profile,
    existing_point,
    gauge_peaks,
    metric_counter_deltas,
    model_spec,
    point_configuration,
    point_guidellm_command,
    point_path,
    publish_point,
    read_metrics,
    run_benchmark_point,
    run_image_preflight,
    run_profile,
    run_smoke,
    stage_weights,
    stop_server,
    stream_chat_completion,
    validate_metrics_evidence,
    validate_report_evidence,
    vllm_command,
    wait_for_health,
)
from p1_gpu import active_gpu_window, collect_gpu_sample, summarize_gpu_samples


def guide_report(configuration: dict[str, object], duration: int) -> dict[str, object]:
    """Match the P0-observed GuideLLM 0.8.1 shape for a measured point."""
    data_specification = {
        "kind": "synthetic_text",
        "prompt_tokens": configuration["prompt_tokens"],
        "output_tokens": configuration["output_tokens"],
    }
    if configuration["prefix_count"]:
        data_specification["prefix_buckets"] = [{
            "bucket_weight": 100,
            "prefix_count": configuration["prefix_count"],
            "prefix_tokens": configuration["prefix_tokens"],
        }]
    return {
        "metadata": {"guidellm_version": metadata.version("guidellm")},
        "config": {"spec": {
            "backend": {"kind": "openai_http", "model": configuration["model"]},
            "tokenizer": {"kind": "huggingface_auto", "model": configuration["model_path"]},
            "data": [data_specification],
            "profile": {
                "kind": "concurrent", "streams": [configuration["concurrency"]],
                "warmup": {"mode": "prefer_duration", "percent": 0.0, "value": None},
            },
            "constraints": [{"kind": "max_duration", "seconds": duration}],
        }},
        "benchmarks": [{
            "config": {"run_id": "remote-run-1"},
            "duration": duration,
            "warmup_duration": 0,
            "scheduler_metrics": {
                "measure_start_time": 2.0,
                "measure_end_time": 2.0 + duration,
            },
            "metrics": {
                "request_totals": {
                    "total": 4, "successful": 4, "errored": 0, "incomplete": 0,
                },
                "output_tokens_per_second": {"total": {"mean": 12.0}},
                "prompt_token_count": {"total": {"total_sum": 2048}},
                "output_token_count": {"total": {"total_sum": 1024}},
                "time_to_first_token_ms": {"total": {
                    "count": 4, "percentiles": {"p50": 1000, "p95": 2000},
                }},
                "inter_token_latency_ms": {"total": {
                    "count": 4, "percentiles": {"p50": 80, "p95": 120},
                }},
            },
        }],
    }


class HttpResponse(io.BytesIO):
    """A byte-stream response with the status exposed by urllib."""

    status = 200


class RemoteSmokeTests(unittest.TestCase):
    """Keep the first paid GPU invocation bounded and verifiable."""

    def test_modal_cli_requires_explicit_stage_or_smoke(self) -> None:
        """The default command must not redownload weights before a GPU retry."""
        script = Path(__file__).resolve().parents[1] / "modal_l4.py"
        modal_cli = Path(sys.executable).with_name("modal")
        for function_name in ("stage_weights", "smoke_l4", "benchmark_point"):
            command = subprocess.run(
                [str(modal_cli), "run", f"{script}::{function_name}", "--help"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(command.returncode, 0, command.stderr)
            self.assertIn(function_name, command.stdout)
            if function_name != "smoke_l4":
                self.assertIn("--model-format", command.stdout)
            if function_name == "benchmark_point":
                self.assertIn("--setting", command.stdout)
        default_command = subprocess.run(
            [str(modal_cli), "run", str(script), "--help"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertNotEqual(default_command.returncode, 0)

    def test_server_command_uses_pinned_volume_snapshot(self) -> None:
        """The server must never resolve model weights on the Mac."""
        command = vllm_command(Path("/models/pinned"))
        self.assertEqual(command[:3], ["vllm", "serve", "/models/pinned"])
        self.assertEqual(command[command.index("--served-model-name") + 1], MODEL_NAME)
        self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
        self.assertEqual(command[command.index("--dtype") + 1], "bfloat16")
        self.assertEqual(command[command.index("--max-model-len") + 1], "4096")
        self.assertEqual(
            command[command.index("--default-chat-template-kwargs") + 1],
            '{"enable_thinking":false}',
        )
        self.assertEqual(len(MODEL_REVISION), 40)
        self.assertEqual(VLLM_VERSION, "0.21.0")

    def test_model_formats_bind_snapshot_commands_and_point_keys(self) -> None:
        """A format change cannot reuse BF16 weights or a BF16 completion row."""
        expected = {
            "bf16": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
            "fp8": ("Qwen/Qwen3-8B-FP8", "220b46e3b2180893580a4454f21f22d3ebb187d3"),
            "awq": ("Qwen/Qwen3-8B-AWQ", "4da05a8edb55c6046cce958586c33b61da07bb79"),
        }
        self.assertEqual(MODEL_SPECS, expected)
        point_keys = set()
        for model_format, (model_name, revision) in expected.items():
            selected_name, selected_revision, selected_path = model_spec(model_format)
            self.assertEqual((selected_name, selected_revision), (model_name, revision))
            self.assertEqual(selected_path.parent, Path("/models"))
            self.assertIn(revision[:12], selected_path.name)
            configuration = point_configuration("chat", 1, 0, model_format)
            self.assertEqual(configuration["model_format"], model_format)
            self.assertEqual(configuration["model"], model_name)
            self.assertEqual(configuration["model_revision"], revision)
            self.assertEqual(configuration["model_path"], str(selected_path))
            server_command = configuration["server_command"]
            self.assertEqual(server_command[server_command.index("--served-model-name") + 1],
                             model_name)
            guide_command = point_guidellm_command(
                configuration, Path("/tmp/report.json"), MEASURED_SECONDS
            )
            self.assertIn(
                f"model={model_name}", guide_command[guide_command.index("--backend") + 1]
            )
            self.assertIn(str(selected_path),
                          guide_command[guide_command.index("--tokenizer") + 1])
            point_keys.add(point_path(Path("/results"), configuration))
        self.assertEqual(len(point_keys), len(expected))
        self.assertEqual(point_configuration("chat", 1, 0)["model_format"], "bf16")
        with self.assertRaisesRegex(ValueError, "unknown model format"):
            model_spec("missing")

    def test_stage_weights_uses_selected_remote_snapshot(self) -> None:
        """CPU staging must download the requested pinned format into its own path."""
        with (
            patch("modal_l4.model_volume.commit") as commit,
            patch("modal_l4.importlib.import_module") as import_module,
            self.assertWarnsRegex(UserWarning, "executing locally"),
        ):
            stage_weights.local(model_format="awq")
        import_module.assert_called_once_with("huggingface_hub")
        import_module.return_value.snapshot_download.assert_called_once_with(
            repo_id="Qwen/Qwen3-8B-AWQ",
            revision="4da05a8edb55c6046cce958586c33b61da07bb79",
            local_dir="/models/qwen3-8b-awq-4da05a8edb55",
        )
        commit.assert_called_once_with()

    def test_health_check_rejects_server_exit(self) -> None:
        """A failed launch cannot be mistaken for a ready backend."""
        process = Mock()
        process.poll.return_value = 17
        with self.assertRaisesRegex(RuntimeError, "code 17"):
            wait_for_health(process)

    def test_stream_requires_content_and_done_marker(self) -> None:
        """The smoke only succeeds after a content chunk and stream end."""
        event = json.dumps({"choices": [{"delta": {"content": "ready"}}]})
        response = HttpResponse(f"data: {event}\n\ndata: [DONE]\n\n".encode("utf-8"))
        with patch("modal_l4.urlopen", return_value=response) as open_url:
            first_content_seconds, request_seconds, raw_events = stream_chat_completion()
        self.assertGreaterEqual(first_content_seconds, 0)
        self.assertGreaterEqual(request_seconds, first_content_seconds)
        self.assertEqual(raw_events, [f"data: {event}", "data: [DONE]"])
        request = open_url.call_args.args[0]
        self.assertEqual(request.full_url, f"{SERVER_URL}/v1/chat/completions")
        self.assertEqual(request.get_method(), "POST")
        request_body = json.loads(request.data.decode("utf-8"))
        self.assertEqual(request_body["model"], MODEL_NAME)
        self.assertIs(request_body["stream"], True)
        self.assertEqual(request_body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertIs(point_configuration("chat", 1, 0)["thinking_enabled"], False)

        incomplete = HttpResponse(f"data: {event}\n\n".encode("utf-8"))
        with patch("modal_l4.urlopen", return_value=incomplete):
            with self.assertRaisesRegex(ValueError, "completion marker"):
                stream_chat_completion()

    def test_metrics_capture_requires_real_vllm_samples(self) -> None:
        """An unrelated metrics endpoint cannot satisfy the smoke."""
        with patch(
            "modal_l4.urlopen", return_value=HttpResponse(b"# HELP vllm:test\nvllm:test 1\n")
        ):
            self.assertIn("vllm:test", read_metrics())
        with patch("modal_l4.urlopen", return_value=HttpResponse(b"# HELP vllm:test\n")):
            with self.assertRaisesRegex(ValueError, "no vllm samples"):
                read_metrics()
        with patch("modal_l4.urlopen", return_value=HttpResponse(b"vllm:test invalid\n")):
            with self.assertRaisesRegex(ValueError, "no vllm samples"):
                read_metrics()
        with patch(
            "modal_l4.urlopen",
            return_value=HttpResponse(b"vllm:test invalid 1730000000000\n"),
        ):
            with self.assertRaisesRegex(ValueError, "no vllm samples"):
                read_metrics()
        timestamped_sample = b'vllm:test{model="a b c"} 1 1730000000000\n'
        with patch("modal_l4.urlopen", return_value=HttpResponse(timestamped_sample)):
            self.assertIn("vllm:test", read_metrics())
        with patch("modal_l4.urlopen", return_value=HttpResponse(b"unrelated 1\n")):
            with self.assertRaisesRegex(ValueError, "no vllm samples"):
                read_metrics()

    def test_smoke_persists_raw_evidence_and_stops_server(self) -> None:
        """A completed request retains raw evidence and cleans up."""
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model"
            model_path.mkdir()
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            results_root = Path(directory) / "results"
            process = MagicMock(pid=1234)
            process.__enter__.return_value = process
            with (
                patch("modal_l4.subprocess.Popen", return_value=process) as launch,
                patch("modal_l4.wait_for_health", return_value=1.5),
                patch(
                    "modal_l4.stream_chat_completion",
                    return_value=(0.2, 0.4, ['data: {"choices":[]}', "data: [DONE]"]),
                ),
                patch("modal_l4.read_metrics", return_value="vllm:test 1\n"),
                patch("modal_l4.stop_server") as stop,
            ):
                summary = run_smoke(model_path, results_root)
            run_directory = results_root / "smoke" / str(summary["run_id"])
            self.assertEqual(summary["server_startup_seconds"], 1.5)
            self.assertEqual(summary["model_revision"], MODEL_REVISION)
            self.assertTrue((run_directory / "server.log").is_file())
            self.assertEqual(
                (run_directory / "stream.sse").read_text(encoding="utf-8"),
                'data: {"choices":[]}\n\ndata: [DONE]\n\n',
            )
            self.assertEqual(
                (run_directory / "metrics.prom").read_text(encoding="utf-8"),
                "vllm:test 1\n",
            )
            self.assertEqual(
                json.loads((run_directory / "summary.json").read_text(encoding="utf-8")),
                summary,
            )
            self.assertTrue(launch.call_args.kwargs["start_new_session"])
            self.assertEqual(launch.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")
            stop.assert_called_once_with(process)

    def test_request_failure_still_stops_server(self) -> None:
        """A failed request cannot leave the owned server running."""
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model"
            model_path.mkdir()
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            results_root = Path(directory) / "results"
            process = MagicMock(pid=1234)
            process.__enter__.return_value = process
            with (
                patch("modal_l4.subprocess.Popen", return_value=process),
                patch("modal_l4.wait_for_health", return_value=1.5),
                patch(
                    "modal_l4.stream_chat_completion",
                    side_effect=RuntimeError("request failed"),
                ),
                patch("modal_l4.stop_server") as stop,
            ):
                with self.assertRaisesRegex(RuntimeError, "request failed"):
                    run_smoke(model_path, results_root)
            stop.assert_called_once_with(process)
            self.assertEqual(list(results_root.glob("smoke/*/summary.json")), [])

    def test_metrics_failure_preserves_completed_stream(self) -> None:
        """A failed scrape still leaves the paid request's raw response."""
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model"
            model_path.mkdir()
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            results_root = Path(directory) / "results"
            process = MagicMock(pid=1234)
            process.__enter__.return_value = process
            with (
                patch("modal_l4.subprocess.Popen", return_value=process),
                patch("modal_l4.wait_for_health", return_value=1.5),
                patch(
                    "modal_l4.stream_chat_completion",
                    return_value=(0.2, 0.4, ["data: {}", "data: [DONE]"]),
                ),
                patch("modal_l4.read_metrics", side_effect=RuntimeError("metrics failed")),
                patch("modal_l4.stop_server") as stop,
            ):
                with self.assertRaisesRegex(RuntimeError, "metrics failed"):
                    run_smoke(model_path, results_root)
            run_directory = next((results_root / "smoke").iterdir())
            self.assertEqual(
                (run_directory / "stream.sse").read_text(encoding="utf-8"),
                "data: {}\n\ndata: [DONE]\n\n",
            )
            self.assertFalse((run_directory / "summary.json").exists())
            stop.assert_called_once_with(process)

    def test_cleanup_failure_does_not_mark_smoke_complete(self) -> None:
        """A summary must not claim success while its server still runs."""
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model"
            model_path.mkdir()
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            results_root = Path(directory) / "results"
            process = MagicMock(pid=1234)
            process.__enter__.return_value = process
            with (
                patch("modal_l4.subprocess.Popen", return_value=process),
                patch("modal_l4.wait_for_health", return_value=1.5),
                patch(
                    "modal_l4.stream_chat_completion",
                    return_value=(0.2, 0.4, ["data: {}", "data: [DONE]"]),
                ),
                patch("modal_l4.read_metrics", return_value="vllm:test 1\n"),
                patch("modal_l4.stop_server", side_effect=RuntimeError("cleanup failed")),
            ):
                with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
                    run_smoke(model_path, results_root)
            self.assertEqual(list(results_root.glob("smoke/*/summary.json")), [])

    def test_stubborn_server_is_killed_as_its_own_process_group(self) -> None:
        """A process that ignores SIGTERM gets a bounded SIGKILL."""
        process = Mock(pid=1234)
        process.wait.side_effect = [
            subprocess.TimeoutExpired(cmd="vllm", timeout=10),
            0,
        ]
        with patch("modal_l4.os.killpg") as kill_group:
            stop_server(process)
        self.assertEqual(
            kill_group.call_args_list,
            [call(1234, signal.SIGTERM), call(1234, signal.SIGKILL)],
        )
        self.assertEqual(process.wait.call_count, 2)


class BenchmarkPointTests(unittest.TestCase):
    """Exercise P1 point identity, evidence, and bounded lifecycle locally."""

    def test_gpu_telemetry_is_required_raw_evidence(self) -> None:
        """A completed point must retain measured-window GPU samples."""
        self.assertIn("gpu.jsonl", RAW_FILES)

    def test_gpu_evidence_schema_has_distinct_key_from_legacy_points(self) -> None:
        """Older points without GPU samples remain separate diagnostic evidence."""
        current = point_configuration("chat", 1, 0)
        self.assertEqual(current["gpu_telemetry_schema"], 2)
        legacy = {key: field for key, field in current.items()
                  if key != "gpu_telemetry_schema"}
        self.assertNotEqual(point_path(Path("/results"), current),
                            point_path(Path("/results"), legacy))

    def test_gpu_query_parses_nvidia_csv_and_rejects_malformed_rows(self) -> None:
        """Only one numeric, physically possible L4 sample is accepted."""
        with patch("p1_gpu.subprocess.run") as query:
            query.return_value = Mock(returncode=0, stdout="31, 2048, 23034\n")
            with patch("p1_gpu.time.time", return_value=12.5):
                self.assertEqual(collect_gpu_sample(), {
                    "unix_time_seconds": 12.5,
                    "utilization_percent": 31,
                    "memory_used_mib": 2048,
                    "memory_total_mib": 23034,
                })
            self.assertIn("--format=csv,noheader,nounits", query.call_args.args[0])
            query.return_value.stdout = "N/A, 2048, 23034\n"
            with self.assertRaisesRegex(ValueError, "nonnumeric"):
                collect_gpu_sample()
            query.return_value.stdout = "110, 2048, 23034\n"
            with self.assertRaisesRegex(ValueError, "out-of-range"):
                collect_gpu_sample()

    def test_gpu_window_requires_authoritative_active_timestamps(self) -> None:
        """Missing, invalid, or out-of-bracket GuideLLM times cannot publish a row."""
        report = guide_report(point_configuration("chat", 1, 0), 60)
        self.assertEqual(active_gpu_window(report, 1, 65, 60), (2, 62))
        scheduler = report["benchmarks"][0]["scheduler_metrics"]
        del scheduler["measure_end_time"]
        with self.assertRaisesRegex(ValueError, "missing"):
            active_gpu_window(report, 1, 65, 60)
        scheduler["measure_end_time"] = "62"
        with self.assertRaisesRegex(ValueError, "invalid"):
            active_gpu_window(report, 1, 65, 60)
        scheduler["measure_end_time"] = 66
        with self.assertRaisesRegex(ValueError, "outside"):
            active_gpu_window(report, 1, 65, 60)

    def test_gpu_archive_requires_valid_measured_window_coverage(self) -> None:
        """A missing, malformed, or sparse archive cannot back a completed point."""
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "gpu.jsonl"
            with self.assertRaises(FileNotFoundError):
                summarize_gpu_samples(archive_path, 2, 62)
            archive_path.write_text("{bad json\n", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                summarize_gpu_samples(archive_path, 2, 62)
            samples = [{
                "unix_time_seconds": 2 + index,
                "utilization_percent": index % 100,
                "memory_used_mib": 1000 + index,
                "memory_total_mib": 23034,
            } for index in range(60)]
            archive_path.write_text("\n".join(map(json.dumps, samples)) + "\n",
                                    encoding="utf-8")
            summary = summarize_gpu_samples(archive_path, 2, 62)
            self.assertEqual(summary["sample_count"], 60)
            self.assertEqual(summary["peak_utilization_percent"], 59)
            self.assertEqual(summary["mean_memory_used_mib"], 1029.5)
            self.assertEqual(summary["peak_memory_used_mib"], 1059)
            samples.append({
                "unix_time_seconds": 63,
                "utilization_percent": 100,
                "memory_used_mib": 21000,
                "memory_total_mib": 23034,
            })
            archive_path.write_text("\n".join(map(json.dumps, samples)) + "\n",
                                    encoding="utf-8")
            summary = summarize_gpu_samples(archive_path, 2, 62)
            self.assertEqual(summary["sample_count"], 60)
            self.assertEqual(summary["peak_utilization_percent"], 59)
            self.assertEqual(summary["peak_memory_used_mib"], 1059)
            archive_path.write_text(json.dumps(samples[0]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "too few"):
                summarize_gpu_samples(archive_path, 2, 62)
            samples[30]["utilization_percent"] = "N/A"
            archive_path.write_text("\n".join(map(json.dumps, samples)) + "\n",
                                    encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid sample"):
                summarize_gpu_samples(archive_path, 2, 62)

    def test_point_identity_changes_with_every_experiment_dimension(self) -> None:
        """A changed repeat or pinned setting must never resume another point."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = point_configuration("chat", 1, 0)
            self.assertEqual(baseline, point_configuration("chat", 1, 0))
            keys = {
                point_path(root, point_configuration("chat", 1, 0)),
                point_path(root, point_configuration("chat", 2, 0)),
                point_path(root, point_configuration("chat", 1, 1)),
                point_path(root, point_configuration("rag", 1, 0)),
            }
            changed_revision = dict(baseline, model_revision="different")
            keys.add(point_path(root, changed_revision))
            changed_version = dict(baseline, guidellm_version="different")
            keys.add(point_path(root, changed_version))
            changed_transformers = dict(baseline, transformers_version="different")
            keys.add(point_path(root, changed_transformers))
            changed_thinking = dict(baseline, thinking_enabled=True)
            keys.add(point_path(root, changed_thinking))
            self.assertEqual(len(keys), 8)
        for workload, concurrency, repeat in (
            ("other", 1, 0), ("chat", 0, 0), ("chat", 1, -1)
        ):
            with self.assertRaises(ValueError):
                point_configuration(workload, concurrency, repeat)

    def test_long_validation_duration_is_bounded_and_has_its_own_key(self) -> None:
        """Long validation cannot overwrite or silently change the 60s sweep."""
        default = point_configuration("chat", 1, 0)
        self.assertEqual(default, point_configuration("chat", 1, 0,
                                                      measured_seconds=60))
        configurations = [
            point_configuration("chat", 1, 0, measured_seconds=seconds)
            for seconds in (60, 300, 600, 900, 1200)
        ]
        self.assertEqual({configuration["measured_seconds"]
                          for configuration in configurations}, {60, 300, 600, 900, 1200})
        self.assertEqual(len({point_path(Path("/results"), configuration)
                              for configuration in configurations}), 5)
        for seconds in (0, 61, 1201, True, 60.0, "300"):
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                point_configuration("chat", 1, 0, measured_seconds=seconds)
        self.assertGreaterEqual(
            POINT_FUNCTION_TIMEOUT_SECONDS,
            SERVER_STARTUP_TIMEOUT_SECONDS + 90 + (1200 + 90) + 60,
        )

    def test_long_profile_uses_and_validates_its_recorded_window(self) -> None:
        """The command, deadline, report, and GPU bracket agree at 1200s."""
        configuration = point_configuration("chat", 1, 0, measured_seconds=1200)
        report = guide_report(configuration, 1200)
        parsed = parse_guidellm_report(report)
        row = {
            **parsed, "total_requests": 4, "p95_evidence": "provisional",
            "goodput_tokens_per_second": None, "slo_qualified": None,
        }
        with tempfile.TemporaryDirectory() as directory:
            raw_directory = Path(directory)
            (raw_directory / "discard.guidellm.json").write_text(
                json.dumps(guide_report(configuration, 2)), encoding="utf-8"
            )
            (raw_directory / "measured.guidellm.json").write_text(
                json.dumps(report), encoding="utf-8"
            )
            validate_report_evidence(row, raw_directory, configuration)
            report["config"]["spec"]["constraints"][0]["seconds"] = 60
            (raw_directory / "measured.guidellm.json").write_text(
                json.dumps(report), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "scenario mismatch"):
                validate_report_evidence(row, raw_directory, configuration)
            report["config"]["spec"]["constraints"][0]["seconds"] = 1200
            for seconds in (300, 600, 900, 1200):
                with (patch("modal_l4.capture_metric", side_effect=[("", 1), ("", 306)]),
                      patch("modal_l4.run_profile", return_value=(1, 305, 0)) as profile):
                    capture_measured_profile(point_configuration(
                        "chat", 1, 0, measured_seconds=seconds
                    ), raw_directory)
                command, _, timeout, _, _ = profile.call_args.args
                self.assertIn(f"kind=max_duration,seconds={seconds}", command)
                self.assertEqual(timeout, seconds + 90)
        self.assertEqual(active_gpu_window(report, 1, 1205, 1200), (2, 1202))
        with self.assertRaisesRegex(ValueError, "window"):
            active_gpu_window(report, 1, 1205, 60)

    def test_guide_command_has_discard_and_full_measured_windows(self) -> None:
        """The measured profile cannot lose two seconds to internal warmup."""
        configuration = point_configuration("rag", 2, 1)
        for duration in (2, MEASURED_SECONDS):
            command = point_guidellm_command(
                configuration, Path("/results/report.json"), duration
            )
            self.assertIn("kind=concurrent,streams=2,warmup=0", command)
            self.assertIn(f"kind=max_duration,seconds={duration}", command)
            self.assertIn("kind=synthetic_text,prompt_tokens=3000,output_tokens=200",
                          command)
            self.assertIn(f"kind=huggingface_auto,model={configuration['model_path']}",
                          command)
            self.assertIn("stream=true", command[3])

    def test_shared_prefix_cache_pair_keeps_the_request_shape(self) -> None:
        """Only prefix caching changes between control and treatment."""
        control = point_configuration("chat_prefix", 4, 0)
        treatment = point_configuration("chat_prefix", 4, 0, setting="prefix_cache_on")
        self.assertEqual(control["prompt_tokens"], 384)
        self.assertEqual(control["prefix_tokens"], 128)
        self.assertEqual(control["target_prompt_tokens"], 512)
        self.assertEqual(control["output_tokens"], 256)
        commands = [point_guidellm_command(
            configuration, Path("/tmp/report.json"), MEASURED_SECONDS
        ) for configuration in (control, treatment)]
        self.assertEqual(commands[0], commands[1])
        self.assertIn(
            "kind=synthetic_text,prompt_tokens=384,output_tokens=256,"
            "prefix_count=1,prefix_tokens=128",
            commands[0],
        )
        control_server = control["server_command"]
        treatment_server = treatment["server_command"]
        self.assertEqual(control_server[:-1], treatment_server[:-1])
        self.assertEqual(control_server[-1], "--no-enable-prefix-caching")
        self.assertEqual(treatment_server[-1], "--enable-prefix-caching")
        self.assertNotEqual(
            point_path(Path("/results"), control),
            point_path(Path("/results"), treatment),
        )

    def test_other_treatments_change_only_their_server_setting(self) -> None:
        """N-gram and sequence-limit comparisons hold the request fixed."""
        control = point_configuration("chat", 4, 0)
        speculation = point_configuration("chat", 4, 0, setting="ngram")
        sequence_limit = point_configuration("chat", 4, 0, setting="max_num_seqs_4")
        guide_commands = [point_guidellm_command(
            configuration, Path("/tmp/report.json"), MEASURED_SECONDS
        ) for configuration in (control, speculation, sequence_limit)]
        self.assertEqual(guide_commands[0], guide_commands[1])
        self.assertEqual(guide_commands[0], guide_commands[2])
        control_server = control["server_command"]
        speculation_server = speculation["server_command"]
        sequence_server = sequence_limit["server_command"]
        self.assertEqual(speculation_server[:-2], control_server)
        self.assertEqual(speculation_server[-2], "--speculative-config")
        self.assertEqual(json.loads(speculation_server[-1]), {
            "method": "ngram", "num_speculative_tokens": 5,
            "prompt_lookup_max": 4,
        })
        changed_index = control_server.index("--max-num-seqs") + 1
        self.assertEqual(sequence_server[changed_index], "4")
        self.assertEqual(
            sequence_server[:changed_index] + sequence_server[changed_index + 1:],
            control_server[:changed_index] + control_server[changed_index + 1:],
        )
        larger_limit = point_configuration("chat", 4, 0, setting="max_num_seqs_16")
        larger_command = larger_limit["server_command"]
        self.assertEqual(larger_command[changed_index], "16")
        self.assertEqual(len({point_path(Path("/results"), configuration)
                              for configuration in (
                                  control, speculation, sequence_limit, larger_limit,
                              )}), 4)
        with self.assertRaisesRegex(ValueError, "unknown setting"):
            point_configuration("chat", 4, 0, setting="ngram_and_cache")
        with self.assertRaisesRegex(ValueError, "shared-prefix"):
            point_configuration("chat", 4, 0, setting="prefix_cache_on")

    def test_shared_prefix_report_rejects_changed_prefix_geometry(self) -> None:
        """A result cannot claim the paired cache workload with different inputs."""
        configuration = point_configuration("chat_prefix", 4, 0)
        measured = guide_report(configuration, MEASURED_SECONDS)
        discard = guide_report(configuration, 2)
        measured["benchmarks"][0]["duration"] = MEASURED_SECONDS + 0.02946
        measured["benchmarks"][0]["warmup_duration"] = -0.02946
        parsed = parse_guidellm_report(measured)
        row = {
            **parsed,
            "total_requests": 4,
            "p95_evidence": "provisional",
            "goodput_tokens_per_second": None,
            "slo_qualified": None,
        }
        with tempfile.TemporaryDirectory() as directory:
            raw_directory = Path(directory)
            (raw_directory / "discard.guidellm.json").write_text(
                json.dumps(discard), encoding="utf-8"
            )
            report_path = raw_directory / "measured.guidellm.json"
            report_path.write_text(json.dumps(measured), encoding="utf-8")
            validate_report_evidence(row, raw_directory, configuration)
            measured["config"]["spec"]["data"][0]["prefix_buckets"][0][
                "prefix_tokens"
            ] = 64
            report_path.write_text(json.dumps(measured), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "prefix"):
                validate_report_evidence(row, raw_directory, configuration)
            measured["config"]["spec"]["data"][0]["prefix_buckets"][0][
                "prefix_tokens"
            ] = 128
            for warmup in ({"mode": "prefer_duration", "percent": 0.1, "value": None},
                           {"mode": "prefer_duration", "percent": 0.0, "value": 2}):
                measured["config"]["spec"]["profile"]["warmup"] = warmup
                report_path.write_text(json.dumps(measured), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "scenario mismatch"):
                    validate_report_evidence(row, raw_directory, configuration)
            measured["config"]["spec"]["profile"]["warmup"]["value"] = None
            measured["config"]["spec"]["profile"]["warmup"]["percent"] = 0.0
            report_path.write_text(json.dumps(measured), encoding="utf-8")
            discard["config"]["spec"]["profile"]["warmup"]["value"] = 2
            discard_path = raw_directory / "discard.guidellm.json"
            discard_path.write_text(json.dumps(discard), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "discard profile mismatch"):
                validate_report_evidence(row, raw_directory, configuration)

    def test_baseline_report_rejects_added_prefix_bucket(self) -> None:
        """A baseline report cannot hide a shared-prefix dataset."""
        configuration = point_configuration("chat", 4, 0)
        measured = guide_report(configuration, MEASURED_SECONDS)
        measured["config"]["spec"]["data"][0]["prefix_buckets"] = [{
            "bucket_weight": 100, "prefix_count": 1, "prefix_tokens": 128,
        }]
        discard = guide_report(configuration, 2)
        parsed = parse_guidellm_report(measured)
        row = {
            **parsed,
            "total_requests": 4,
            "p95_evidence": "provisional",
            "goodput_tokens_per_second": None,
            "slo_qualified": None,
        }
        with tempfile.TemporaryDirectory() as directory:
            raw_directory = Path(directory)
            (raw_directory / "discard.guidellm.json").write_text(
                json.dumps(discard), encoding="utf-8"
            )
            (raw_directory / "measured.guidellm.json").write_text(
                json.dumps(measured), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "prefix"):
                validate_report_evidence(row, raw_directory, configuration)

    def test_counter_deltas_exclude_discard_and_prior_lifetime(self) -> None:
        """Only the two measured-window boundary scrapes may drive deltas."""
        before = "vllm:num_preemptions_total{model=\"q\"} 7\n"
        after = "vllm:num_preemptions_total{model=\"q\"} 9\n"
        self.assertEqual(metric_counter_deltas(before, after)[
            "vllm:num_preemptions_total"
        ], 2)
        with self.assertRaisesRegex(ValueError, "decreased"):
            metric_counter_deltas(before=after, after=before)

    def test_metric_evidence_requires_in_window_scrape_and_counters(self) -> None:
        """Boundary-only metrics or absent counters cannot complete a P1 row."""
        with tempfile.TemporaryDirectory() as directory:
            raw_directory = Path(directory)
            before = "".join(f"{name} 1\n" for name in COUNTER_NAMES + GAUGE_NAMES)
            after = "".join(f"{name} 2\n" for name in COUNTER_NAMES + GAUGE_NAMES)
            (raw_directory / "metrics.before.prom").write_text(before, encoding="utf-8")
            (raw_directory / "metrics.after.prom").write_text(after, encoding="utf-8")
            archive = [
                {"unix_time_seconds": 1.0, "prometheus": before},
                {"unix_time_seconds": 4.0, "prometheus": after},
            ]
            row = {
                "profile_started_unix": 2.0,
                "profile_ended_unix": 3.0,
                "counter_deltas": metric_counter_deltas(before, after),
                "gauge_peaks": gauge_peaks(archive),
            }
            archive_path = raw_directory / "metrics.jsonl"
            archive_path.write_text("".join(json.dumps(capture) + "\n" for capture in archive),
                                    encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "in-window"):
                validate_metrics_evidence(row, raw_directory)

            archive.insert(1, {"unix_time_seconds": 2.5, "prometheus": before})
            archive_path.write_text("".join(json.dumps(capture) + "\n" for capture in archive),
                                    encoding="utf-8")
            validate_metrics_evidence(row, raw_directory)

            archive[1]["prometheus"] = "".join(
                f"{name} 1\n" for name in COUNTER_NAMES
            )
            archive_path.write_text("".join(json.dumps(capture) + "\n" for capture in archive),
                                    encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "in-window.*gauges"):
                validate_metrics_evidence(row, raw_directory)
            archive[1]["prometheus"] = before

            sparse_before = "vllm:num_preemptions_total 1\n"
            sparse_after = "vllm:num_preemptions_total 2\n"
            (raw_directory / "metrics.before.prom").write_text(sparse_before,
                                                                 encoding="utf-8")
            (raw_directory / "metrics.after.prom").write_text(sparse_after,
                                                                encoding="utf-8")
            sparse_archive = [
                {"unix_time_seconds": 1.0, "prometheus": sparse_before},
                {"unix_time_seconds": 2.5, "prometheus": sparse_before},
                {"unix_time_seconds": 4.0, "prometheus": sparse_after},
            ]
            archive_path.write_text("".join(
                json.dumps(capture) + "\n" for capture in sparse_archive
            ), encoding="utf-8")
            sparse_row = dict(row, counter_deltas=metric_counter_deltas(
                sparse_before, sparse_after
            ), gauge_peaks=gauge_peaks(sparse_archive))
            with self.assertRaisesRegex(ValueError, "required"):
                validate_metrics_evidence(sparse_row, raw_directory)

    def test_completion_row_publication_is_atomic_and_no_clobber(self) -> None:
        """An already published row cannot be replaced by a later attempt."""
        with tempfile.TemporaryDirectory() as directory:
            row_path = Path(directory) / "point.json"
            publish_point({"attempt": 1}, row_path)
            with self.assertRaises(FileExistsError):
                publish_point({"attempt": 2}, row_path)
            self.assertEqual(json.loads(row_path.read_text(encoding="utf-8")),
                             {"attempt": 1})
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_raw_commit_precedes_row_and_resume_never_launches(  # pylint: disable=too-many-locals
        self,
    ) -> None:
        """The completion marker is published only after raw evidence is durable."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path = root / "model"
            model_path.mkdir()
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            results_root = root / "results"
            configuration = point_configuration("chat", 1, 0, "awq", "ngram",
                                                measured_seconds=300)
            volume = Mock()
            process = MagicMock(pid=1234)
            process.__enter__.return_value = process
            snapshot_before = (
                "vllm:num_preemptions_total 7\nvllm:prefix_cache_hits_total 0\n"
                "vllm:prefix_cache_queries_total 0\nvllm:num_requests_waiting 0\n"
                "vllm:num_requests_running 0\nvllm:kv_cache_usage_perc 0\n"
            )
            snapshot_after = (
                "vllm:num_preemptions_total 8\nvllm:prefix_cache_hits_total 0\n"
                "vllm:prefix_cache_queries_total 0\nvllm:num_requests_waiting 1\n"
                "vllm:num_requests_running 1\nvllm:kv_cache_usage_perc 0.5\n"
            )
            snapshots = iter((snapshot_before, snapshot_after))

            def fake_profile(command: list[str], _log_path: Path,
                             _timeout: int, _archive: Path | None = None,
                             _gpu: Path | None = None) -> tuple[int, int, int]:
                report_path = Path(command[command.index("--output") + 1].split("path=")[1])
                duration = int(command[command.index("--constraint") + 1].split("seconds=")[1])
                report_path.write_text(json.dumps(guide_report(configuration, duration)),
                                       encoding="utf-8")
                _log_path.write_text("guide log", encoding="utf-8")
                if _archive is not None:
                    with _archive.open("a", encoding="utf-8") as archive_file:
                        archive_file.write(json.dumps({
                            "unix_time_seconds": 2.5,
                            "prometheus": snapshot_before,
                        }) + "\n")
                if _gpu is not None:
                    _gpu.write_text("".join(json.dumps({
                        "unix_time_seconds": 2 + index,
                        "utilization_percent": 99 if index >= 300 else 40,
                        "memory_used_mib": 21000 if index >= 300 else 2000,
                        "memory_total_mib": 23034,
                    }) + "\n" for index in range(303)), encoding="utf-8")
                return 2, 305, 0

            def fake_metric(snapshot_path: Path, archive_path: Path) -> tuple[str, int]:
                snapshot = next(snapshots)
                snapshot_path.write_text(snapshot, encoding="utf-8")
                with archive_path.open("a", encoding="utf-8") as archive_file:
                    archive_file.write(json.dumps({
                        "unix_time_seconds": 1 if "before" in snapshot_path.name else 306,
                        "prometheus": snapshot,
                    }) + "\n")
                return snapshot, 1 if "before" in snapshot_path.name else 306

            def check_commit() -> None:
                row_path = point_path(results_root, configuration)
                self.assertEqual(len(list(row_path.parent.glob("raw/*/measured.guidellm.json"))), 1)
                self.assertEqual(row_path.exists(), volume.commit.call_count == 2)

            volume.commit.side_effect = check_commit
            with (
                patch("modal_l4.subprocess.Popen", return_value=process) as launch,
                patch("modal_l4.wait_for_health", return_value=1.5),
                patch("modal_l4.run_profile", side_effect=fake_profile),
                patch("modal_l4.capture_metric", side_effect=fake_metric),
                patch("modal_l4.stop_server") as stop,
            ):
                row = run_benchmark_point(configuration, model_path, results_root, volume)
                self.assertEqual(run_benchmark_point(
                    configuration, model_path, results_root, volume
                ), row)
            self.assertEqual(volume.commit.call_count, 2)
            self.assertEqual(launch.call_count, 1)
            self.assertEqual(launch.call_args.args[0], configuration["server_command"])
            stop.assert_called_once_with(process)
            self.assertEqual(row["p95_evidence"], "provisional")
            self.assertIsNone(row["goodput_tokens_per_second"])
            self.assertIsNone(row["slo_qualified"])
            self.assertEqual(row["counter_deltas"]["vllm:num_preemptions_total"], 1)
            self.assertEqual((row["gpu_telemetry"]["sample_count"],
                              row["gpu_telemetry"]["peak_utilization_percent"]),
                             (300, 40))
            self.assertEqual(existing_point(point_path(results_root, configuration)), row)
            raw_directory = point_path(results_root, configuration).parent / row["raw_directory"]
            (raw_directory / "gpu.jsonl").write_text("altered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest"):
                existing_point(point_path(results_root, configuration))

    def test_failed_discard_stops_server_without_marker(self) -> None:
        """A failed first profile cannot produce a measured completion row."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path = root / "model"
            model_path.mkdir()
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            process = MagicMock(pid=1234)
            with (
                patch("modal_l4.subprocess.Popen", return_value=process),
                patch("modal_l4.wait_for_health", return_value=1.0),
                patch("modal_l4.run_profile", side_effect=RuntimeError("discard failed")),
                patch("modal_l4.stop_server") as stop,
            ):
                with self.assertRaisesRegex(RuntimeError, "discard failed"):
                    run_benchmark_point(
                        point_configuration("chat", 1, 0), model_path,
                        root / "results", Mock()
                    )
            stop.assert_called_once_with(process)
            self.assertEqual(list(root.glob("results/p1/*/*.json")), [])

    def test_profile_deadline_kills_its_process_group(self) -> None:
        """GuideLLM cannot hang until the outer GPU timeout."""
        with tempfile.TemporaryDirectory() as directory:
            process = MagicMock(pid=1234)
            process.poll.return_value = None
            with (
                patch("modal_l4.subprocess.Popen", return_value=process),
                patch("modal_l4.time.monotonic", side_effect=[0, 1]),
                patch("modal_l4.stop_server") as stop,
            ):
                with self.assertRaisesRegex(TimeoutError, "deadline"):
                    run_profile(["guidellm"], Path(directory) / "guide.log", 1)
            stop.assert_called_once_with(process)

    def test_failed_gpu_query_stops_profile_process(self) -> None:
        """A sampler error cannot leave the GuideLLM process running."""
        with tempfile.TemporaryDirectory() as directory:
            process = MagicMock(pid=1234)
            process.poll.return_value = None
            with (
                patch("modal_l4.subprocess.Popen", return_value=process),
                patch("modal_l4.read_metrics", return_value="metrics"),
                patch("modal_l4.collect_gpu_sample", side_effect=RuntimeError("GPU failed")),
                patch("modal_l4.stop_server") as stop,
            ):
                with self.assertRaisesRegex(RuntimeError, "GPU failed"):
                    run_profile(["guidellm"], Path(directory) / "guide.log", 1,
                                Path(directory) / "metrics.jsonl", Path(directory) / "gpu.jsonl")
            stop.assert_called_once_with(process)


class ImagePreflightTests(unittest.TestCase):
    """Check the remote serving image before requesting a GPU."""

    def test_preflight_checks_packages_imports_and_exact_guide_options(self) -> None:
        """The CPU preflight covers the command used by the BF16 point."""
        guide_help = " ".join((
            "--backend", "--tokenizer", "--profile", "--constraint", "--data",
            "--seed", "--metrics", "--output", "--disable-console-interactive",
        ))
        completed = [
            subprocess.CompletedProcess([], 0, stdout="All installed packages are compatible"),
            subprocess.CompletedProcess([], 0, stdout=guide_help),
        ]
        with (
            patch("modal_l4.subprocess.run", side_effect=completed) as run,
            patch("modal_l4.metadata.version", side_effect=["0.21.0", "0.8.1", "4.57.6"]),
            patch("modal_l4.importlib.import_module") as import_module,
        ):
            evidence = run_image_preflight()
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args_list[1].args[0], ["guidellm", "run", "--help"])
        self.assertEqual(import_module.call_args_list, [call("vllm"), call("guidellm")])
        self.assertEqual(evidence["vllm_version"], "0.21.0")
        self.assertEqual(evidence["guidellm_version"], "0.8.1")
        self.assertEqual(evidence["transformers_version"], "4.57.6")

    def test_preflight_rejects_missing_runner_option(self) -> None:
        """An image with a different GuideLLM CLI must fail before GPU time."""
        completed = [
            subprocess.CompletedProcess([], 0, stdout="compatible"),
            subprocess.CompletedProcess([], 0, stdout="--backend --profile"),
        ]
        with (
            patch("modal_l4.subprocess.run", side_effect=completed),
            patch("modal_l4.metadata.version", side_effect=["0.21.0", "0.8.1", "4.57.6"]),
            patch("modal_l4.importlib.import_module"),
        ):
            with self.assertRaisesRegex(ValueError, "GuideLLM CLI missing options"):
                run_image_preflight()


if __name__ == "__main__":
    unittest.main()
