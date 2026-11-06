"""CPU checks for the bounded P2 two-replica Modal fit smoke."""

from __future__ import annotations

import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager, suppress
from itertools import count
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.error import URLError

import p2_modal
import p2_overhead
from p2_benchmark import PointOptions, point_path

from p2_modal import (
    GPU_MEMORY_UTILIZATION,
    EVIDENCE_RESERVE_SECONDS,
    HTTP_READ_SECONDS,
    METRICS_READ_SECONDS,
    MODEL_NAME,
    MODEL_REVISION,
    OVERHEAD_FUNCTION_TIMEOUT_SECONDS,
    PORTS,
    SAMPLE_JOIN_SECONDS,
    SERVER_KILL_SECONDS,
    SERVER_TERM_SECONDS,
    SMOKE_TIMEOUT_SECONDS,
    STARTUP_TIMEOUT_SECONDS,
    STREAM_WALL_SECONDS,
    TIMED_CONCURRENCY,
    TIMED_EVIDENCE_RESERVE_SECONDS,
    TIMED_FUNCTION_TIMEOUT_SECONDS,
    TIMED_OUTPUT_TOKENS,
    TIMED_PROFILE_TIMEOUT_SECONDS,
    TIMED_REQUEST_COUNT,
    both_healthy,
    capture_live_point,
    image_versions,
    running_replicas,
    run_smoke,
    run_overhead,
    run_timed_point,
    stop_server,
    stream_completion,
    timed_configuration,
    validate_live_point,
    validated_smoke_marker,
    vllm_command,
    wait_for_first_health,
)


class StreamResponse(io.BytesIO):
    """Minimal urllib response for an incomplete SSE stream."""

    status = 200


class PinnedRuntimeTests(unittest.TestCase):
    """Check the pinned serving commands and CPU image preflight."""

    def test_vllm_commands_pin_model_cache_and_distinct_ports(self) -> None:
        """Both servers share one pinned model but own separate loopback ports."""
        model_path = Path("/models/pinned")
        commands = [vllm_command(model_path, port) for port in PORTS]
        self.assertEqual(len({tuple(command) for command in commands}), 2)
        for port, command in zip(PORTS, commands):
            self.assertEqual(command[command.index("--served-model-name") + 1], MODEL_NAME)
            self.assertEqual(command[command.index("--port") + 1], str(port))
            self.assertEqual(
                command[command.index("--gpu-memory-utilization") + 1],
                str(GPU_MEMORY_UTILIZATION),
            )
            self.assertIn("--enable-prefix-caching", command)
            self.assertEqual(
                json.loads(command[command.index("--default-chat-template-kwargs") + 1]),
                {"enable_thinking": False},
            )
        self.assertEqual(len(MODEL_REVISION), 40)
        with self.assertRaises(ValueError):
            vllm_command(model_path, 9000)

    def test_image_preflight_checks_pins_without_starting_vllm_cli(self) -> None:
        """A CPU-only container cannot validate the CUDA vLLM serve command."""
        expected_versions = {
            "vllm": p2_modal.VLLM_VERSION,
            "transformers": p2_modal.TRANSFORMERS_VERSION,
            "guidellm": p2_modal.GUIDELLM_VERSION,
            "fastapi": p2_modal.FASTAPI_VERSION,
            "httpx": p2_modal.HTTPX_VERSION,
            "uvicorn": p2_modal.UVICORN_VERSION,
        }
        with (
            patch("p2_modal.metadata.version", side_effect=expected_versions.__getitem__),
            patch("p2_modal.subprocess.run", side_effect=AssertionError(
                "CPU preflight invoked vLLM CLI"
            )) as launch_cli,
        ):
            self.assertEqual(image_versions(), {
                **expected_versions,
                "serve_cli_and_required_flags": "deferred_to_two_replica_gpu_smoke",
            })
            launch_cli.assert_not_called()
        invalid_versions = {**expected_versions, "vllm": "0.20.0"}
        with (
            patch("p2_modal.metadata.version", side_effect=invalid_versions.__getitem__),
            patch("p2_modal.subprocess.run") as launch_cli,
        ):
            with self.assertRaisesRegex(ValueError, "package versions"):
                image_versions()
            launch_cli.assert_not_called()


class TwoReplicaSmokeTests(unittest.TestCase):
    """Check pinned commands, fit gate, evidence, and cleanup without a GPU."""

    @staticmethod
    def create_model_fixture(directory: str) -> Path:
        """Create the minimal pinned model directory used by CPU tests."""
        model_path = Path(directory) / "model"
        model_path.mkdir()
        (model_path / "config.json").write_text("{}", encoding="utf-8")
        return model_path

    def publish_mock_fit_marker(
        self, model_path: Path, results_root: Path,
    ) -> dict[str, object]:
        """Create a complete CPU-only fit bundle for gate and row tests."""
        processes = [MagicMock(), MagicMock()]
        for process in processes:
            process.poll.return_value = None

        def add_startup_sample(
            samples: list[dict[str, int]], _failures: list[str], _stop: object,
        ) -> None:
            """Represent one sampled interval during concurrent startup."""
            samples.append({"memory_used_mib": 6400, "memory_total_mib": 23034})

        with (
            patch("p2_modal.subprocess.Popen", side_effect=processes),
            patch("p2_modal.wait_for_first_health"),
            patch("p2_modal.both_healthy", return_value=12.5),
            patch("p2_modal.stream_completion", return_value=(0.2, ["data: [DONE]"])),
            patch("p2_modal.read_metrics", return_value="vllm:prefix_cache_queries_total 1\n"),
            patch("p2_modal.collect_gpu_sample", return_value={
                "memory_used_mib": 6000, "memory_total_mib": 23034,
            }),
            patch("p2_modal.sample_gpu", side_effect=add_startup_sample),
            patch("p2_modal.stop_server"),
        ):
            return run_smoke(model_path, results_root)

    def test_modal_deadline_reserves_cleanup_and_evidence_time(self) -> None:
        """GPU hard timeout exceeds all sequential smoke gates and cleanup."""
        bounded_seconds = (
            STARTUP_TIMEOUT_SECONDS
            + len(PORTS) * (
                STREAM_WALL_SECONDS + HTTP_READ_SECONDS + METRICS_READ_SECONDS
                + SERVER_TERM_SECONDS + SERVER_KILL_SECONDS
            )
            + SAMPLE_JOIN_SECONDS + EVIDENCE_RESERVE_SECONDS
        )
        self.assertLess(bounded_seconds, SMOKE_TIMEOUT_SECONDS)

    def test_timed_deadline_reserves_profile_and_cleanup(self) -> None:
        """A finite trace has room for startup, load, and a committed raw bundle."""
        bounded_seconds = (
            STARTUP_TIMEOUT_SECONDS + TIMED_PROFILE_TIMEOUT_SECONDS
            + 20 + 2 * METRICS_READ_SECONDS
            + len(PORTS) * (SERVER_TERM_SECONDS + SERVER_KILL_SECONDS)
            + SAMPLE_JOIN_SECONDS + TIMED_EVIDENCE_RESERVE_SECONDS
        )
        self.assertLess(bounded_seconds, TIMED_FUNCTION_TIMEOUT_SECONDS)
        self.assertEqual((TIMED_CONCURRENCY, TIMED_REQUEST_COUNT, TIMED_OUTPUT_TOKENS),
                         (2, 128, 256))
        self.assertLess(
            STARTUP_TIMEOUT_SECONDS + p2_overhead.MAX_RUN_SECONDS
            + len(PORTS) * (SERVER_TERM_SECONDS + SERVER_KILL_SECONDS)
            + TIMED_EVIDENCE_RESERVE_SECONDS,
            OVERHEAD_FUNCTION_TIMEOUT_SECONDS,
        )

    def test_timed_identity_has_no_simulator_runtime(self) -> None:
        """The real L4 point cannot inherit a simulator image or latency flag."""
        options = PointOptions("round_robin", 2, 0, 128, 256, 720)
        with patch("p2_benchmark.verify_prefix_families", return_value=([0, 1], [509])):
            configuration = timed_configuration(
                options, b"fixed-requests", object(), ({
                    "run_id": "123-aabbccdd", "raw_sha256": {},
                    "runtime_sha256": "runtime",
                }, "digest")
            )
        self.assertEqual(configuration["runtime"], "modal_l4_two_vllm_replicas")
        self.assertEqual(configuration["smoke_run_id"], "123-aabbccdd")
        self.assertNotIn("simulator_image", configuration)
        self.assertNotIn("simulator_flags", configuration)

    def test_bad_smoke_id_blocks_timed_server_launch(self) -> None:
        """A path-like marker is rejected before any vLLM process starts."""
        with tempfile.TemporaryDirectory() as directory:
            model_path = self.create_model_fixture(directory)
            with patch("p2_modal.subprocess.Popen") as launch:
                with self.assertRaisesRegex(ValueError, "invalid P2 smoke run ID"):
                    run_timed_point("round_robin", "../smoke", model_path, Path(directory))
            launch.assert_not_called()

    def test_bad_smoke_id_blocks_overhead_server_launch(self) -> None:
        """The overhead check cannot allocate a GPU without a current fit marker."""
        with tempfile.TemporaryDirectory() as directory:
            model_path = self.create_model_fixture(directory)
            with patch("p2_modal.subprocess.Popen") as launch:
                with self.assertRaisesRegex(ValueError, "invalid P2 smoke run ID"):
                    run_overhead("../smoke", model_path, Path(directory))
                results_root = Path(directory) / "results"
                smoke = self.publish_mock_fit_marker(model_path, results_root)
                with patch("p2_modal.serving_runtime_identity", return_value={
                    "modal_image_id": "im-another-build",
                }):
                    with self.assertRaisesRegex(ValueError, "runtime differs"):
                        run_overhead(smoke["run_id"], model_path, results_root)
            launch.assert_not_called()

    def test_overhead_persists_complete_and_incomplete_raw_pairs(self) -> None:
        """Bind the unchanged paired protocol and logs to a fresh fit marker."""
        with tempfile.TemporaryDirectory() as directory:
            model_path = self.create_model_fixture(directory)
            results_root = Path(directory) / "results"
            smoke = self.publish_mock_fit_marker(model_path, results_root)
            measurement = {"pairs": [{
                "direct": {"error": None, "completed": True, "ttft_seconds": 0.08},
                "proxy": {"error": None, "completed": True, "ttft_seconds": 0.088},
            }] * 128, "run_error": None}
            exits: list[bool] = []
            exit_codes = {port: None for port in PORTS}

            @contextmanager
            def fake_replicas(_model_path: Path, raw_directory: Path):
                for port in PORTS:
                    (raw_directory / f"replica-{port}.log").write_text(
                        "served", encoding="utf-8"
                    )
                processes = {port: MagicMock() for port in PORTS}
                for port, process in processes.items():
                    process.poll.return_value = exit_codes[port]
                try:
                    yield processes, 12.5
                finally:
                    exits.append(True)

            with (
                patch("p2_modal.running_replicas", side_effect=fake_replicas),
                patch("transformers.AutoTokenizer.from_pretrained", return_value=object()),
                patch("p2_overhead.token_ids", return_value=list(range(509))),
                patch("p2_overhead.fixed_payload", return_value={
                    "model": MODEL_NAME, "messages": [
                        {"role": "user", "content": "fixed prompt"}
                    ], "max_completion_tokens": 1, "stream": True,
                }),
                patch("p2_overhead.measure_pairs", new_callable=AsyncMock,
                      return_value=measurement) as measure,
            ):
                result = run_overhead(smoke["run_id"], model_path, results_root)
                self.assertTrue(result["summary"]["complete"])
                self.assertFalse(result["summary"]["target_met"])
                self.assertEqual(measure.await_count, 1)
                record = json.loads((results_root / result["result_path"]).read_text())
                self.assertEqual(record["measurement"], measurement)
                self.assertEqual(record["configuration"]["smoke_run_id"], smoke["run_id"])
                self.assertEqual(record["configuration"]["source_sha256"],
                                 p2_modal.source_hash())
                self.assertEqual(record["configuration_sha256"],
                                 p2_modal.hashlib.sha256(json.dumps(
                                     record["configuration"], sort_keys=True,
                                     separators=(",", ":")
                                 ).encode("utf-8")).hexdigest())
                self.assertEqual(set(record["raw_sha256"]), {
                    "replica-8000.log", "replica-8001.log",
                })
                measurement["run_error"] = "stream failed"
                with self.assertRaisesRegex(RuntimeError, "overhead measurement incomplete"):
                    run_overhead(smoke["run_id"], model_path, results_root)
                measurement["run_error"] = None
                exit_codes[PORTS[1]] = 17
                with self.assertRaisesRegex(RuntimeError, "replica exited"):
                    run_overhead(smoke["run_id"], model_path, results_root)
            self.assertEqual(len(exits), 3)
            run_directories = sorted((results_root / "overhead").iterdir())
            self.assertEqual(len(run_directories), 3)
            incomplete_record = json.loads(next(
                path for path in run_directories[-2].iterdir()
                if path.suffix == ".json"
            ).read_text())
            self.assertFalse(incomplete_record["summary"]["complete"])
            exited_record = json.loads(next(
                path for path in run_directories[-1].iterdir()
                if path.suffix == ".json"
            ).read_text())
            self.assertFalse(exited_record["summary"]["complete"])
            self.assertIn("replica exited", exited_record["measurement"]["run_error"])
            self.assertEqual(exited_record["replica_exit_codes"], {
                str(PORTS[0]): None, str(PORTS[1]): 17,
            })

    def test_joint_health_rejects_an_exited_replica(self) -> None:
        """A transiently healthy peer does not excuse an exited replica."""
        first = MagicMock()
        second = MagicMock()
        first.poll.return_value = None
        second.poll.return_value = 1
        with patch("p2_modal.urlopen") as open_url:
            with self.assertRaisesRegex(RuntimeError, "exited"):
                both_healthy(
                    {PORTS[0]: first, PORTS[1]: second},
                    time.monotonic(), time.monotonic() + 1,
                )
        open_url.assert_not_called()

    def test_second_replica_launch_waits_for_first_health(self) -> None:
        """The second profiler starts after the first engine is ready."""
        with tempfile.TemporaryDirectory() as directory:
            events: list[str] = []
            processes = [MagicMock(), MagicMock()]
            for process in processes:
                process.poll.return_value = None

            def launch(command: list[str], **_kwargs: object) -> MagicMock:
                port = int(command[command.index("--port") + 1])
                events.append(f"launch:{port}")
                return processes[PORTS.index(port)]

            def first_healthy(_port: int, _process: object, _deadline: float) -> None:
                events.append("first_healthy")

            def joint_healthy(
                _processes: object, _started: float, _deadline: float,
            ) -> float:
                events.append("joint_healthy")
                return 12.5

            with (
                patch("p2_modal.subprocess.Popen", side_effect=launch),
                patch("p2_modal.wait_for_first_health", side_effect=first_healthy),
                patch("p2_modal.both_healthy", side_effect=joint_healthy),
                patch("p2_modal.stop_server"),
            ):
                with running_replicas(Path("/models/pinned"), Path(directory)):
                    self.assertEqual(events, [
                        "launch:8000", "first_healthy", "launch:8001", "joint_healthy",
                    ])

    def test_first_health_failure_keeps_raw_evidence_without_second_launch(self) -> None:
        """A failed first engine closes its group before trying a peer."""
        with tempfile.TemporaryDirectory() as directory:
            model_path = self.create_model_fixture(directory)
            first_process = MagicMock()
            first_process.poll.return_value = None
            with (
                patch("p2_modal.subprocess.Popen", return_value=first_process) as launch,
                patch("p2_modal.wait_for_first_health",
                      side_effect=RuntimeError("first engine failed")),
                patch("p2_modal.both_healthy") as joint_health,
                patch("p2_modal.collect_gpu_sample", return_value={
                    "memory_used_mib": 1000, "memory_total_mib": 23034,
                }),
                patch("p2_modal.sample_gpu"),
                patch("p2_modal.stop_server") as stop,
            ):
                with self.assertRaisesRegex(RuntimeError, "first engine failed"):
                    run_smoke(model_path, Path(directory) / "results")
            launch.assert_called_once()
            joint_health.assert_not_called()
            stop.assert_called_once_with(first_process)
            run_directory = next((Path(directory) / "results" / "smoke").iterdir())
            self.assertTrue((run_directory / "configuration.json").is_file())
            self.assertTrue((run_directory / "runtime.json").is_file())
            self.assertTrue((run_directory / "gpu.jsonl").is_file())
            self.assertTrue((run_directory / "replica-8000.log").is_file())
            self.assertTrue((run_directory / "replica-8001.log").is_file())
            self.assertFalse((run_directory / "summary.json").exists())

    def test_stop_server_kills_children_after_leader_exits(self) -> None:
        """An owned worker cannot survive when the vLLM leader exits first."""
        with tempfile.TemporaryDirectory() as directory:
            child_pid_path = Path(directory) / "child.pid"
            child_code = (
                "import os,signal,sys,time;"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
                "open(sys.argv[1],'w').write(str(os.getpid()));"
                "time.sleep(60)"
            )
            parent_code = (
                "import subprocess,sys,time;"
                f"subprocess.Popen([sys.executable,'-c',{child_code!r},sys.argv[1]]);"
                "time.sleep(60)"
            )
            process = subprocess.Popen(  # pylint: disable=consider-using-with
                [sys.executable, "-c", parent_code, str(child_pid_path)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            try:
                deadline = time.monotonic() + 5
                while not child_pid_path.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(child_pid_path.is_file())
                child_pid = int(child_pid_path.read_text(encoding="utf-8"))
                stop_server(process)
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    status = subprocess.run(
                        ["ps", "-p", str(child_pid), "-o", "stat="],
                        capture_output=True, text=True, check=False,
                    )
                    if status.returncode != 0 or status.stdout.strip().startswith("Z"):
                        break
                    time.sleep(0.05)
                else:
                    self.fail("owned vLLM worker survived stop_server")
            finally:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)

    def test_incomplete_stream_cannot_confirm_fit(self) -> None:
        """Generated content alone is insufficient without a terminal marker."""
        event = b'data: {"choices":[{"delta":{"content":"ready"}}]}\n\n'
        with patch("p2_modal.HTTPConnection") as connection_class:
            connection_class.return_value.getresponse.return_value = StreamResponse(event)
            with self.assertRaisesRegex(ValueError, "completion marker"):
                stream_completion(PORTS[0])
            connection_class.return_value.close.assert_called_once()

    def test_failure_stops_both_owned_processes_without_success_marker(self) -> None:
        """A failed fit leaves logs and closes both owned server groups."""
        with tempfile.TemporaryDirectory() as directory:
            model_path = self.create_model_fixture(directory)
            processes = [MagicMock(), MagicMock()]
            for process in processes:
                process.poll.return_value = None
            with (
                patch("p2_modal.subprocess.Popen", side_effect=processes),
                patch("p2_modal.wait_for_first_health"),
                patch("p2_modal.both_healthy", side_effect=RuntimeError("memory fit failed")),
                patch("p2_modal.collect_gpu_sample", return_value={
                    "memory_used_mib": 1000, "memory_total_mib": 23034,
                }),
                patch("p2_modal.sample_gpu"),
                patch("p2_modal.stop_server") as stop,
            ):
                with self.assertRaisesRegex(RuntimeError, "memory fit failed"):
                    run_smoke(model_path, Path(directory) / "results")
            self.assertEqual(stop.call_count, 2)
            run_directories = list((Path(directory) / "results" / "smoke").iterdir())
            self.assertEqual(len(run_directories), 1)
            self.assertFalse((run_directories[0] / "summary.json").exists())
            self.assertTrue((run_directories[0] / "replica-8000.log").exists())
            self.assertTrue((run_directories[0] / "replica-8001.log").exists())

    def test_second_launch_failure_stops_first_process(self) -> None:
        """A failed second launch cannot leave the first GPU server running."""
        with tempfile.TemporaryDirectory() as directory:
            model_path = self.create_model_fixture(directory)
            first_process = MagicMock()
            with (
                patch("p2_modal.subprocess.Popen", side_effect=(first_process, OSError("launch"))),
                patch("p2_modal.wait_for_first_health"),
                patch("p2_modal.collect_gpu_sample", return_value={
                    "memory_used_mib": 1000, "memory_total_mib": 23034,
                }),
                patch("p2_modal.sample_gpu"),
                patch("p2_modal.stop_server") as stop,
            ):
                with self.assertRaisesRegex(OSError, "launch"):
                    run_smoke(model_path, Path(directory) / "results")
            stop.assert_called_once_with(first_process)

    def test_gpu_sample_error_withholds_fit_marker(self) -> None:
        """A broken GPU memory trace cannot support a fit claim."""
        with tempfile.TemporaryDirectory() as directory:
            model_path = self.create_model_fixture(directory)
            processes = [MagicMock(), MagicMock()]
            for process in processes:
                process.poll.return_value = None

            def record_sample_error(
                _samples: list[dict[str, int]], failures: list[str], _stop: object,
            ) -> None:
                """Expose the sampler error to the fit gate."""
                failures.append("nvidia-smi failed")

            with (
                patch("p2_modal.subprocess.Popen", side_effect=processes),
                patch("p2_modal.wait_for_first_health"),
                patch("p2_modal.both_healthy", return_value=12.5),
                patch("p2_modal.stream_completion", return_value=(0.2, ["data: [DONE]"])),
                patch("p2_modal.read_metrics", return_value="vllm:prefix_cache_queries_total 1\n"),
                patch("p2_modal.collect_gpu_sample", return_value={
                    "memory_used_mib": 6000, "memory_total_mib": 23034,
                }),
                patch("p2_modal.sample_gpu", side_effect=record_sample_error),
                patch("p2_modal.stop_server"),
            ):
                with self.assertRaisesRegex(RuntimeError, "GPU memory sampling failed"):
                    run_smoke(model_path, Path(directory) / "results")
            run_directory = next((Path(directory) / "results" / "smoke").iterdir())
            self.assertFalse((run_directory / "summary.json").exists())
            self.assertEqual(
                json.loads((run_directory / "gpu-errors.json").read_text()),
                ["nvidia-smi failed"],
            )

    def test_success_requires_separate_streams_metrics_and_gpu_samples(self) -> None:
        """Only two live streams with separate evidence produce a fit marker."""
        with tempfile.TemporaryDirectory() as directory:
            model_path = self.create_model_fixture(directory)
            processes = [MagicMock(), MagicMock()]
            for process in processes:
                process.poll.return_value = None
            gpu_samples = [{"memory_used_mib": 6000, "memory_total_mib": 23034}]

            def append_sampled_peak(
                samples: list[dict[str, int]], _failures: list[str], _stop: object,
            ) -> None:
                """Make startup sampling deterministic in the CPU smoke test."""
                samples.extend((
                    {"memory_used_mib": 6500, "memory_total_mib": 23034},
                    {"memory_used_mib": 6400, "memory_total_mib": 23034},
                ))

            with (
                patch("p2_modal.subprocess.Popen", side_effect=processes),
                patch("p2_modal.wait_for_first_health"),
                patch("p2_modal.both_healthy", return_value=12.5),
                patch("p2_modal.stream_completion", return_value=(0.2, ["data: [DONE]"])),
                patch("p2_modal.read_metrics", return_value="vllm:prefix_cache_queries_total 1\n"),
                patch("p2_modal.collect_gpu_sample", return_value=gpu_samples[0]),
                patch("p2_modal.sample_gpu", side_effect=append_sampled_peak),
                patch("p2_modal.stop_server") as stop,
            ):
                summary = run_smoke(model_path, Path(directory) / "results")
            self.assertEqual(stop.call_count, 2)
            self.assertEqual(summary["status"], "fit_confirmed")
            self.assertEqual(summary["peak_sampled_memory_used_mib"], 6500)
            run_directory = Path(directory) / "results" / "smoke" / str(summary["run_id"])
            self.assertTrue((run_directory / "summary.json").is_file())
            self.assertEqual(len((run_directory / "gpu.jsonl").read_text().splitlines()), 3)
            for port in PORTS:
                self.assertTrue((run_directory / f"replica-{port}.sse").is_file())
                self.assertTrue((run_directory / f"replica-{port}.prom").is_file())

    def test_live_gate_rejects_tampered_fit_marker(self) -> None:
        """A successful status is insufficient if the pinned fit raw data changed."""
        with tempfile.TemporaryDirectory() as directory:
            model_path = self.create_model_fixture(directory)
            results_root = Path(directory) / "results"
            summary = self.publish_mock_fit_marker(model_path, results_root)
            self.assertEqual(
                validated_smoke_marker(results_root, summary["run_id"], model_path),
                summary,
            )
            run_directory = results_root / "smoke" / summary["run_id"]
            original_stream = (run_directory / "replica-8001.sse").read_text(
                encoding="utf-8"
            )
            (run_directory / "replica-8001.sse").write_text(
                "data: missing final marker\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "smoke raw artifact digest"):
                validated_smoke_marker(results_root, summary["run_id"], model_path)
            (run_directory / "replica-8001.sse").write_text(
                original_stream, encoding="utf-8"
            )
            original_log = (run_directory / "replica-8000.log").read_text(
                encoding="utf-8"
            )
            (run_directory / "replica-8000.log").write_text(
                "tampered original log", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "smoke raw artifact digest"):
                validated_smoke_marker(results_root, summary["run_id"], model_path)
            (run_directory / "replica-8000.log").write_text(
                original_log, encoding="utf-8"
            )
            with patch("p2_modal.serving_runtime_identity", return_value={
                "modal_image_id": "im-another-build",
            }):
                with self.assertRaisesRegex(ValueError, "runtime differs"):
                    validated_smoke_marker(results_root, summary["run_id"], model_path)

    def test_live_capture_cleans_servers_when_load_fails(self) -> None:
        """A GuideLLM failure still stops both owned model process groups."""
        with tempfile.TemporaryDirectory() as directory:
            processes = [MagicMock(), MagicMock()]
            with (
                patch("p2_modal.subprocess.Popen", side_effect=processes),
                patch("p2_modal.wait_for_first_health"),
                patch("p2_modal.gpu_archive") as archive,
                patch("p2_modal.both_healthy", return_value=12.5),
                patch("p2_benchmark.capture_point", new_callable=AsyncMock) as capture,
                patch("p2_modal.stop_server") as stop,
            ):
                archive.return_value.__enter__.return_value = []
                capture.side_effect = RuntimeError("load failed")
                with self.assertRaisesRegex(RuntimeError, "load failed"):
                    capture_live_point(
                        Path("/models/pinned"), Path(directory),
                        PointOptions("round_robin", 2, 0), object(),
                    )
            self.assertEqual(stop.call_count, 2)

    def test_timed_success_publishes_and_revalidates_original_smoke(self) -> None:
        """The live row binds its own raw files and the original fit bundle."""
        with tempfile.TemporaryDirectory() as directory:
            model_path = self.create_model_fixture(directory)
            results_root = Path(directory) / "results"
            smoke = self.publish_mock_fit_marker(model_path, results_root)

            def fake_capture(
                _model_path: Path, raw_directory: Path, _options: PointOptions,
                _tokenizer: object,
            ) -> dict[str, object]:
                """Stand in for only the paid server and load generation."""
                (raw_directory / "gpu.jsonl").write_text("{}\n", encoding="utf-8")
                for port in PORTS:
                    (raw_directory / f"replica-{port}.log").write_text(
                        "served", encoding="utf-8"
                    )
                return {
                    "profile_started_unix": 1.0,
                    "profile_ended_unix": 2.0,
                    "server_startup_seconds": 0.5,
                }

            def fake_base_row(
                configuration: dict[str, object], row_path: Path,
                raw_directory: Path, capture: dict[str, object],
            ) -> dict[str, object]:
                """Leave base GuideLLM validation to its own tested module."""
                return {
                    "configuration": configuration,
                    "raw_directory": str(raw_directory.relative_to(row_path.parent)),
                    "profile_started_unix": capture["profile_started_unix"],
                    "profile_ended_unix": capture["profile_ended_unix"],
                    "actual_modal_cost_dollars": None,
                }

            with (
                patch("transformers.AutoTokenizer.from_pretrained", return_value=object()),
                patch("p2_benchmark.verify_prefix_families", return_value=([0, 1], [509])),
                patch("p2_modal.capture_live_point", side_effect=fake_capture),
                patch("p2_benchmark.build_point_row", side_effect=fake_base_row),
                patch("p2_benchmark.validate_point"),
                patch("p2_modal.gpu_window_summary", return_value={"sample_count": 128}),
            ):
                row = run_timed_point(
                    "round_robin", smoke["run_id"], model_path, results_root
                )
                row_path = point_path(results_root, row["configuration"])
                self.assertTrue(row_path.is_file())
                self.assertEqual(row["gpu_telemetry"], {"sample_count": 128})
                self.assertNotIn("actual_modal_cost_dollars", row)
                validate_live_point(row, row_path)
                (results_root / "smoke" / smoke["run_id"] / "replica-8000.log").write_text(
                    "changed after timed row publication", encoding="utf-8"
                )
                with self.assertRaisesRegex(ValueError, "smoke raw artifact digest"):
                    validate_live_point(row, row_path)


class FirstReplicaHealthTests(unittest.TestCase):
    """Check the first engine's readiness gate with mocked health boundaries."""

    def test_requires_two_consecutive_successes(self) -> None:
        """A failed probe restarts the first replica's readiness streak."""
        cases = (
            (200, 200),
            (200, 503, 200, 200),
            (200, URLError("transient health failure"), 200, 200),
        )
        for probe_results in cases:
            with self.subTest(probe_results=probe_results):
                process = MagicMock()
                process.poll.return_value = None
                probe_effects: list[MagicMock | URLError] = []
                for probe_result in probe_results:
                    if isinstance(probe_result, URLError):
                        probe_effects.append(probe_result)
                    else:
                        response = MagicMock()
                        response.__enter__.return_value.status = probe_result
                        probe_effects.append(response)
                with (
                    patch("p2_modal.time.monotonic", side_effect=count().__next__),
                    patch("p2_modal.time.sleep"),
                    patch("p2_modal.urlopen", side_effect=probe_effects) as health,
                ):
                    wait_for_first_health(PORTS[0], process, 100.0)
                self.assertEqual(health.call_count, len(probe_results))

    def test_rejects_early_process_exit(self) -> None:
        """An exited engine cannot be counted healthy from a stale endpoint."""
        process = MagicMock()
        process.poll.return_value = 1
        with patch("p2_modal.urlopen") as health:
            with self.assertRaisesRegex(RuntimeError, "exited before health"):
                wait_for_first_health(PORTS[0], process, time.monotonic() + 5)
        health.assert_not_called()

    def test_obeys_shared_absolute_deadline(self) -> None:
        """Failed probes cannot restart the startup clock."""
        process = MagicMock()
        process.poll.return_value = None
        with (
            patch("p2_modal.time.monotonic", side_effect=count().__next__),
            patch("p2_modal.time.sleep"),
            patch("p2_modal.urlopen", side_effect=URLError("unavailable")) as health,
        ):
            with self.assertRaisesRegex(TimeoutError, "did not become healthy"):
                wait_for_first_health(PORTS[0], process, 3.0)
        health.assert_called_once()
