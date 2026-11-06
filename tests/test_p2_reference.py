"""Check pinned reference startup, exact offered requests, and cleanup."""

import hashlib
import json
import signal
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

from p2_benchmark import GUIDELLM_WRAPPER, PointOptions, request_signature, requests_jsonl
from p2_reference import (
    REFERENCE_COMMIT, REFERENCE_SOURCE, reference_command,
    reference_configuration,
    serve_reference_router, summarize_reference_backends, validate_report,
    validate_router_command,
)
from p2_simulator import MODEL_NAME


class ReferencePointTests(unittest.TestCase):
    """Keep the external comparator's source and request set explicit."""

    def test_command_pins_reference_and_disables_dummy_health_requests(self) -> None:
        """Only the known source and static prefixaware settings can run."""
        self.assertIn(REFERENCE_COMMIT, REFERENCE_SOURCE)
        command = reference_command(
            ("http://127.0.0.1:8011", "http://127.0.0.1:8012"), 8013
        )
        self.assertEqual(command[:6], [
            "uv", "tool", "run", "--from", REFERENCE_SOURCE, "vllm-router",
        ])
        self.assertEqual(command[command.index("--static-backends") + 1],
                         "http://127.0.0.1:8011,http://127.0.0.1:8012")
        self.assertEqual(command[command.index("--static-models") + 1],
                         f"{MODEL_NAME},{MODEL_NAME}")
        self.assertEqual(command[command.index("--routing-logic") + 1], "prefixaware")
        self.assertEqual(command[command.index("--prefix-min-match-length") + 1], "0")
        self.assertNotIn("--static-backend-health-checks", command)

    def test_reference_uses_identical_offered_trace(self) -> None:
        """The reference point does not seed a different prompt family mix."""
        options = PointOptions("round_robin", 2, 1)
        self.assertEqual(
            requests_jsonl(options),
            requests_jsonl(PointOptions("prefix_affinity", 2, 1)),
        )
        with self.assertRaisesRegex(ValueError, "positive integer"):
            PointOptions("round_robin", 0, 0)

    def test_reference_identity_includes_wrapper_source(self) -> None:
        """Reference and custom points change identity with the same load wrapper."""
        with patch("p2_reference.subprocess.run") as command:
            command.return_value.stdout = "vllm-router 0.1.13\n"
            configuration = reference_configuration(
                PointOptions("round_robin", 1, 0), "requests", "simulator",
                ([0], [509]), "packages",
            )
        self.assertEqual(configuration["policy"], "production_stack_prefixaware")
        self.assertEqual(configuration["guidellm_wrapper_sha256"], hashlib.sha256(
            GUIDELLM_WRAPPER.read_bytes()
        ).hexdigest())
        self.assertEqual(configuration["guidellm_wrapper_target_version"], "0.8.1")
        self.assertEqual(configuration["expected_prompt_tokens"], 509)
        self.assertEqual(configuration["raw_schema"], 2)
        self.assertEqual(configuration["reference_adapter_sha256"], hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "p2_reference.py").read_bytes()
        ).hexdigest())
        self.assertIn("p2_simulator.py", configuration["shared_source_sha256"])

    def test_router_argv_rejects_policy_drift(self) -> None:
        """A digest refresh cannot relabel another router policy as reference."""
        command = reference_command(
            ("http://127.0.0.1:8011", "http://127.0.0.1:8012"), 8013
        )
        with tempfile.TemporaryDirectory() as directory:
            raw_directory = Path(directory)
            argv = raw_directory / "router-argv.json"
            argv.write_text(json.dumps(command), encoding="utf-8")
            validate_router_command(raw_directory)
            command[command.index("--routing-logic") + 1] = "roundrobin"
            argv.write_text(json.dumps(command), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "command mismatch"):
                validate_router_command(raw_directory)

    def test_used_backend_requires_cache_counters(self) -> None:
        """A routed backend cannot publish missing counters as zero traffic."""
        before = "vllm:num_requests_waiting 0\nvllm:num_requests_running 0\n"
        with tempfile.TemporaryDirectory() as directory:
            raw_directory = Path(directory)
            (raw_directory / "router-argv.json").write_text(json.dumps(
                reference_command((
                    "http://127.0.0.1:8011", "http://127.0.0.1:8012",
                ), 8013)
            ), encoding="utf-8")
            route = {
                "level": "INFO",
                "logger": "vllm_router.services.request_service.request",
                "message": (
                    "Routing request req-1 with session id None to "
                    "http://127.0.0.1:8011 at 1.0, process time = 0.0010"
                ),
            }
            (raw_directory / "router.log").write_text(
                json.dumps(route) + "\n", encoding="utf-8"
            )
            for index in range(2):
                (raw_directory / f"backend-{index}.metrics.jsonl").write_text(
                    json.dumps({"prometheus": before}) + "\n", encoding="utf-8"
                )
            with self.assertRaisesRegex(ValueError, "lacks counter"):
                summarize_reference_backends(
                    raw_directory, {"before": [before, before],
                                    "after": [before, before]},
                )

    def test_report_rejects_changed_offered_prompt(self) -> None:
        """A refreshed summary cannot silently accept different prompts."""
        options = PointOptions("round_robin", 1, 0, request_count=1, output_tokens=8)
        encoded = requests_jsonl(options)
        request = json.loads(encoded.splitlines()[0])
        body = {
            "model": MODEL_NAME, "messages": request["messages"],
            "max_completion_tokens": 8,
        }
        report = {"benchmarks": [{
            "requests": {
                "successful": [{"prompt_tokens": 509, "request_args": json.dumps({
                    "stream": True, "body": body,
                })}], "errored": [], "incomplete": [],
            },
            "metrics": {"request_totals": {"total": 1}},
        }]}
        parsed = {
            "successful_requests": 1, "ttft_sample_count": 1,
            "itl_sample_count": 1,
        }
        row = {
            **parsed, "offered_requests": 1, "measured_requests": 1,
            "total_requests": 1, "p95_evidence": "provisional",
            "goodput_tokens_per_second": None, "slo_qualified": None,
        }
        with tempfile.TemporaryDirectory() as directory:
            raw_directory = Path(directory)
            (raw_directory / "requests.jsonl").write_bytes(encoded)
            report_path = raw_directory / "guidellm.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with (patch("p2_benchmark.parse_guidellm_report", return_value=parsed),
                  patch("p2_benchmark.validate_request_count")):
                validate_report(row, raw_directory, {"request_count": 1})
                altered = json.loads(report_path.read_text(encoding="utf-8"))
                arguments = json.loads(altered["benchmarks"][0]["requests"][
                    "successful"
                ][0]["request_args"])
                arguments["body"]["messages"][1]["content"] = "different"
                altered["benchmarks"][0]["requests"]["successful"][0][
                    "request_args"
                ] = json.dumps(arguments)
                report_path.write_text(json.dumps(altered), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "offered request set mismatch"):
                    validate_report(row, raw_directory, {"request_count": 1})
                altered["benchmarks"][0]["requests"]["successful"][0][
                    "request_args"
                ] = json.dumps({"stream": True, "body": body})
                altered["benchmarks"][0]["requests"]["successful"][0][
                    "prompt_tokens"
                ] = 505
                report_path.write_text(json.dumps(altered), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "prompt token count mismatch"):
                    validate_report(row, raw_directory, {"request_count": 1})
        self.assertEqual(request_signature(body["messages"], 8),
                         request_signature(request["messages"], 8))


class ReferenceProcessTests(unittest.IsolatedAsyncioTestCase):
    """The reference subprocess is bounded and reaped on exit."""

    async def test_router_process_group_is_stopped(self) -> None:
        """The measured router does not remain alive after its point."""
        fake_process = SimpleNamespace(pid=4321, returncode=None)

        async def wait_for_exit() -> int:
            """Model a child that exits after termination."""
            fake_process.returncode = 0
            return 0

        fake_process.wait = wait_for_exit
        with tempfile.TemporaryDirectory() as directory:
            raw_directory = Path(directory)
            with (patch("p2_reference.available_port", return_value=8123),
                  patch("p2_reference.model_is_ready", return_value=True),
                  patch("p2_reference.asyncio.create_subprocess_exec",
                        return_value=fake_process),
                  patch("p2_benchmark.os.killpg") as terminate):
                async with serve_reference_router(
                    ("http://127.0.0.1:8011", "http://127.0.0.1:8012"),
                    raw_directory,
                ) as router_url:
                    self.assertEqual(router_url, "http://127.0.0.1:8123")
                terminate.assert_has_calls([
                    call(4321, signal.SIGTERM), call(4321, signal.SIGKILL),
                ])
                self.assertEqual(fake_process.returncode, 0)
                command = json.loads((raw_directory / "router-argv.json").read_text())
                self.assertEqual(command[command.index("--port") + 1], "8123")


if __name__ == "__main__":
    unittest.main()
