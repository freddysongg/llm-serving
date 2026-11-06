"""Verify P2's fixed request set, raw evidence, and one measured local point."""

import asyncio
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from shutil import copytree
from unittest.mock import patch
from uuid import uuid4

from p2_benchmark import (
    FAMILY_ORDER, PointOptions, artifact_hashes, backend_metric_bracket,
    counter_deltas, existing_point, load_tokenizer,
    guidellm_command, point_configuration, point_path, requests_jsonl, run_point,
    stop_process_group, summarize_backends, token_ids,
    validate_backend_evidence, validate_request_count, verify_prefix_families,
)
from p2_router import RouterConfig, RouterState


class P2RequestSetTests(unittest.TestCase):
    """Give every policy the same 64 paired prefix families."""

    def test_request_set_is_policy_independent_and_token_stable(self) -> None:
        """Policy and repeat do not change offered prompts or affinity keys."""
        self.assertEqual(PointOptions("round_robin", 2, 0).request_count, 128)
        first = requests_jsonl(PointOptions("round_robin", 2, 0))
        self.assertEqual(first, requests_jsonl(PointOptions("prefix_affinity", 2, 1)))
        rows = [json.loads(line) for line in first.splitlines()]
        self.assertEqual(len(rows), 128)
        self.assertEqual(len(FAMILY_ORDER), 128)
        self.assertEqual(Counter(FAMILY_ORDER), {family: 2 for family in range(64)})
        randomizer = random.Random(42)
        for wave in range(4):
            families = list(range(wave * 16, (wave + 1) * 16))
            shuffled = families.copy()
            randomizer.shuffle(shuffled)
            self.assertEqual(FAMILY_ORDER[wave * 32:(wave + 1) * 32],
                             tuple(families + shuffled))
        self.assertEqual(len({row["messages"][1]["content"] for row in rows}), 128)
        self.assertTrue(all(f"Case {index:06d}" in row["messages"][1]["content"]
                            for index, row in enumerate(rows)))
        tokenizer = load_tokenizer()
        buckets, input_lengths = verify_prefix_families(first, tokenizer)
        self.assertEqual(len(buckets), 64)
        self.assertEqual(set(input_lengths), {509})
        tokenized = [token_ids(tokenizer, row["messages"]) for row in rows]
        shared_lengths = []
        for family in range(64):
            pair = [tokenized[index] for index, label in enumerate(FAMILY_ORDER)
                    if label == family]
            self.assertEqual(pair[0][:128], pair[1][:128])
            shared = next((index for index, tokens in enumerate(
                zip(*pair)
            ) if tokens[0] != tokens[1]), 509)
            shared_lengths.append(shared)
            self.assertGreaterEqual(shared, 128)
        self.assertEqual(Counter(shared_lengths), {131: 4, 132: 59, 133: 1})

    def test_sequential_round_robin_splits_32_of_64_pairs(self) -> None:
        """The shuffled revisit moves half the families to the other backend."""
        rows = [json.loads(line) for line in requests_jsonl(
            PointOptions("round_robin", 2, 0)
        ).splitlines()]
        tokenizer = load_tokenizer()

        async def route_trace() -> list[int]:
            """Call round-robin at sequential arrival for the complete trace."""
            router = RouterState(RouterConfig(
                ("http://127.0.0.1:1", "http://127.0.0.1:2"),
                "round_robin", 128, 1,
            ), lambda messages: token_ids(tokenizer, messages))
            selections = []
            for request in rows:
                chosen = await router.choose_backend(request["messages"])
                selections.append(chosen)
                await router.release_backend(chosen)
            return selections

        selections = asyncio.run(route_trace())
        self.assertEqual(Counter(selections), {0: 64, 1: 64})
        self.assertEqual(sum(len({selections[index] for index, label in
                                  enumerate(FAMILY_ORDER) if label == family}) == 2
                             for family in range(64)), 32)

    def test_guidellm_command_and_point_pin_drain_wrapper(self) -> None:
        """A wrapper change must create a new immutable point identity."""
        options = PointOptions("round_robin", 1, 0)
        wrapper = Path(__file__).resolve().parents[1] / "p2_guidellm.py"
        command = guidellm_command("http://127.0.0.1:8000", options, Path("raw"))
        self.assertEqual(command[:3], [sys.executable, str(wrapper), "run"])
        configuration = point_configuration(options, "request-hash", "image-id", [], [])
        self.assertEqual(configuration["guidellm_wrapper_sha256"],
                         hashlib.sha256(wrapper.read_bytes()).hexdigest())
        self.assertEqual(configuration["guidellm_wrapper_target_version"], "0.8.1")
        self.assertEqual(configuration["render_chat_template_kwargs"],
                         {"enable_thinking": False})
        self.assertEqual(configuration["expected_prompt_tokens"], 509)
        self.assertEqual(configuration["raw_schema"], 8)
        source_root = Path(__file__).resolve().parents[1]
        for filename in ("p2_benchmark.py", "p2_simulator.py", "harness.py",
                         "uv.lock", "p2_guidellm.py"):
            self.assertEqual(configuration["shared_source_sha256"][filename],
                             hashlib.sha256((source_root / filename).read_bytes()).hexdigest())
        self.assertEqual(configuration["router_source_sha256"], hashlib.sha256(
            (source_root / "p2_router.py").read_bytes()
        ).hexdigest())

    def test_missing_counter_after_selected_request_is_rejected(self) -> None:
        """A missing cache series cannot be interpreted as a zero hit rate."""
        with self.assertRaisesRegex(ValueError, "lacks counter"):
            counter_deltas("", "", selected_requests=1)
        with self.assertRaisesRegex(ValueError, "zero cache queries"):
            counter_deltas(
                "vllm:prefix_cache_hits_total 0\nvllm:prefix_cache_queries_total 1\n",
                "vllm:prefix_cache_hits_total 0\nvllm:prefix_cache_queries_total 1\n",
                selected_requests=1,
            )
        with self.assertRaisesRegex(ValueError, "hits exceed queries"):
            counter_deltas(
                "vllm:prefix_cache_hits_total 0\nvllm:prefix_cache_queries_total 0\n",
                "vllm:prefix_cache_hits_total 2\nvllm:prefix_cache_queries_total 1\n",
                selected_requests=1,
            )

    def test_archive_needs_sample_during_scheduler_measurement(self) -> None:
        """Warmup-only scrapes do not document the measured interval."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            raw_directory = Path(temporary_directory)
            before = ("vllm:num_requests_waiting 0\n"
                      "vllm:num_requests_running 0\n")
            after = (before + "vllm:prefix_cache_hits_total 1\n"
                     "vllm:prefix_cache_queries_total 2\n")
            captures = [
                {"unix_time_seconds": 0.0, "prometheus": before},
                {"unix_time_seconds": 1.0, "prometheus": before},
                {"unix_time_seconds": 3.0, "prometheus": after},
            ]
            for index in range(2):
                (raw_directory / f"backend-{index}.before.prom").write_text(before)
                (raw_directory / f"backend-{index}.after.prom").write_text(after)
                (raw_directory / f"backend-{index}.metrics.jsonl").write_text(
                    "\n".join(json.dumps(capture) for capture in captures) + "\n"
                )
            (raw_directory / "guidellm.json").write_text(json.dumps({
                "benchmarks": [{"scheduler_metrics": {
                    "measure_start_time": 1.5, "measure_end_time": 2.0,
                }}],
            }))
            (raw_directory / "metrics.errors.jsonl").touch()
            bracket = {"before": [before, before], "after": [after, after]}
            decisions = [{"backend_index": 0}, {"backend_index": 1}]
            row = {
                "profile_started_unix": 0.5,
                "profile_ended_unix": 2.5,
                "metrics_scrape_failures": 0,
                "backend_metrics": summarize_backends(raw_directory, bracket, decisions),
            }
            with self.assertRaisesRegex(ValueError, "in-measure metrics"):
                validate_backend_evidence(row, raw_directory, decisions)

    def test_windowed_metrics_can_count_less_than_offered_requests(self) -> None:
        """Keep full scheduler evidence when a measured tail is excluded."""
        report = {"benchmarks": [{
            "metrics": {"request_totals": {
                "successful": 7, "errored": 0, "incomplete": 0, "total": 7,
            }},
            "scheduler_metrics": {"requests_made": {
                "successful": 8, "errored": 0, "incomplete": 0, "total": 8,
            }},
            "scheduler_state": {"created_requests": 8, "processed_requests": 8},
            "requests": {"successful": [{} for _ in range(8)],
                         "errored": [], "incomplete": []},
        }]}
        validate_request_count(report, 8)
        report["benchmarks"][0]["requests"]["successful"].pop()
        with self.assertRaisesRegex(ValueError, "offered request count"):
            validate_request_count(report, 8)


class P2PointDockerTests(unittest.TestCase):
    """Use real GuideLLM, streamed proxy, and two cache-enabled simulators."""

    def assert_recomputed_bundle_rejected(
        self, row_path: Path, row: dict, edits: dict[str, bytes],
        row_changes: dict, reason: str,
    ) -> None:
        """Prove validation rejects changed semantics after hashes are refreshed."""
        raw_directory = row_path.parent / row["raw_directory"]
        original_files = {
            name: (raw_directory / name).read_bytes() for name in edits
        }
        original_row = row_path.read_bytes()
        try:
            for name, content in edits.items():
                (raw_directory / name).write_bytes(content)
            altered_row = {**row, **row_changes, "raw_sha256": artifact_hashes(raw_directory)}
            if any(name.endswith(".metrics.jsonl") for name in edits):
                bracket = backend_metric_bracket(raw_directory)
                decisions = [json.loads(line) for line in (
                    raw_directory / "decisions.jsonl"
                ).read_text(encoding="utf-8").splitlines()]
                altered_row["backend_metrics"] = summarize_backends(
                    raw_directory, bracket, decisions,
                )
            row_path.write_text(json.dumps(altered_row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, reason):
                existing_point(row_path)
        finally:
            for name, content in original_files.items():
                (raw_directory / name).write_bytes(content)
            row_path.write_bytes(original_row)

    def check_raw_tamper(self, row_path: Path, row: dict) -> None:
        """Reject semantic edits even when their artifact digests are refreshed."""
        raw_directory = row_path.parent / row["raw_directory"]
        report = json.loads((raw_directory / "guidellm.json").read_bytes())
        first_request = report["benchmarks"][0]["requests"]["successful"][0]
        request_args = json.loads(first_request["request_args"])
        request_args["body"]["messages"][1]["content"] = "changed offered prompt"
        first_request["request_args"] = json.dumps(request_args)
        self.assert_recomputed_bundle_rejected(
            row_path, row, {"guidellm.json": json.dumps(report).encode()}, {},
            "offered request set mismatch",
        )
        report = json.loads((raw_directory / "guidellm.json").read_bytes())
        report["benchmarks"][0]["requests"]["successful"][0]["prompt_tokens"] = 505
        self.assert_recomputed_bundle_rejected(
            row_path, row, {"guidellm.json": json.dumps(report).encode()}, {},
            "prompt token count mismatch",
        )
        decisions = [json.loads(line) for line in (
            raw_directory / "decisions.jsonl"
        ).read_text(encoding="utf-8").splitlines()]
        decisions[0].update({"outcome": "backend_error", "status_code": 429})
        self.assert_recomputed_bundle_rejected(
            row_path, row, {"decisions.jsonl": (
                "\n".join(json.dumps(decision) for decision in decisions) + "\n"
            ).encode()}, {}, "decision outcome",
        )
        decisions[0].update({"outcome": "completed", "status_code": 200,
                             "policy": "least_waiting"})
        self.assert_recomputed_bundle_rejected(
            row_path, row, {"decisions.jsonl": (
                "\n".join(json.dumps(decision) for decision in decisions) + "\n"
            ).encode()}, {}, "decision policy",
        )
        decisions[0].update({
            "policy": "round_robin",
            "request_signature_sha256": decisions[1]["request_signature_sha256"],
        })
        self.assert_recomputed_bundle_rejected(
            row_path, row, {"decisions.jsonl": (
                "\n".join(json.dumps(decision) for decision in decisions) + "\n"
            ).encode()}, {}, "decision request signature",
        )
        archive = raw_directory / "backend-0.metrics.jsonl"
        captures = archive.read_text(encoding="utf-8").splitlines()
        shortened = "\n".join((captures[0], captures[-1])) + "\n"
        self.assert_recomputed_bundle_rejected(
            row_path, row, {"backend-0.metrics.jsonl": shortened.encode()},
            {}, "in-profile metrics",
        )
        measure = report["benchmarks"][0]["scheduler_metrics"]
        outside_measure = [capture for capture in captures if not (
            measure["measure_start_time"] <= json.loads(capture)["unix_time_seconds"]
            <= measure["measure_end_time"]
        )]
        self.assertLess(len(outside_measure), len(captures))
        self.assertGreaterEqual(len(outside_measure), 3)
        self.assert_recomputed_bundle_rejected(
            row_path, row, {"backend-0.metrics.jsonl": (
                "\n".join(outside_measure) + "\n"
            ).encode()}, {}, "in-measure metrics",
        )
        metrics_path = raw_directory / "backend-0.after.prom"
        metrics_path.write_text("corrupted\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            existing_point(row_path)

    def test_point_evidence_resume_and_tamper(self) -> None:
        """One streamed point publishes only complete, immutable raw evidence."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            options = PointOptions("round_robin", 2, 0, 8, 4, 240)
            results_root = Path(temporary_directory)
            try:
                row = run_point(options, results_root)
            except ValueError:
                diagnostic_path = Path("results/p2-ci-failure") / uuid4().hex
                diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
                copytree(results_root, diagnostic_path)
                raise
            row_path = point_path(results_root, row["configuration"])
            self.assertEqual(row["offered_requests"], 8)
            self.assertGreater(row["measured_requests"], 0)
            self.assertLessEqual(row["measured_requests"], 8)
            self.assertEqual(row["total_requests"], row["measured_requests"])
            self.assertEqual(row["p95_evidence"], "provisional")
            self.assertIsNone(row["slo_qualified"])
            self.assertEqual(sum(backend["selected_requests"] for backend in row[
                "backend_metrics"
            ]), 8)
            self.assertEqual(len(row["configuration"]["prefix_family_buckets"]), 8)
            self.assertEqual(len(row["configuration"]["input_token_lengths"]), 8)
            report = json.loads((row_path.parent / row["raw_directory"]
                                 / "guidellm.json").read_text(encoding="utf-8"))
            self.assertEqual({request["prompt_tokens"] for status in (
                "successful", "errored", "incomplete"
            ) for request in report["benchmarks"][0]["requests"][status]}, {509})
            raw_directory = row_path.parent / row["raw_directory"]
            self.assertEqual(hashlib.sha256((raw_directory / "requests.jsonl").read_bytes()
                                            ).hexdigest(), row["configuration"]["request_sha256"])
            with patch("p2_benchmark.run_p2_simulators") as start_simulators:
                self.assertEqual(run_point(options, results_root), row)
                start_simulators.assert_not_called()
            self.check_raw_tamper(row_path, row)


class P2ProcessCleanupTests(unittest.IsolatedAsyncioTestCase):
    """Stop descendants after the process-group leader has exited."""

    async def test_term_ignoring_cpu_child_is_killed(self) -> None:
        """A leader exiting on TERM must not leave its child running."""
        child_script = (
            "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "print('ready', flush=True); time.sleep(30)"
        )
        leader_script = (
            "import subprocess,sys,time; "
            f"child=subprocess.Popen([sys.executable, '-c', {child_script!r}], "
            "stdout=subprocess.PIPE, text=True); "
            "child.stdout.readline(); print(child.pid, flush=True); time.sleep(30)"
        )
        leader = await asyncio.create_subprocess_exec(
            sys.executable, "-c", leader_script,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        child_pid = int(await asyncio.wait_for(leader.stdout.readline(), timeout=5))

        def child_is_running() -> bool:
            status = subprocess.run(
                ["ps", "-o", "stat=", "-p", str(child_pid)],
                capture_output=True, text=True, check=False,
            ).stdout.strip()
            return bool(status) and not status.startswith("Z")

        try:
            await stop_process_group(leader)
            for _ in range(40):
                if not child_is_running():
                    break
                await asyncio.sleep(0.05)
            self.assertFalse(child_is_running())
        finally:
            try:
                os.killpg(leader.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await leader.wait()


if __name__ == "__main__":
    unittest.main()
