"""Check P2's two cache-enabled simulator backends and owned cleanup."""

import json
import subprocess
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen

from harness import metric_sample, read_metrics_snapshot
from p2_simulator import MODEL_NAME, run_p2_simulators

HITS = "vllm:prefix_cache_hits_total"
QUERIES = "vllm:prefix_cache_queries_total"


def docker_resource_ids(*arguments: str) -> set[str]:
    """Snapshot only resources named for P2 test contexts."""
    result = subprocess.run(
        ["docker", *arguments], check=True, capture_output=True, text=True, timeout=30,
    )
    return set(result.stdout.splitlines())


def streamed_request(backend_url: str) -> bytes:
    """Send a repeated prompt with more than one cached token block."""
    body = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "Shared prefix for cache locality. " * 24},
            {"role": "user", "content": "Give one short answer."},
        ],
        "max_tokens": 4,
        "stream": True,
    }
    request = Request(
        f"{backend_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    with urlopen(request, timeout=60) as response:
        if response.status != 200:
            raise AssertionError(f"simulator returned HTTP {response.status}")
        return response.read()


class P2SimulatorLifecycleTests(unittest.TestCase):
    """Ensure a startup failure releases every resource this context owns."""

    def test_failed_container_start_does_not_remove_another_container(self) -> None:
        """A name conflict must not make cleanup delete the existing container."""
        def docker_command(*arguments: str) -> str:
            if arguments[0] == "run":
                raise subprocess.CalledProcessError(125, ["docker", *arguments])
            return "network-created"

        with (
            patch("p2_simulator.docker_output", side_effect=docker_command) as docker_output,
            patch("p2_simulator.remove_owned_container") as remove_container,
        ):
            with self.assertRaises(subprocess.CalledProcessError), run_p2_simulators():
                self.fail("failed Docker run must prevent the context from yielding")
        remove_container.assert_not_called()
        self.assertEqual(docker_output.call_args_list[-1].args[:2], ("network", "rm"))

    def test_second_backend_failure_releases_started_containers_and_network(self) -> None:
        """No partial two-backend setup survives failed readiness."""
        with (
            patch("p2_simulator.docker_output") as docker_output,
            patch("p2_simulator.mapped_url", return_value="http://127.0.0.1:1234"),
            patch("p2_simulator.wait_for_render"),
            patch("p2_simulator.wait_for_simulator", side_effect=[None, TimeoutError]),
            patch("p2_simulator.remove_owned_container") as remove_container,
        ):
            with self.assertRaises(TimeoutError), run_p2_simulators():
                self.fail("startup must fail before yielding")
        render_command = docker_output.call_args_list[1].args
        self.assertEqual(render_command[
            render_command.index("--default-chat-template-kwargs") + 1
        ], '{"enable_thinking":false}')
        self.assertEqual(remove_container.call_count, 3)
        self.assertEqual(docker_output.call_args_list[-1].args[:2], ("network", "rm"))


class P2SimulatorDockerTests(unittest.TestCase):
    """Exercise real tokenization, cache counters, SSE, and cleanup."""

    def test_two_backends_reuse_shared_prompt_blocks(self) -> None:
        """Both simulators report real cache hits after a repeated prompt."""
        containers_before = docker_resource_ids(
            "ps", "-aq", "--filter", "name=llm-serving-p2-"
        )
        networks_before = docker_resource_ids(
            "network", "ls", "-q", "--filter", "name=llm-serving-p2-"
        )

        def assert_no_leak() -> None:
            self.assertEqual(docker_resource_ids(
                "ps", "-aq", "--filter", "name=llm-serving-p2-"
            ), containers_before)
            self.assertEqual(docker_resource_ids(
                "network", "ls", "-q", "--filter", "name=llm-serving-p2-"
            ), networks_before)

        self.addCleanup(assert_no_leak)
        with run_p2_simulators() as backend_urls:
            self.assertEqual(len(set(backend_urls)), 2)
            for backend_url in backend_urls:
                first_stream = streamed_request(backend_url)
                first = read_metrics_snapshot(backend_url)
                second_stream = streamed_request(backend_url)
                second = read_metrics_snapshot(backend_url)
                self.assertIn(b"data: [DONE]", first_stream)
                self.assertIn(b"data: [DONE]", second_stream)
                self.assertGreater(metric_sample(second, QUERIES), metric_sample(first, QUERIES))
                self.assertGreater(metric_sample(second, HITS), metric_sample(first, HITS))


if __name__ == "__main__":
    unittest.main()
