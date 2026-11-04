"""Docker-backed check of the complete local benchmark command."""

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from harness import RESULT_ARTIFACT_SUFFIXES


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKLOADS = ("chat", "rag")


def run_harness_command(
    command: list[str], environment: dict[str, str], timeout_seconds: float,
) -> str:
    """Interrupt Python so its Docker context manager can run before forcing exit."""
    with subprocess.Popen(
        command, cwd=PROJECT_ROOT, env=environment, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, start_new_session=True,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout_seconds)
        except subprocess.TimeoutExpired as error:
            process.send_signal(signal.SIGINT)
            try:
                process.communicate(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.communicate()
            raise TimeoutError("harness command timed out") from error
        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, command, stdout, stderr)
        return stdout


def stop_named_simulator(container_name: str) -> bool:
    """Stop only the uniquely named container created by this test."""
    running_containers = subprocess.run(
        ["docker", "ps", "--filter", f"name={container_name}", "--format", "{{.Names}}"],
        check=True, capture_output=True, text=True,
    ).stdout.splitlines()
    if container_name not in running_containers:
        return False
    subprocess.run(["docker", "stop", container_name], check=True, capture_output=True, text=True)
    return True


def isolated_docker_environment(temporary_directory: str) -> tuple[dict[str, str], str]:
    """Give this test's simulator a unique name for exact cleanup."""
    container_name = f"llm-serving-e2e-{Path(temporary_directory).name}"
    docker_path = shutil.which("docker")
    if docker_path is None:
        raise RuntimeError("Docker is required for the end-to-end test")
    docker_wrapper = Path(temporary_directory) / "docker"
    docker_wrapper.write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = run ]; then shift; exec {shlex.quote(docker_path)} '
        f'run --name {shlex.quote(container_name)} "$@"; fi\n'
        f'exec {shlex.quote(docker_path)} "$@"\n',
        encoding="utf-8",
    )
    docker_wrapper.chmod(0o700)
    return os.environ | {
        "PATH": f"{temporary_directory}{os.pathsep}{os.environ['PATH']}"
    }, container_name


class HarnessEndToEndTests(unittest.TestCase):
    """Exercise GuideLLM, the simulator, persisted evidence, plots, and resume."""

    def assert_no_named_simulator(self, container_name: str) -> None:
        """Release a leaked test container and report failed harness cleanup."""
        self.assertFalse(
            stop_named_simulator(container_name), "harness left its simulator running",
        )

    def assert_result_artifacts(self, result_file: Path) -> None:
        """Check that a saved point has its original evidence."""
        result_row = json.loads(result_file.read_bytes())
        self.assertEqual(result_row["point_name"], result_file.stem)
        self.assertEqual(result_row["config_hash"], result_file.parent.name)
        self.assertGreater(result_row["successful_requests"], 0)
        for artifact_field in RESULT_ARTIFACT_SUFFIXES:
            artifact_path = result_file.parent / result_row[artifact_field]
            self.assertTrue(artifact_path.is_file(), artifact_path)
            self.assertGreater(artifact_path.stat().st_size, 0)

    def test_smoke_run_and_resume(self) -> None:
        """One local sweep produces both workloads and skips valid saved points."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_directory = Path(temporary_directory) / "results"
            environment, container_name = isolated_docker_environment(temporary_directory)
            self.addCleanup(self.assert_no_named_simulator, container_name)
            command = [
                sys.executable, "harness.py",
                "--duration-seconds", "10", "--streams", "1",
                "--results-dir", str(results_directory),
            ]
            first_run = run_harness_command(command, environment, 180)
            self.assertIn("Running chat-1", first_run)
            self.assertIn("Running rag-1", first_run)

            result_files = sorted(results_directory.glob("*/[cr]*-1.json"))
            self.assertEqual({path.stem for path in result_files}, {"chat-1", "rag-1"})
            saved_rows = {path: path.read_bytes() for path in result_files}
            for result_file in result_files:
                self.assert_result_artifacts(result_file)
            for workload in WORKLOADS:
                plot_path = result_files[0].parent / f"{workload}-curve.png"
                self.assertTrue(plot_path.is_file(), plot_path)
                self.assertGreater(plot_path.stat().st_size, 0)

            self.assertNotIn("Running ", run_harness_command(command, environment, 180))
            for result_file, saved_row in saved_rows.items():
                self.assertEqual(result_file.read_bytes(), saved_row)

    def test_command_timeout_interrupts_process(self) -> None:
        """A hung child receives SIGINT and is reaped before the test returns."""
        command = [sys.executable, "-c", "import time; time.sleep(60)"]
        with self.assertRaisesRegex(TimeoutError, "harness command timed out"):
            run_harness_command(command, dict(os.environ), 0.1)


if __name__ == "__main__":
    unittest.main()
