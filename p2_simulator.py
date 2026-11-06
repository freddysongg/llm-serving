"""Run two cache-enabled local simulators for the P2 routing experiment."""

from __future__ import annotations

import subprocess
import time
from contextlib import ExitStack, contextmanager
from http.client import RemoteDisconnected
from typing import Iterator
from urllib.error import URLError
from urllib.request import urlopen
from uuid import uuid4

from harness import SIMULATOR_FLAGS, SIMULATOR_IMAGE, wait_for_simulator

MODEL_NAME = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
RENDER_IMAGE = (
    "vllm/vllm-openai-cpu@"
    "sha256:2990e8ea76ee828a523598922efda6bc06513d48bdf91cc280aae415c144f5ce"
)
SIMULATOR_LATENCY_FLAGS = tuple(
    flag for flag in SIMULATOR_FLAGS if not flag.startswith("--model=")
)
RENDER_STARTUP_SECONDS = 240
RENDER_CHAT_TEMPLATE_KWARGS = '{"enable_thinking":false}'


def docker_output(*arguments: str) -> str:
    """Run one bounded Docker command and return its output."""
    return subprocess.run(
        ["docker", *arguments], check=True, capture_output=True, text=True, timeout=60,
    ).stdout.strip()


def remove_owned_container(container_id: str) -> None:
    """Release only the container ID returned by this context's Docker run."""
    result = subprocess.run(
        ["docker", "rm", "--force", container_id],
        check=False, capture_output=True, text=True, timeout=30,
    )
    if result.returncode != 0 and "No such container" not in result.stderr:
        raise RuntimeError(f"could not remove P2 container {container_id}: {result.stderr}")


def mapped_url(container_name: str, container_port: int) -> str:
    """Validate Docker's loopback-only ephemeral port mapping."""
    mapping = docker_output("port", container_name, f"{container_port}/tcp")
    if not mapping.startswith("127.0.0.1:"):
        raise ValueError(f"unexpected P2 Docker port mapping: {mapping}")
    host_port = int(mapping.removeprefix("127.0.0.1:"))
    if not 0 < host_port < 65536:
        raise ValueError(f"invalid P2 Docker port mapping: {mapping}")
    return f"http://127.0.0.1:{host_port}"


def wait_for_render(render_url: str, container_name: str) -> None:
    """Wait for the renderer's health endpoint before starting cache consumers."""
    deadline = time.monotonic() + RENDER_STARTUP_SECONDS
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urlopen(f"{render_url}/health", timeout=2) as response:
                if response.status == 200:
                    return
        except (URLError, RemoteDisconnected, ConnectionResetError, TimeoutError) as error:
            last_error = error
        if docker_output("inspect", "--format", "{{.State.Running}}", container_name) != "true":
            break
        time.sleep(0.5)
    log_result = subprocess.run(
        ["docker", "logs", "--tail", "60", container_name],
        check=False, capture_output=True, text=True, timeout=30,
    )
    logs = log_result.stdout + log_result.stderr
    raise TimeoutError(f"P2 renderer did not become healthy: {logs[-2000:]}") from last_error


@contextmanager
def run_p2_simulators() -> Iterator[tuple[str, str]]:
    """Own one renderer, two cached backends, and their temporary Docker network."""
    suffix = uuid4().hex[:12]
    network_name = f"llm-serving-p2-{suffix}"
    with ExitStack() as resources:
        docker_output("network", "create", network_name)
        resources.callback(docker_output, "network", "rm", network_name)

        render_name = f"{network_name}-render"
        render_id = docker_output(
            "run", "--detach", "--pull=never", "--platform", "linux/arm64",
            "--name", render_name, "--network", network_name,
            "--network-alias", "render", "--publish", "127.0.0.1::8082",
            "--entrypoint", "vllm", RENDER_IMAGE,
            "launch", "render", MODEL_NAME, "--host", "0.0.0.0", "--port", "8082",
            "--revision", MODEL_REVISION, "--tokenizer-revision", MODEL_REVISION,
            "--default-chat-template-kwargs", RENDER_CHAT_TEMPLATE_KWARGS,
        )
        if not render_id:
            raise ValueError("Docker did not return the P2 renderer container ID")
        resources.callback(remove_owned_container, render_id)
        wait_for_render(mapped_url(render_name, 8082), render_name)

        backend_urls = []
        for backend_index in range(2):
            backend_name = f"{network_name}-sim-{backend_index}"
            backend_id = docker_output(
                "run", "--detach", "--pull=never", "--name", backend_name,
                "--network", network_name, "--publish", "127.0.0.1::8000",
                "--env", f"POD_IP=127.0.0.{backend_index + 2}",
                SIMULATOR_IMAGE, f"--model={MODEL_NAME}",
                *SIMULATOR_LATENCY_FLAGS,
                "--enable-kvcache", "--render-url=http://render:8082",
            )
            if not backend_id:
                raise ValueError("Docker did not return a P2 simulator container ID")
            resources.callback(remove_owned_container, backend_id)
            backend_url = mapped_url(backend_name, 8000)
            wait_for_simulator(backend_url)
            backend_urls.append(backend_url)
        yield backend_urls[0], backend_urls[1]
