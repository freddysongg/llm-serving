"""Measure the pinned Production Stack router on P2's fixed local workload."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import platform
import re
import socket
import subprocess
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import AsyncIterator
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

from harness import configuration_hash
from p2_benchmark import (
    PointOptions, add_load_arguments, backend_metric_bracket, base_point_row,
    create_raw_directory,
    load_tokenizer, measure_backend_profile, point_configuration,
    print_point_summary, publish_point, requests_jsonl, stop_process_group,
    source_sha256, summarize_backends, validate_backend_evidence,
    validate_guidellm_report,
    verify_prefix_families,
)
from p2_simulator import MODEL_NAME, SIMULATOR_IMAGE, run_p2_simulators

REFERENCE_COMMIT = "e8cb4959ebfa333714ef468a3aefe158a65a09e6"
REFERENCE_SOURCE = (
    "git+https://github.com/vllm-project/production-stack.git@"
    f"{REFERENCE_COMMIT}"
)
REFERENCE_POLICY = "production_stack_prefixaware"
ROUTE_LOGGER = "vllm_router.services.request_service.request"
ROUTE_PATTERN = re.compile(
    r"^Routing request (\S+) with session id .* to (http://127\.0\.0\.1:\d+) "
    r"at [0-9.]+, process time = [0-9.]+$"
)
RAW_FILES = (
    "configuration.json", "requests.jsonl", "guidellm.json", "guidellm.log",
    "router.log", "router-argv.json", "reference-packages.json",
    "metrics.errors.jsonl",
    "backend-0.before.prom", "backend-0.after.prom", "backend-0.metrics.jsonl",
    "backend-1.before.prom", "backend-1.after.prom", "backend-1.metrics.jsonl",
)


def reference_command(backend_urls: tuple[str, str], port: int) -> list[str]:
    """Run only the pinned Python router, with static local discovery."""
    return [
        "uv", "tool", "run", "--from", REFERENCE_SOURCE, "vllm-router",
        "--host", "127.0.0.1", "--port", str(port),
        "--service-discovery", "static",
        "--static-backends", ",".join(backend_urls),
        "--static-models", f"{MODEL_NAME},{MODEL_NAME}",
        "--routing-logic", "prefixaware", "--prefix-min-match-length", "0",
        "--max-instance-failover-reroute-attempts", "0",
        "--log-level", "info", "--log-format", "json",
    ]


def reference_packages() -> bytes:
    """Record exact installed distributions behind the pinned router source."""
    script = (
        'import importlib.metadata as m, json; '
        'print(json.dumps(sorted((d.metadata["Name"], d.version) '
        'for d in m.distributions())))'
    )
    output = subprocess.run(
        ["uv", "tool", "run", "--from", REFERENCE_SOURCE, "python", "-c", script],
        check=True, capture_output=True, timeout=120,
    ).stdout
    packages = json.loads(output)
    if not any(name == "vllm-router" for name, _version in packages):
        raise ValueError("reference router environment lacks its distribution")
    return json.dumps(packages, separators=(",", ":")).encode("utf-8") + b"\n"


def reference_configuration(options: PointOptions, request_sha256: str,
                            simulator_image_id: str,
                            trace_summary: tuple[list[int], list[int]],
                            package_sha256: str) -> dict[str, object]:
    """Identify the same workload with the reference source and runtime pin."""
    configuration = point_configuration(
        options, request_sha256, simulator_image_id,
        *trace_summary,
    )
    for custom_key in ("uvicorn_version", "prefix_family_buckets",
                       "prefix_token_count", "max_inflight_gap",
                       "router_source_sha256"):
        del configuration[custom_key]
    return {
        **configuration,
        "policy": REFERENCE_POLICY,
        "reference_source": REFERENCE_SOURCE,
        "reference_commit": REFERENCE_COMMIT,
        "reference_version": subprocess.run(
            ["uv", "tool", "run", "--from", REFERENCE_SOURCE, "vllm-router", "--version"],
            check=True, capture_output=True, text=True, timeout=120,
        ).stdout.strip(),
        "uv_version": subprocess.run(
            ["uv", "--version"], check=True, capture_output=True,
            text=True, timeout=10,
        ).stdout.strip(),
        "host_machine": platform.machine(),
        "reference_packages_sha256": package_sha256,
        "reference_adapter_sha256": source_sha256("p2_reference.py"),
        "reference_prefix_unit": "characters",
        "reference_prefix_min_match_length": 0,
        "reference_static_health_checks": False,
        "reference_failover_reroutes": 0,
        "placement_evidence": "router_info_log_backend_counts",
        "raw_schema": 2,
    }


def point_path(results_root: Path, configuration: dict[str, object]) -> Path:
    """Keep reference rows distinct from the three custom policy arms."""
    point_name = (f"reference-c{configuration['concurrency']}"
                  f"-r{configuration['repeat']}")
    return (results_root / "p2_reference" / configuration_hash(configuration)
            / f"{point_name}.json")


def artifact_hashes(raw_directory: Path) -> dict[str, str]:
    """Bind all source data, logs, and samples to the summary row."""
    return {
        name: hashlib.sha256((raw_directory / name).read_bytes()).hexdigest()
        for name in RAW_FILES
    }


def validate_router_command(raw_directory: Path) -> tuple[str, str]:
    """Require the same pinned policy and two local replicas in the raw argv."""
    command = json.loads((raw_directory / "router-argv.json").read_text(
        encoding="utf-8"
    ))
    if not isinstance(command, list):
        raise ValueError("reference router command is not an argument list")
    try:
        port = int(command[command.index("--port") + 1])
        backend_urls = tuple(command[command.index("--static-backends") + 1].split(","))
    except (ValueError, IndexError, AttributeError) as error:
        raise ValueError("reference router command lacks static backends") from error
    if (not 0 < port < 65536 or len(backend_urls) != 2
            or len(set(backend_urls)) != 2 or any(
                urlsplit(backend_url).scheme != "http"
                or urlsplit(backend_url).hostname != "127.0.0.1"
                or urlsplit(backend_url).port is None
                or urlsplit(backend_url).path
                for backend_url in backend_urls
            ) or command != reference_command(backend_urls, port)):
        raise ValueError("reference router command mismatch")
    return backend_urls


def routed_decisions(raw_directory: Path) -> list[dict[str, object]]:
    """Recover each selected backend from the pinned router's INFO log."""
    backend_urls = validate_router_command(raw_directory)
    seen_ids: set[str] = set()
    decisions = []
    for line in (raw_directory / "router.log").read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            if "Routing request " in line:
                raise ValueError("reference route log is not JSON") from error
            continue
        if (not isinstance(record, dict) or record.get("logger") != ROUTE_LOGGER
                or not str(record.get("message", "")).startswith("Routing request ")):
            continue
        if record.get("level") != "INFO":
            raise ValueError("reference route log is not INFO")
        match = ROUTE_PATTERN.fullmatch(record["message"])
        if match is None:
            raise ValueError("reference route log format changed")
        request_id, backend_url = match.groups()
        if request_id in seen_ids or backend_url not in backend_urls:
            raise ValueError("reference route ID or backend mismatch")
        seen_ids.add(request_id)
        decisions.append({
            "request_id": request_id,
            "backend_index": backend_urls.index(backend_url),
        })
    return decisions


def available_port() -> int:
    """Find a loopback port for the subprocess that owns its listener."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def model_is_ready(router_url: str) -> bool:
    """Wait for both the router and its advertised fixed model."""
    try:
        with urlopen(f"{router_url}/health", timeout=2) as health:
            if health.status != 200:
                return False
        with urlopen(f"{router_url}/v1/models", timeout=2) as response:
            models = json.load(response)
            return response.status == 200 and any(
                model.get("id") == MODEL_NAME for model in models.get("data", [])
            )
    except (URLError, TimeoutError, ConnectionError, ValueError):
        return False


@asynccontextmanager
async def serve_reference_router(backend_urls: tuple[str, str], raw_directory: Path
                                 ) -> AsyncIterator[str]:
    """Start one pinned router and reap only its process group."""
    port = available_port()
    command = reference_command(backend_urls, port)
    (raw_directory / "router-argv.json").write_text(
        json.dumps(command, indent=2) + "\n", encoding="utf-8"
    )
    router_url = f"http://127.0.0.1:{port}"
    with (raw_directory / "router.log").open("wb") as log_file:
        process = await asyncio.create_subprocess_exec(
            *command, stdout=log_file, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 120
            while not await asyncio.to_thread(model_is_ready, router_url):
                if process.returncode is not None:
                    raise RuntimeError("reference router exited before readiness")
                if time.monotonic() >= deadline:
                    raise TimeoutError("reference router did not become ready")
                await asyncio.sleep(0.2)
            yield router_url
        finally:
            await stop_process_group(process)


async def ignore_waiting(_index: int, _count: int) -> None:
    """The reference router owns its load state."""


async def capture_point(backend_urls: tuple[str, str], options: PointOptions,
                        raw_directory: Path) -> dict[str, object]:
    """Bracket the same GuideLLM load with direct backend metric captures."""
    recorder = SimpleNamespace(update_waiting=ignore_waiting)
    async with serve_reference_router(backend_urls, raw_directory) as router_url:
        capture = await measure_backend_profile(
            backend_urls, router_url, options, raw_directory, recorder,
        )
    return capture


def summarize_reference_backends(raw_directory: Path,
                                 capture: dict[str, object]) -> list[dict[str, object]]:
    """Require cache counters on every backend selected by the router."""
    return summarize_backends(raw_directory, capture, routed_decisions(raw_directory))


def validate_report(row: dict[str, object], raw_directory: Path,
                    configuration: dict[str, object]) -> None:
    """Recompute the finite offered set and windowed SLO evidence."""
    validate_guidellm_report(row, raw_directory, configuration)


def validate_point(row: dict[str, object], row_path: Path) -> None:
    """Reject a saved reference point if raw evidence or identity drifted."""
    configuration = row.get("configuration")
    if not isinstance(configuration, dict) or point_path(
        row_path.parents[2], configuration
    ) != row_path or row.get("config_hash") != configuration_hash(configuration):
        raise ValueError("reference row identity mismatch")
    relative = row.get("raw_directory")
    if not isinstance(relative, str):
        raise ValueError("reference raw directory missing")
    raw_directory = (row_path.parent / relative).resolve()
    if not raw_directory.is_relative_to((row_path.parent / "raw").resolve()):
        raise ValueError("reference raw directory escapes point")
    try:
        if row.get("raw_sha256") != artifact_hashes(raw_directory):
            raise ValueError("reference raw artifact digest mismatch")
        if json.loads((raw_directory / "configuration.json").read_text(
            encoding="utf-8"
        )) != configuration:
            raise ValueError("reference raw configuration mismatch")
        if hashlib.sha256((raw_directory / "requests.jsonl").read_bytes()).hexdigest(
        ) != configuration["request_sha256"]:
            raise ValueError("reference request set mismatch")
        if hashlib.sha256((raw_directory / "reference-packages.json").read_bytes(
        )).hexdigest() != configuration["reference_packages_sha256"]:
            raise ValueError("reference environment mismatch")
        decisions = routed_decisions(raw_directory)
        if len(decisions) != configuration["request_count"]:
            raise ValueError("reference routed request count mismatch")
        validate_report(row, raw_directory, configuration)
        bracket = backend_metric_bracket(raw_directory)
        expected = summarize_reference_backends(raw_directory, bracket)
        if row.get("backend_metrics") != expected or sum(
            backend["counter_deltas"]["vllm:prefix_cache_queries_total"]
            for backend in expected
        ) <= 0:
            raise ValueError("reference backend counters mismatch")
        validate_backend_evidence(row, raw_directory, decisions)
    except (OSError, KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("reference raw evidence incomplete or corrupt") from error


def build_point_row(configuration: dict[str, object], row_path: Path,
                    raw_directory: Path, capture: dict[str, object]) -> dict[str, object]:
    """Publish aggregate cache and SLO data with the same sample threshold."""
    return base_point_row(configuration, row_path, raw_directory, {
        **capture,
        "raw_sha256": artifact_hashes(raw_directory),
        "backend_metrics": summarize_reference_backends(raw_directory, capture),
    })


def run_point(options: PointOptions, results_root: Path) -> dict[str, object]:
    """Resume a sound reference point or capture one new finite observation."""
    encoded_requests = requests_jsonl(options)
    trace_summary = verify_prefix_families(
        encoded_requests, load_tokenizer()
    )
    image_id = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", SIMULATOR_IMAGE],
        check=True, capture_output=True, text=True, timeout=30,
    ).stdout.strip()
    packages = reference_packages()
    configuration = reference_configuration(
        options, hashlib.sha256(encoded_requests).hexdigest(), image_id,
        trace_summary, hashlib.sha256(packages).hexdigest(),
    )
    row_path = point_path(results_root, configuration)
    if row_path.exists():
        row = json.loads(row_path.read_text(encoding="utf-8"))
        validate_point(row, row_path)
        return row
    raw_directory = create_raw_directory(row_path, configuration, encoded_requests)
    (raw_directory / "reference-packages.json").write_bytes(packages)
    with run_p2_simulators() as backend_urls:
        capture = asyncio.run(capture_point(backend_urls, options, raw_directory))
    row = build_point_row(configuration, row_path, raw_directory, capture)
    publish_point(row, row_path, validate_point)
    return row


def main() -> None:
    """Run one independently resumable reference-router point."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_load_arguments(parser)
    arguments = parser.parse_args()
    options = PointOptions(
        "round_robin", arguments.concurrency, arguments.repeat,
        arguments.request_count, arguments.output_tokens, arguments.timeout_seconds,
    )
    print_point_summary(run_point(options, arguments.results_dir))


if __name__ == "__main__":
    main()
