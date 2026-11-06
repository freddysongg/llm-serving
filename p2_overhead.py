"""Measure warm localhost TTFT added by the P2 streaming proxy."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import statistics
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from uuid import uuid4

import httpx

from p2_benchmark import (
    MAX_INFLIGHT_GAP, PREFIX_TOKENS, PointOptions, load_tokenizer,
    requests_jsonl, serve_router, token_ids,
)
from p2_router import RouterConfig, create_app
from p2_simulator import (
    MODEL_NAME, MODEL_REVISION, RENDER_IMAGE, SIMULATOR_IMAGE,
    SIMULATOR_LATENCY_FLAGS, run_p2_simulators,
)

PAIR_COUNT = 128
WARMUP_PAIRS = 4
MAX_RUN_SECONDS = 1800
OVERHEAD_TARGET_SECONDS = 0.005


@dataclass(frozen=True)
class PairEnvironment:
    """Shared HTTP state and fixed payload for one paired measurement."""

    client: httpx.AsyncClient
    payload: dict[str, object]
    direct_url: str
    proxy_url: str
    selected_backend: int
    started_monotonic: float


def event_content(event_line: str) -> tuple[bool, bool]:
    """Classify a complete SSE data line as generated content or terminal."""
    if not event_line.startswith("data:"):
        return False, False
    event_payload = event_line.removeprefix("data:").strip()
    if event_payload == "[DONE]":
        return False, True
    event = json.loads(event_payload)
    if not isinstance(event, dict) or not isinstance(event.get("choices"), list):
        raise ValueError("invalid streamed completion event")
    for choice in event["choices"]:
        if not isinstance(choice, dict) or not isinstance(choice.get("delta"), dict):
            raise ValueError("invalid streamed completion choice")
        content = choice["delta"].get("content")
        if isinstance(content, str) and content:
            return True, False
    return False, False


async def stream_ttft(client: httpx.AsyncClient, endpoint: str,
                      payload: dict[str, object], request_id: str,
                      expected_backend: int | None) -> dict[str, object]:
    """Time one full stream while retaining its first generated-token timestamp."""
    observation: dict[str, object] = {
        "request_id": request_id, "status_code": None, "ttft_seconds": None,
        "completed": False, "routed_backend": None, "error": None,
    }
    started = time.perf_counter()
    try:
        async with client.stream(
            "POST", f"{endpoint}/v1/chat/completions", json=payload,
            headers={"x-request-id": request_id},
        ) as response:
            observation["status_code"] = response.status_code
            routed = response.headers.get("x-routed-backend")
            observation["routed_backend"] = routed
            if response.headers.get("x-request-id") not in (None, request_id):
                raise ValueError("response request ID changed")
            if expected_backend is not None and routed != str(expected_backend):
                raise ValueError("proxy selected a different backend")
            if response.status_code != 200:
                raise ValueError(f"HTTP {response.status_code}")
            async for line in response.aiter_lines():
                has_content, is_done = event_content(line)
                if has_content and observation["ttft_seconds"] is None:
                    observation["ttft_seconds"] = time.perf_counter() - started
                if is_done:
                    observation["completed"] = True
                    break
            if observation["ttft_seconds"] is None or not observation["completed"]:
                raise ValueError("stream lacks a generated token or terminal event")
    except (httpx.HTTPError, ValueError, json.JSONDecodeError) as error:
        observation["error"] = f"{type(error).__name__}: {error}"
    return observation


async def observe_pair(environment: PairEnvironment, pair_index: int,
                       is_warmup: bool) -> dict[str, object]:
    """Keep both paths in a pair under the same alternating send order."""
    order = ("direct", "proxy") if pair_index % 2 == 0 else ("proxy", "direct")
    pair: dict[str, object] = {"index": pair_index, "order": list(order)}
    for path in order:
        pair[path] = await stream_ttft(
            environment.client,
            environment.direct_url if path == "direct" else environment.proxy_url,
            environment.payload,
            f"p2-overhead-{'warm' if is_warmup else 'measured'}-"
            f"{pair_index}-{path}-{uuid4().hex}",
            environment.selected_backend if path == "proxy" else None,
        )
    return pair


async def collect_phase(environment: PairEnvironment, count: int,
                        is_warmup: bool) -> tuple[list[dict[str, object]], str | None]:
    """Stop a phase at the first stream failure or the overall deadline."""
    observations = []
    for pair_index in range(count):
        if time.monotonic() - environment.started_monotonic >= MAX_RUN_SECONDS:
            return observations, "measurement deadline exceeded"
        pair = await observe_pair(environment, pair_index, is_warmup)
        observations.append(pair)
        if any(pair[path]["error"] is not None for path in pair["order"]):
            return observations, "a stream failed or ended early"
    return observations, None


async def run_client_pairs(direct_url: str, proxy_url: str,
                           payload: dict[str, object], selected_backend: int,
                           counts: tuple[int, int]) -> dict[str, object]:
    """Run the HTTP client on a different event loop from the proxy server."""
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(connect=5, read=30, write=5, pool=5),
        headers={"accept-encoding": "identity"},
        trust_env=False,
    ) as client:
        environment = PairEnvironment(
            client, payload, direct_url, proxy_url,
            selected_backend, time.monotonic(),
        )
        warmups, run_error = await collect_phase(environment, counts[1], True)
        observations = []
        if run_error is None:
            observations, run_error = await collect_phase(environment, counts[0], False)
    return {
        "selected_backend": selected_backend,
        "warmups": warmups, "pairs": observations, "run_error": run_error,
    }


async def measure_pairs(backend_urls: tuple[str, str],
                        payload: dict[str, object],
                        tokenize_messages: Callable[[list[dict[str, str]]], Sequence[int]],
                        pair_count: int = PAIR_COUNT,
                        warmup_pairs: int = WARMUP_PAIRS) -> dict[str, object]:
    """Alternate direct and proxied calls to the same warm simulator replica."""
    if pair_count < 1 or warmup_pairs < 1:
        raise ValueError("pair and warmup counts must be positive")
    messages = payload["messages"]
    if not isinstance(messages, list):
        raise ValueError("payload lacks chat messages")
    application = create_app(RouterConfig(
        backend_urls, "prefix_affinity", PREFIX_TOKENS, MAX_INFLIGHT_GAP,
    ), tokenize_messages)
    selected_backend = await application.state.router.choose_backend(messages)
    await application.state.router.release_backend(selected_backend)
    async with serve_router(application) as proxy_url:
        return await asyncio.to_thread(
            asyncio.run, run_client_pairs(
                backend_urls[selected_backend], proxy_url, payload,
                selected_backend, (pair_count, warmup_pairs),
            ),
        )


def summarize_measurement(measurement: dict[str, object],
                          expected_pairs: int) -> dict[str, object]:
    """Require every planned stream before judging the added TTFT target."""
    pairs = measurement["pairs"]
    if not isinstance(pairs, list):
        raise ValueError("measurement pairs are missing")
    is_complete = measurement["run_error"] is None and len(pairs) == expected_pairs
    deltas = []
    for pair in pairs:
        if not isinstance(pair, dict):
            raise ValueError("measurement pair is malformed")
        direct = pair["direct"]
        proxy = pair["proxy"]
        if not isinstance(direct, dict) or not isinstance(proxy, dict):
            raise ValueError("measurement observation is malformed")
        if any(observation["error"] is not None or not observation["completed"]
               for observation in (direct, proxy)):
            is_complete = False
            continue
        deltas.append(proxy["ttft_seconds"] - direct["ttft_seconds"])
    if not is_complete or len(deltas) != expected_pairs:
        return {"complete": False, "median_added_ttft_seconds": None,
                "p95_added_ttft_seconds": None, "target_met": False}
    sorted_deltas = sorted(deltas)
    p95_index = max(0, (95 * len(sorted_deltas) + 99) // 100 - 1)
    p95_delta = sorted_deltas[p95_index]
    return {
        "complete": True,
        "median_added_ttft_seconds": statistics.median(deltas),
        "p95_added_ttft_seconds": p95_delta,
        "target_met": p95_delta < OVERHEAD_TARGET_SECONDS,
    }


def fixed_payload() -> dict[str, object]:
    """Use one actual P2 workload prompt with one requested output token."""
    first_request = json.loads(requests_jsonl(PointOptions(
        "prefix_affinity", 1, 0,
    )).splitlines()[0])
    return {
        "model": MODEL_NAME, "messages": first_request["messages"],
        "max_completion_tokens": 1, "stream": True,
    }


def source_hashes() -> dict[str, str]:
    """Bind the recorded observation to the uncommitted local source bytes."""
    source_directory = Path(__file__).resolve().parent
    return {
        name: hashlib.sha256((source_directory / name).read_bytes()).hexdigest()
        for name in ("p2_overhead.py", "p2_benchmark.py", "p2_router.py",
                     "p2_simulator.py")
    }


def save_measurement(results_root: Path, record: dict[str, object]) -> Path:
    """Publish one unique raw result without overwriting prior evidence."""
    results_root.mkdir(parents=True, exist_ok=True)
    result_path = results_root / f"{int(time.time())}-{uuid4().hex}.json"
    temporary = result_path.with_suffix(".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as result_file:
            result_file.write(json.dumps(record, indent=2, sort_keys=True,
                                         allow_nan=False) + "\n")
            result_file.flush()
            os.fsync(result_file.fileno())
        os.link(temporary, result_path)
    finally:
        temporary.unlink(missing_ok=True)
    return result_path


def main() -> None:
    """Run the bounded simulator comparison and print its raw result path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path,
                        default=Path("results/p2-overhead"))
    args = parser.parse_args()
    tokenizer = load_tokenizer()
    payload = fixed_payload()
    input_tokens = token_ids(tokenizer, payload["messages"])
    if len(input_tokens) != 509:
        raise ValueError("overhead prompt is not the fixed 509-token P2 shape")
    payload_sha256 = hashlib.sha256(json.dumps(
        payload, separators=(",", ":"), sort_keys=True,
    ).encode("utf-8")).hexdigest()
    with run_p2_simulators() as backend_urls:
        measurement = asyncio.run(measure_pairs(
            backend_urls, payload, lambda messages: token_ids(tokenizer, messages),
        ))
    record = {
        "configuration": {
            "model": MODEL_NAME, "model_revision": MODEL_REVISION,
            "simulator_image": SIMULATOR_IMAGE, "render_image": RENDER_IMAGE,
            "simulator_flags": list(SIMULATOR_LATENCY_FLAGS),
            "simulator_image_id": subprocess.run(
                ["docker", "image", "inspect", "--format", "{{.Id}}", SIMULATOR_IMAGE],
                check=True, capture_output=True, text=True, timeout=30,
            ).stdout.strip(),
            "httpx_version": metadata.version("httpx"),
            "uvicorn_version": metadata.version("uvicorn"),
            "input_tokens": len(input_tokens), "output_tokens": 1,
            "prefix_token_count": PREFIX_TOKENS,
            "max_inflight_gap": MAX_INFLIGHT_GAP,
            "pair_count": PAIR_COUNT, "warmup_pairs": WARMUP_PAIRS,
            "max_run_seconds": MAX_RUN_SECONDS,
            "payload_sha256": payload_sha256, "backend_urls": list(backend_urls),
            "source_sha256": source_hashes(),
            "ttft_start": "before request send",
            "ttft_end": "first nonempty generated-token SSE event",
            "client_loop": "separate thread from proxy server loop",
            "target_seconds": OVERHEAD_TARGET_SECONDS,
        },
        "measurement": measurement,
        "summary": summarize_measurement(measurement, PAIR_COUNT),
    }
    result_path = save_measurement(args.results_root, record)
    print(result_path.resolve())
    print(json.dumps(record["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
