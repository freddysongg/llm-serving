"""Local socket checks for P2 proxy TTFT evidence."""

from __future__ import annotations

import asyncio
import json
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from p2_benchmark import serve_router
from p2_overhead import (
    event_content, measure_pairs, save_measurement, summarize_measurement,
)
from p2_simulator import MODEL_NAME


def fake_backend(is_complete: bool = True) -> FastAPI:
    """Return a deterministic streamed backend with request-ID echoing."""
    application = FastAPI()

    @application.post("/v1/chat/completions")
    async def completion(request: Request) -> StreamingResponse:
        if request.headers.get("accept-encoding") != "identity":
            raise HTTPException(status_code=400, detail="encoding differs from proxy path")

        async def chunks() -> AsyncIterator[bytes]:
            yield b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
            if is_complete:
                yield b"data: [DONE]\n\n"

        return StreamingResponse(chunks(), media_type="text/event-stream",
                                 headers={"x-request-id": request.headers["x-request-id"]})

    return application


@asynccontextmanager
async def two_backends(is_complete: bool = True) -> AsyncIterator[tuple[str, str]]:
    """Bind two independent loopback backends for routing measurements."""
    async with serve_router(fake_backend(is_complete)) as first_url:
        async with serve_router(fake_backend(is_complete)) as second_url:
            yield first_url, second_url


class P2OverheadTests(unittest.TestCase):
    """Check timing evidence across real sockets and malformed streams."""

    def setUp(self) -> None:
        self.payload = {
            "model": MODEL_NAME, "messages": [{"role": "user", "content": "hello"}],
            "max_completion_tokens": 1, "stream": True,
        }

    def test_event_content_requires_generated_text_and_done(self) -> None:
        """A role-only chunk cannot be mistaken for the first generated token."""
        self.assertEqual(event_content(
            'data: {"choices":[{"delta":{"role":"assistant"}}]}'
        ), (False, False))
        self.assertEqual(event_content(
            'data: {"choices":[{"delta":{"content":"x"}}]}'
        ), (True, False))
        self.assertEqual(event_content("data: [DONE]"), (False, True))

    def test_measured_pairs_keep_backend_and_complete_streams(self) -> None:
        """Measure through real local sockets and publish distinct evidence."""
        async def run() -> dict[str, object]:
            async with two_backends() as backend_urls:
                return await measure_pairs(
                    backend_urls, self.payload, lambda _messages: list(range(128)),
                    pair_count=4, warmup_pairs=2,
                )

        measurement = asyncio.run(run())
        self.assertIsNone(measurement["run_error"])
        self.assertEqual(len(measurement["pairs"]), 4)
        self.assertEqual([pair["order"] for pair in measurement["pairs"]], [
            ["direct", "proxy"], ["proxy", "direct"],
            ["direct", "proxy"], ["proxy", "direct"],
        ])
        self.assertTrue(all(pair["proxy"]["routed_backend"] == str(
            measurement["selected_backend"]
        ) for pair in measurement["pairs"]))
        self.assertTrue(summarize_measurement(measurement, 4)["complete"])
        with TemporaryDirectory() as temporary:
            result_directory = Path(temporary)
            result_path = save_measurement(result_directory, measurement)
            self.assertEqual(json.loads(result_path.read_text(encoding="utf-8")),
                             measurement)
            self.assertNotEqual(save_measurement(result_directory, measurement),
                                result_path)

    def test_incomplete_stream_prevents_overhead_pass(self) -> None:
        """Missing terminal SSE evidence fails the measurement, even with a token."""
        async def run() -> dict[str, object]:
            async with two_backends(is_complete=False) as backend_urls:
                return await measure_pairs(
                    backend_urls, self.payload, lambda _messages: list(range(128)),
                    pair_count=2, warmup_pairs=1,
                )

        measurement = asyncio.run(run())
        self.assertEqual(measurement["run_error"], "a stream failed or ended early")
        self.assertEqual(summarize_measurement(measurement, 2), {
            "complete": False, "median_added_ttft_seconds": None,
            "p95_added_ttft_seconds": None, "target_met": False,
        })
