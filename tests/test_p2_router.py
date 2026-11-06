"""Policy and stream regression checks for the P2 proxy."""

import asyncio
import gzip
import hashlib
import json
import unittest

import httpx
from starlette.requests import ClientDisconnect, Request

from p2_router import RouterConfig, RouterState, create_app


BACKENDS = ("http://backend-0", "http://backend-1")
CHAT = {"model": "Qwen/Qwen3-1.7B", "stream": True,
        "messages": [{"role": "user", "content": "shared prefix question"}]}


class TrackingStream(httpx.AsyncByteStream):
    """Expose whether the proxy consumes and closes an upstream stream."""

    def __init__(self, chunks: tuple[bytes, ...], fail: bool = False):
        self.chunks = chunks
        self.fail = fail
        self.closed = False
        self.consumed = 0

    async def __aiter__(self):
        for chunk in self.chunks:
            self.consumed += 1
            yield chunk
        if self.fail:
            raise httpx.ReadError("upstream dropped stream")

    async def aclose(self) -> None:
        self.closed = True


def chat_request(application, disconnect: asyncio.Event | None = None) -> Request:
    """Create one direct ASGI request for stream lifetime assertions."""
    encoded = json.dumps(CHAT).encode("utf-8")
    scope = {
        "type": "http", "method": "POST", "path": "/v1/chat/completions",
        "headers": [(b"content-type", b"application/json"),
                    (b"x-request-id", b"test-request")],
        "asgi": {"spec_version": "2.4"},
        "app": application,
    }

    has_sent_body = False

    async def receive() -> dict[str, object]:
        nonlocal has_sent_body
        if not has_sent_body:
            has_sent_body = True
            return {"type": "http.request", "body": encoded, "more_body": False}
        await (disconnect or asyncio.Event()).wait()
        return {"type": "http.disconnect"}

    return Request(scope, receive)


class PolicyTests(unittest.IsolatedAsyncioTestCase):
    """Ensure policy decisions remain deterministic under assigned load."""

    async def test_round_robin_and_least_waiting(self) -> None:
        """Count assigned work before another request is selected."""
        round_robin = RouterState(RouterConfig(BACKENDS, "round_robin", 128, 1), None)
        self.assertEqual([await round_robin.choose_backend(CHAT["messages"])
                          for _ in range(4)], [0, 1, 0, 1])
        least_waiting = RouterState(RouterConfig(BACKENDS, "least_waiting", 128, 1), None)
        await least_waiting.update_waiting(0, 2)
        self.assertEqual(await least_waiting.choose_backend(CHAT["messages"]), 1)
        await least_waiting.update_waiting(0, 0)
        self.assertEqual(await least_waiting.choose_backend(CHAT["messages"]), 0)
        self.assertEqual(await least_waiting.choose_backend(CHAT["messages"]), 0)

    async def test_prefix_stability_and_cap_before_waiting_rises(self) -> None:
        """Keep an affinity key stable and redirect a same-prefix burst."""
        def tokenize(messages: list[dict[str, str]]) -> tuple[int, ...]:
            return tuple(ord(character) for character in messages[0]["content"])

        config = RouterConfig(BACKENDS, "prefix_affinity", 6, 1)
        first = RouterState(config, tokenize)
        second = RouterState(config, tokenize)
        chosen = await first.choose_backend(CHAT["messages"])
        self.assertEqual(chosen, await second.choose_backend(CHAT["messages"]))
        await first.release_backend(chosen)
        self.assertEqual(chosen, await first.choose_backend([
            {"role": "user", "content": "shared other suffix"}
        ]))
        burst = RouterState(config, tokenize)
        assigned = [await burst.choose_backend(CHAT["messages"]) for _ in range(8)]
        self.assertEqual(sorted((assigned.count(0), assigned.count(1))), [4, 4])
        self.assertEqual(burst.waiting, [0, 0])

    async def test_invalid_policy_inputs(self) -> None:
        """Reject malformed policy configuration and token IDs."""
        with self.assertRaises(ValueError):
            RouterConfig((BACKENDS[0], BACKENDS[0]), "round_robin", 128, 1)
        with self.assertRaises(ValueError):
            RouterConfig((BACKENDS[0], BACKENDS[0] + "/"), "round_robin", 128, 1)
        with self.assertRaises(ValueError):
            RouterConfig((BACKENDS[0], BACKENDS[0] + ":80"), "round_robin", 128, 1)
        with self.assertRaises(ValueError):
            RouterConfig(("http://backend-0/?query=1", BACKENDS[1]),
                         "round_robin", 128, 1)
        with self.assertRaises(ValueError):
            RouterConfig(BACKENDS, "round_robin", True, 1)
        with self.assertRaises(ValueError):
            RouterState(RouterConfig(BACKENDS, "prefix_affinity", 128, 1), None)
        state = RouterState(RouterConfig(BACKENDS, "prefix_affinity", 128, 1),
                            lambda _messages: [True])
        with self.assertRaises(ValueError):
            await state.choose_backend(CHAT["messages"])


class ProxyTests(unittest.IsolatedAsyncioTestCase):
    """Check response fidelity and upstream lifetime through the actual route."""

    async def test_stream_bytes_headers_and_decision_link(self) -> None:
        """Return the backend SSE bytes and join the decision by request ID."""
        stream = TrackingStream((b"data: one\n\n", b"data: [DONE]\n\n"))
        seen = []
        requests = []

        def backend(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, headers={"content-type": "text/event-stream",
                                                "x-backend-id": "replica-0"}, stream=stream)

        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(backend))
        application = create_app(RouterConfig(BACKENDS, "round_robin", 128, 1),
                                 backend_client=backend_client, record_decision=seen.append)
        async with application.router.lifespan_context(application):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application),
                                         base_url="http://proxy") as client:
                response = await client.post("/v1/chat/completions", json=CHAT,
                                             headers={"x-request-id": "test-request"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"data: one\n\ndata: [DONE]\n\n")
        self.assertEqual(response.headers["x-request-id"], "test-request")
        self.assertEqual(response.headers["x-routed-backend"], "0")
        self.assertEqual(response.headers["x-backend-id"], "replica-0")
        self.assertEqual(requests[0].headers["x-request-id"], "test-request")
        self.assertEqual(requests[0].url.host, "backend-0")
        self.assertTrue(stream.closed)
        self.assertEqual(seen[0]["outcome"], "completed")
        self.assertEqual(seen[0]["request_id"], response.headers["x-request-id"])

    async def test_decision_signature_matches_request_content(self) -> None:
        """Join identical raw requests and distinguish changed prompts or limits."""
        original = {**CHAT, "max_completion_tokens": 32}
        changed_message = {**original, "messages": [
            {"role": "user", "content": "shared prefix other question"}
        ]}
        changed_limit = {**original, "max_completion_tokens": 64}
        seen = []
        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda _request: httpx.Response(200, stream=TrackingStream((
                b"data: [DONE]\n\n",
            )))
        ))
        application = create_app(RouterConfig(BACKENDS, "round_robin", 128, 1),
                                 backend_client=backend_client, record_decision=seen.append)
        async with application.router.lifespan_context(application):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application),
                                         base_url="http://proxy") as client:
                for payload in (original, original, changed_message, changed_limit):
                    response = await client.post("/v1/chat/completions", json=payload)
                    self.assertEqual(response.status_code, 200)
        signatures = [record["request_signature_sha256"] for record in seen]
        expected = hashlib.sha256(json.dumps(
            [original["messages"], original["max_completion_tokens"]],
            sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest()
        self.assertEqual(signatures[0], expected)
        self.assertEqual(signatures[0], signatures[1])
        self.assertNotEqual(signatures[0], signatures[2])
        self.assertNotEqual(signatures[0], signatures[3])
        self.assertNotIn("shared prefix question", json.dumps(seen))

    async def test_split_done_marker_qualifies_complete_stream(self) -> None:
        """Recognize a terminal SSE event across arbitrary byte chunks."""
        stream = TrackingStream((b"data: token\n\n", b"data: [DO", b"NE]\r", b"\n\r\n"))
        seen = []
        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda _request: httpx.Response(200, stream=stream,
                                            headers={"content-type": "text/event-stream"})
        ))
        application = create_app(RouterConfig(BACKENDS, "round_robin", 128, 1),
                                 backend_client=backend_client, record_decision=seen.append)
        async with application.router.lifespan_context(application):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application),
                                         base_url="http://proxy") as client:
                response = await client.post("/v1/chat/completions", json=CHAT)
        self.assertEqual(response.content, b"data: token\n\ndata: [DONE]\r\n\r\n")
        self.assertEqual(seen[0]["outcome"], "completed")

    async def test_truncated_stream_is_not_recorded_complete(self) -> None:
        """Keep a partial HTTP 200 response distinct from a completed generation."""
        stream = TrackingStream((b"data: token\n\n",))
        seen = []
        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda _request: httpx.Response(200, stream=stream,
                                            headers={"content-type": "text/event-stream"})
        ))
        application = create_app(RouterConfig(BACKENDS, "round_robin", 128, 1),
                                 backend_client=backend_client, record_decision=seen.append)
        async with application.router.lifespan_context(application):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application),
                                         base_url="http://proxy") as client:
                response = await client.post("/v1/chat/completions", json=CHAT)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"data: token\n\n")
        self.assertEqual(seen[0]["outcome"], "incomplete")
        self.assertEqual(application.state.router.inflight, [0, 0])

    async def test_backend_error_body_and_status_survive(self) -> None:
        """Relay an overload response without turning it into a proxy success."""
        seen = []
        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda _request: httpx.Response(429, content=b'{"error":"busy"}',
                                            headers={"content-type": "application/json"})
        ))
        application = create_app(RouterConfig(BACKENDS, "round_robin", 128, 1),
                                 backend_client=backend_client, record_decision=seen.append)
        async with application.router.lifespan_context(application):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application),
                                         base_url="http://proxy") as client:
                response = await client.post("/v1/chat/completions", json=CHAT)
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.content, b'{"error":"busy"}')
        self.assertEqual(seen[0]["outcome"], "backend_error")
        self.assertRegex(seen[0]["request_signature_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(application.state.router.inflight, [0, 0])

    async def test_compressed_backend_error_keeps_wire_bytes(self) -> None:
        """Preserve the gzip body that matches the forwarded encoding header."""
        plain = b'{"error":"busy"}'
        compressed = gzip.compress(plain)
        stream = TrackingStream((compressed,))
        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda _request: httpx.Response(429, stream=stream,
                                            headers={"content-encoding": "gzip"})
        ))
        application = create_app(RouterConfig(BACKENDS, "round_robin", 128, 1),
                                 backend_client=backend_client)
        async with application.router.lifespan_context(application):
            route = next(route for route in application.routes
                         if getattr(route, "path", None) == "/v1/chat/completions")
            response = await route.endpoint(chat_request(application))
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers["content-encoding"], "gzip")
        self.assertEqual(response.body, compressed)
        self.assertEqual(application.state.router.inflight, [0, 0])

    async def test_disconnect_during_backend_error_body_releases_load(self) -> None:
        """Stop reading a stalled backend error once its client disconnects."""
        read_started = asyncio.Event()
        read_cancelled = asyncio.Event()
        downstream_disconnect = asyncio.Event()
        seen = []

        class BlockingErrorStream(httpx.AsyncByteStream):
            """Hold a backend error body open until its read is cancelled."""

            def __init__(self) -> None:
                self.closed = False

            async def __aiter__(self):
                read_started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    read_cancelled.set()
                    raise
                yield b"unused"

            async def aclose(self) -> None:
                self.closed = True

        stream = BlockingErrorStream()
        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda _request: httpx.Response(429, stream=stream)
        ))
        application = create_app(RouterConfig(BACKENDS, "round_robin", 128, 1),
                                 backend_client=backend_client, record_decision=seen.append)
        async with application.router.lifespan_context(application):
            route = next(route for route in application.routes
                         if getattr(route, "path", None) == "/v1/chat/completions")
            task = asyncio.create_task(route.endpoint(
                chat_request(application, downstream_disconnect)
            ))
            await asyncio.wait_for(read_started.wait(), 1)
            downstream_disconnect.set()
            with self.assertRaises(ClientDisconnect):
                await asyncio.wait_for(task, 1)
        self.assertTrue(read_cancelled.is_set())
        self.assertTrue(stream.closed)
        self.assertEqual(application.state.router.inflight, [0, 0])
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["outcome"], "cancelled")
        self.assertRegex(seen[0]["request_signature_sha256"], r"^[0-9a-f]{64}$")

    async def test_stream_cancel_closes_upstream_and_releases_load(self) -> None:
        """Stop consuming upstream when the downstream disconnects midstream."""
        stream = TrackingStream((b"data: first\n\n", b"data: second\n\n"))
        seen = []
        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda _request: httpx.Response(200, stream=stream,
                                            headers={"content-type": "text/event-stream"})
        ))
        application = create_app(RouterConfig(BACKENDS, "round_robin", 128, 1),
                                 backend_client=backend_client, record_decision=seen.append)
        async with application.router.lifespan_context(application):
            route = next(route for route in application.routes
                         if getattr(route, "path", None) == "/v1/chat/completions")
            request = chat_request(application)
            response = await route.endpoint(request)

            async def send(message: dict[str, object]) -> None:
                if message["type"] == "http.response.body":
                    self.assertEqual(message["body"], b"data: first\n\n")
                    raise OSError("downstream disconnected")

            with self.assertRaises(ClientDisconnect):
                await response(request.scope, request.receive, send)
            self.assertEqual(stream.consumed, 1)
        self.assertTrue(stream.closed)
        self.assertEqual(stream.consumed, 1)
        self.assertEqual(application.state.router.inflight, [0, 0])
        self.assertEqual(seen[0]["outcome"], "cancelled")

    async def test_disconnect_after_done_send_records_completion(self) -> None:
        """Keep completion after the client receives the terminal SSE event."""
        stream = TrackingStream((b"data: first\n\n", b"data: [DONE]\n\n",
                                 b": trailing heartbeat\n\n"))
        seen = []
        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda _request: httpx.Response(200, stream=stream)
        ))
        application = create_app(RouterConfig(BACKENDS, "round_robin", 128, 1),
                                 backend_client=backend_client, record_decision=seen.append)
        async with application.router.lifespan_context(application):
            route = next(route for route in application.routes
                         if getattr(route, "path", None) == "/v1/chat/completions")
            request = chat_request(application)
            response = await route.endpoint(request)
            sent = []

            async def send(message: dict[str, object]) -> None:
                if message["type"] == "http.response.body":
                    if message["body"] == b": trailing heartbeat\n\n":
                        raise OSError("downstream closed after terminal event")
                    sent.append(message["body"])

            with self.assertRaises(ClientDisconnect):
                await response(request.scope, request.receive, send)
        self.assertEqual(sent, [b"data: first\n\n", b"data: [DONE]\n\n"])
        self.assertTrue(stream.closed)
        self.assertEqual(application.state.router.inflight, [0, 0])
        self.assertEqual(seen[0]["outcome"], "completed")

    async def test_failed_done_send_stays_cancelled(self) -> None:
        """Do not count a terminal event that never reached the client."""
        stream = TrackingStream((b"data: first\n\n", b"data: [DONE]\n\n"))
        seen = []
        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda _request: httpx.Response(200, stream=stream)
        ))
        application = create_app(RouterConfig(BACKENDS, "round_robin", 128, 1),
                                 backend_client=backend_client, record_decision=seen.append)
        async with application.router.lifespan_context(application):
            route = next(route for route in application.routes
                         if getattr(route, "path", None) == "/v1/chat/completions")
            request = chat_request(application)
            response = await route.endpoint(request)

            async def send(message: dict[str, object]) -> None:
                if (message["type"] == "http.response.body"
                        and message["body"] == b"data: [DONE]\n\n"):
                    raise OSError("downstream closed before terminal event")

            with self.assertRaises(ClientDisconnect):
                await response(request.scope, request.receive, send)
        self.assertTrue(stream.closed)
        self.assertEqual(application.state.router.inflight, [0, 0])
        self.assertEqual(seen[0]["outcome"], "cancelled")

    async def test_stream_failure_closes_upstream_and_reports_error(self) -> None:
        """A broken SSE stream releases its backend assignment."""
        stream = TrackingStream((b"data: first\n\n",), fail=True)
        seen = []
        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda _request: httpx.Response(200, stream=stream)
        ))
        application = create_app(RouterConfig(BACKENDS, "round_robin", 128, 1),
                                 backend_client=backend_client, record_decision=seen.append)
        async with application.router.lifespan_context(application):
            route = next(route for route in application.routes
                         if getattr(route, "path", None) == "/v1/chat/completions")
            request = chat_request(application)
            response = await route.endpoint(request)
            chunks = []

            async def send(message: dict[str, object]) -> None:
                if message["type"] == "http.response.body":
                    chunks.append(message["body"])

            with self.assertRaises(httpx.ReadError):
                await response(request.scope, request.receive, send)
        self.assertEqual(chunks, [b"data: first\n\n"])
        self.assertTrue(stream.closed)
        self.assertEqual(application.state.router.inflight, [0, 0])
        self.assertEqual(seen[0]["outcome"], "stream_error")

    async def test_disconnect_before_iterator_starts_closes_upstream(self) -> None:
        """Close the upstream if sending headers fails before a body read."""
        stream = TrackingStream((b"data: first\n\n",))
        seen = []
        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda _request: httpx.Response(200, stream=stream)
        ))
        application = create_app(RouterConfig(BACKENDS, "round_robin", 128, 1),
                                 backend_client=backend_client, record_decision=seen.append)
        async with application.router.lifespan_context(application):
            route = next(route for route in application.routes
                         if getattr(route, "path", None) == "/v1/chat/completions")
            request = chat_request(application)
            response = await route.endpoint(request)

            async def send(_message: dict[str, object]) -> None:
                raise OSError("downstream disconnected")

            with self.assertRaises(ClientDisconnect):
                await response(request.scope, request.receive, send)
        self.assertTrue(stream.closed)
        self.assertEqual(stream.consumed, 0)
        self.assertEqual(application.state.router.inflight, [0, 0])
        self.assertEqual(seen[0]["outcome"], "cancelled")

    async def test_invalid_body_never_reaches_backend(self) -> None:
        """Reject a non-streaming request at the proxy boundary."""
        calls = []
        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: calls.append(request) or httpx.Response(200)
        ))
        application = create_app(RouterConfig(BACKENDS, "round_robin", 128, 1),
                                 backend_client=backend_client)
        async with application.router.lifespan_context(application):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application),
                                         base_url="http://proxy") as client:
                response = await client.post("/v1/chat/completions", json={"stream": False})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(calls, [])

    async def test_invalid_json_preserves_request_id(self) -> None:
        """Echo the caller's correlation ID on a malformed JSON response."""
        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda _request: self.fail("invalid JSON reached backend")
        ))
        application = create_app(RouterConfig(BACKENDS, "round_robin", 128, 1),
                                 backend_client=backend_client)
        async with application.router.lifespan_context(application):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application),
                                         base_url="http://proxy") as client:
                response = await client.post("/v1/chat/completions", content=b"{broken",
                                             headers={"x-request-id": "malformed-123"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.headers["x-request-id"], "malformed-123")

    async def test_connection_failure_records_and_releases(self) -> None:
        """A failed backend connection returns a linked 502 response."""
        seen = []

        def backend(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("backend down", request=request)

        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(backend))
        application = create_app(RouterConfig(BACKENDS, "round_robin", 128, 1),
                                 backend_client=backend_client, record_decision=seen.append)
        async with application.router.lifespan_context(application):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application),
                                         base_url="http://proxy") as client:
                response = await client.post("/v1/chat/completions", json=CHAT)
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.headers["x-request-id"], seen[0]["request_id"])
        self.assertEqual(seen[0]["outcome"], "transport_error")
        self.assertEqual(application.state.router.inflight, [0, 0])

    async def test_cancel_before_headers_records_and_releases(self) -> None:
        """Cancel an in-flight backend send without retaining assigned load."""
        started = asyncio.Event()

        async def backend(_request: httpx.Request) -> httpx.Response:
            started.set()
            await asyncio.Event().wait()
            return httpx.Response(200)

        seen = []
        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(backend))
        application = create_app(RouterConfig(BACKENDS, "round_robin", 128, 1),
                                 backend_client=backend_client, record_decision=seen.append)
        async with application.router.lifespan_context(application):
            route = next(route for route in application.routes
                         if getattr(route, "path", None) == "/v1/chat/completions")
            task = asyncio.create_task(route.endpoint(chat_request(application)))
            await asyncio.wait_for(started.wait(), 1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(seen[0]["outcome"], "cancelled")
        self.assertEqual(application.state.router.inflight, [0, 0])

    async def test_disconnect_before_headers_cancels_backend_send(self) -> None:
        """A downstream disconnect interrupts a backend stalled before headers."""
        backend_started = asyncio.Event()
        backend_cancelled = asyncio.Event()
        downstream_disconnect = asyncio.Event()
        seen = []

        async def backend(_request: httpx.Request) -> httpx.Response:
            backend_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                backend_cancelled.set()
                raise
            return httpx.Response(200)

        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(backend))
        application = create_app(RouterConfig(BACKENDS, "round_robin", 128, 1),
                                 backend_client=backend_client, record_decision=seen.append)
        encoded = json.dumps(CHAT).encode("utf-8")
        has_sent_body = False
        scope = {
            "type": "http", "method": "POST", "path": "/v1/chat/completions",
            "query_string": b"", "http_version": "1.1", "scheme": "http",
            "server": ("proxy", 80), "client": ("local", 12345),
            "headers": [(b"content-type", b"application/json"),
                        (b"x-request-id", b"disconnect-123")],
            "asgi": {"spec_version": "2.4"},
        }

        async def receive() -> dict[str, object]:
            nonlocal has_sent_body
            if not has_sent_body:
                has_sent_body = True
                return {"type": "http.request", "body": encoded, "more_body": False}
            await downstream_disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(_message: dict[str, object]) -> None:
            pass

        async with application.router.lifespan_context(application):
            task = asyncio.create_task(application(scope, receive, send))
            await asyncio.wait_for(backend_started.wait(), 1)
            downstream_disconnect.set()
            with self.assertRaises(ClientDisconnect):
                await asyncio.wait_for(task, 1)
        self.assertTrue(backend_cancelled.is_set())
        self.assertEqual(application.state.router.inflight, [0, 0])
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["request_id"], "disconnect-123")
        self.assertEqual(seen[0]["outcome"], "cancelled")


if __name__ == "__main__":
    unittest.main()
