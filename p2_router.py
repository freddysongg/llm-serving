"""Stream chat completions through one of two fixed backends."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.requests import ClientDisconnect
from starlette.types import Message, Receive, Scope, Send

Policy = Literal["round_robin", "least_waiting", "prefix_affinity"]
DecisionSink = Callable[[dict[str, str | int | float | None]], None]
MessageTokenizer = Callable[[list[dict[str, str]]], Sequence[int]]
HOP_HEADERS = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "transfer-encoding", "upgrade", "host", "content-length",
})


@dataclass(frozen=True)
class RouterConfig:
    """The immutable routing choices that identify one P2 experiment."""

    backend_urls: tuple[str, str]
    policy: Policy
    prefix_token_count: int
    max_inflight_gap: int

    def __post_init__(self) -> None:
        parsed_urls = tuple(urlsplit(url) for url in self.backend_urls)
        if any(
            parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.path not in {"", "/"} or parsed.query or parsed.fragment
            for parsed in parsed_urls
        ) or len({
            (parsed.scheme, parsed.hostname,
             parsed.port or (443 if parsed.scheme == "https" else 80))
            for parsed in parsed_urls
        }) != 2:
            raise ValueError("backends must be two distinct HTTP origins")
        if self.policy not in ("round_robin", "least_waiting", "prefix_affinity"):
            raise ValueError("unknown routing policy")
        if any(isinstance(count, bool) or not isinstance(count, int) or count < 1
               for count in (self.prefix_token_count, self.max_inflight_gap)):
            raise ValueError("prefix token count and in-flight gap must be positive")


class RouterState:
    """Serialize decisions so concurrent arrivals see assigned work."""

    def __init__(self, config: RouterConfig, tokenize_messages: MessageTokenizer | None):
        if config.policy == "prefix_affinity" and tokenize_messages is None:
            raise ValueError("prefix affinity requires a tokenizer")
        self.config = config
        self.tokenize_messages = tokenize_messages
        self.inflight = [0, 0]
        self.waiting = [0, 0]
        self.next_backend = 0
        self.lock = asyncio.Lock()

    async def update_waiting(self, backend_index: int, waiting_count: int) -> None:
        """Accept a background metrics scrape without racing a selection."""
        if backend_index not in (0, 1) or waiting_count < 0:
            raise ValueError("invalid backend waiting count")
        async with self.lock:
            self.waiting[backend_index] = waiting_count

    async def choose_backend(self, messages: list[dict[str, str]]) -> int:
        """Assign and count one request before the next arrival chooses."""
        prefix_hash = None
        if self.config.policy == "prefix_affinity":
            token_ids = self.tokenize_messages(messages)
            if not token_ids or any(isinstance(token_id, bool) or not isinstance(token_id, int)
                                    or token_id < 0 for token_id in token_ids):
                raise ValueError("tokenizer returned invalid token IDs")
            encoded = json.dumps(list(token_ids[:self.config.prefix_token_count]),
                                 separators=(",", ":")).encode("ascii")
            prefix_hash = hashlib.sha256(encoded).digest()[0] % 2
        async with self.lock:
            if self.config.policy == "round_robin":
                chosen = self.next_backend
                self.next_backend = 1 - chosen
            elif self.config.policy == "least_waiting":
                chosen = min(range(2), key=lambda index: (
                    self.waiting[index], self.inflight[index], index
                ))
            else:
                chosen = prefix_hash
                other = 1 - chosen
                if (max(self.waiting[chosen], self.inflight[chosen])
                        - max(self.waiting[other], self.inflight[other])
                        >= self.config.max_inflight_gap):
                    chosen = other
            self.inflight[chosen] += 1
            return chosen

    async def release_backend(self, backend_index: int) -> None:
        """Remove a finished or abandoned assignment."""
        async with self.lock:
            if self.inflight[backend_index] < 1:
                raise ValueError("backend has no assigned request")
            self.inflight[backend_index] -= 1


class ClosingStreamingResponse(StreamingResponse):
    """Release an upstream even if downstream disconnects before iteration."""

    def __init__(self, upstream: httpx.Response, status_code: int,
                 headers: dict[str, str], cleanup: Callable[[], Awaitable[None]]):
        self.upstream = upstream
        super().__init__(self.chunks(), status_code=status_code, headers=headers)
        self.cleanup = cleanup
        self.outcome = "cancelled"
        self.has_done = False

    async def chunks(self) -> AsyncIterator[bytes]:
        """Track the terminal SSE event without changing forwarded bytes."""
        pending = b""
        event_data: list[bytes] = []
        async for chunk in self.upstream.aiter_raw():
            pending += chunk
            while b"\n" in pending:
                line, pending = pending.split(b"\n", maxsplit=1)
                line = line.removesuffix(b"\r")
                if line.startswith(b"data:"):
                    event_data.append(line[5:].lstrip(b" "))
                elif not line and event_data:
                    if event_data == [b"[DONE]"]:
                        self.has_done = True
                    event_data = []
            yield chunk
        self.outcome = "completed" if self.has_done else "incomplete"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def confirmed_send(message: Message) -> None:
            await send(message)
            if (message["type"] == "http.response.body" and message.get("body")
                    and self.has_done):
                self.outcome = "completed"

        try:
            await super().__call__(scope, receive, confirmed_send)
        except (asyncio.CancelledError, ClientDisconnect):
            raise
        except Exception:  # pylint: disable=broad-exception-caught
            self.outcome = "stream_error"
            raise
        finally:
            await self.cleanup()


def request_headers(request: Request, request_id: str) -> dict[str, str]:
    """Forward end-to-end headers to the fixed backend."""
    headers = {
        name: header for name, header in request.headers.items()
        if name.lower() not in HOP_HEADERS and name.lower() != "x-request-id"
    }
    headers["x-request-id"] = request_id
    headers["accept-encoding"] = "identity"
    return headers


def response_headers(upstream: httpx.Response, request_id: str,
                     backend_index: int) -> dict[str, str]:
    """Keep backend headers while exposing the selected replica."""
    headers = {
        name: header for name, header in upstream.headers.items()
        if name.lower() not in HOP_HEADERS and name.lower() != "x-request-id"
    }
    headers["x-request-id"] = request_id
    headers["x-routed-backend"] = str(backend_index)
    return headers


def is_streamed_text_chat(payload: object) -> bool:
    """Limit this experiment proxy to its measured request shape."""
    if not isinstance(payload, dict):
        return False
    messages = payload.get("messages")
    return (
        isinstance(payload.get("model"), str) and bool(payload["model"])
        and payload.get("stream") is True
        and isinstance(messages, list) and bool(messages)
        and all(isinstance(message, dict)
                and isinstance(message.get("role"), str)
                and isinstance(message.get("content"), str)
                for message in messages)
    )


async def wait_for_disconnect(request: Request) -> None:
    """Watch the request channel after its complete body has been consumed."""
    while (await request.receive())["type"] != "http.disconnect":
        continue


async def send_until_disconnect(request: Request,
                                backend_request: httpx.Request) -> httpx.Response:
    """Cancel a pending backend send when the downstream closes first."""

    send_task = asyncio.create_task(request.app.state.backend_client.send(
        backend_request, stream=True
    ))
    disconnect_task = asyncio.create_task(wait_for_disconnect(request))
    has_returned = False
    try:
        done, _pending = await asyncio.wait(
            (send_task, disconnect_task), return_when=asyncio.FIRST_COMPLETED
        )
        if disconnect_task in done:
            disconnect_task.result()
            raise ClientDisconnect()
        upstream = await send_task
        has_returned = True
        return upstream
    finally:
        disconnect_task.cancel()
        if not send_task.done():
            send_task.cancel()
        await asyncio.gather(send_task, disconnect_task, return_exceptions=True)
        if (not has_returned and not send_task.cancelled()
                and send_task.exception() is None):
            await send_task.result().aclose()


async def read_error_until_disconnect(request: Request,
                                      upstream: httpx.Response) -> bytes:
    """Keep encoded error bytes and stop reading after downstream closes."""
    async def read_raw() -> bytes:
        return b"".join([chunk async for chunk in upstream.aiter_raw()])

    read_task = asyncio.create_task(read_raw())
    disconnect_task = asyncio.create_task(wait_for_disconnect(request))
    try:
        done, _pending = await asyncio.wait(
            (read_task, disconnect_task), return_when=asyncio.FIRST_COMPLETED
        )
        if disconnect_task in done:
            disconnect_task.result()
            raise ClientDisconnect()
        return await read_task
    finally:
        disconnect_task.cancel()
        if not read_task.done():
            read_task.cancel()
        await asyncio.gather(read_task, disconnect_task, return_exceptions=True)


def create_app(
    config: RouterConfig,
    tokenize_messages: MessageTokenizer | None = None,
    backend_client: httpx.AsyncClient | None = None,
    record_decision: DecisionSink | None = None,
) -> FastAPI:
    """Create a localhost-oriented experiment proxy with injectable I/O."""
    router = RouterState(config, tokenize_messages)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.backend_client = backend_client or httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5, read=None, write=5, pool=5)
        )
        try:
            yield
        finally:
            await application.state.backend_client.aclose()

    application = FastAPI(lifespan=lifespan)
    application.state.router = router

    @application.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        request_id = request.headers.get("x-request-id") or uuid4().hex
        try:
            payload = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            return JSONResponse({"error": "invalid JSON body"}, status_code=400,
                                headers={"x-request-id": request_id})
        if not is_streamed_text_chat(payload):
            return JSONResponse({"error": "expected a streamed text chat request"},
                                status_code=400, headers={"x-request-id": request_id})
        request_signature = hashlib.sha256(json.dumps(
            [payload["messages"], payload.get("max_completion_tokens")],
            sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest()
        started_unix = time.time()
        started = time.monotonic()
        backend_index = await router.choose_backend(payload["messages"])

        def record(outcome: str, status_code: int | None) -> None:
            if record_decision is not None:
                record_decision({
                    "request_id": request_id,
                    "request_signature_sha256": request_signature,
                    "policy": config.policy,
                    "backend_index": backend_index,
                    "outcome": outcome,
                    "status_code": status_code,
                    "request_started_unix": started_unix,
                    "elapsed_seconds": time.monotonic() - started,
                })

        upstream = None
        try:
            backend_request = request.app.state.backend_client.build_request(
                "POST", f"{config.backend_urls[backend_index].rstrip('/')}"
                "/v1/chat/completions", content=await request.body(),
                headers=request_headers(request, request_id),
            )
            upstream = await send_until_disconnect(request, backend_request)
            headers = response_headers(upstream, request_id, backend_index)
            if upstream.status_code >= 400:
                if upstream.is_stream_consumed:
                    body = upstream.content
                    headers.pop("content-encoding", None)
                else:
                    body = await read_error_until_disconnect(request, upstream)
                record("backend_error", upstream.status_code)
                return Response(body, status_code=upstream.status_code, headers=headers)
            status_code = upstream.status_code

            async def cleanup() -> None:
                await upstream.aclose()
                await router.release_backend(backend_index)
                record(response.outcome, status_code)

            response = ClosingStreamingResponse(upstream, status_code, headers, cleanup)
            return response
        except (asyncio.CancelledError, ClientDisconnect):
            record("cancelled", None)
            raise
        except httpx.RequestError:
            record("transport_error", None)
            return JSONResponse({"error": "backend unavailable"}, status_code=502,
                                headers={"x-request-id": request_id,
                                         "x-routed-backend": str(backend_index)})
        finally:
            if upstream is None or upstream.status_code >= 400:
                if upstream is not None:
                    await upstream.aclose()
                await router.release_backend(backend_index)

    return application
