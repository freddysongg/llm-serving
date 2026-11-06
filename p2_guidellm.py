"""Run pinned GuideLLM after draining final buffered request updates."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from importlib import metadata

from guidellm.__main__ import cli
from guidellm.scheduler.schemas import SchedulerState
from guidellm.scheduler.worker_group import WorkerProcessGroup
from guidellm.schemas import RequestInfo

GUIDELLM_VERSION = "0.8.1"
FINAL_UPDATE_WAIT_SECONDS = 5.0
TERMINAL_STATUSES = frozenset({"completed", "errored", "cancelled"})

RequestUpdate = tuple[object | None, object, RequestInfo, SchedulerState]
ReceiveUpdate = Callable[[float], Awaitable[RequestUpdate]]


async def finish_request_updates(
    original_updates: AsyncIterator[RequestUpdate],
    receive_update: ReceiveUpdate,
    timeout_seconds: float = FINAL_UPDATE_WAIT_SECONDS,
) -> AsyncIterator[RequestUpdate]:
    """Yield a terminal response buffered after GuideLLM signals shutdown."""
    created_requests = 0
    terminal_request_ids: set[str] = set()

    async for update in original_updates:
        _, _, request_info, scheduler_state = update
        created_requests = max(created_requests, scheduler_state.created_requests)
        if request_info.status in TERMINAL_STATUSES:
            terminal_request_ids.add(request_info.request_id)
        yield update

    deadline = asyncio.get_running_loop().time() + timeout_seconds
    while len(terminal_request_ids) < created_requests:
        remaining_seconds = deadline - asyncio.get_running_loop().time()
        if remaining_seconds <= 0:
            raise RuntimeError("GuideLLM omitted a final request update")
        try:
            update = await receive_update(remaining_seconds)
        except asyncio.TimeoutError as error:
            raise RuntimeError("GuideLLM omitted a final request update") from error
        _, _, request_info, scheduler_state = update
        created_requests = max(created_requests, scheduler_state.created_requests)
        if request_info.status in TERMINAL_STATUSES:
            terminal_request_ids.add(request_info.request_id)
        yield update


def main() -> None:
    """Run the standard CLI with the pinned scheduler update fix installed."""
    if metadata.version("guidellm") != GUIDELLM_VERSION:
        raise RuntimeError(f"P2 requires GuideLLM {GUIDELLM_VERSION}")

    original_updates = WorkerProcessGroup.request_updates

    async def patched_updates(
        worker_group: WorkerProcessGroup[object, object],
    ) -> AsyncIterator[RequestUpdate]:
        if worker_group.messaging is None:
            raise RuntimeError("GuideLLM messaging is unavailable")
        async for update in finish_request_updates(
            original_updates(worker_group), worker_group.messaging.get
        ):
            yield update

    WorkerProcessGroup.request_updates = patched_updates
    try:
        cli()
    finally:
        WorkerProcessGroup.request_updates = original_updates


if __name__ == "__main__":
    main()
