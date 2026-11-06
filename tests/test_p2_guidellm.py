"""Guard P2's GuideLLM report against a lost final scheduler update."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from p2_guidellm import finish_request_updates, main


def request_update(status: str, created: int, processed: int) -> tuple:
    """Represent the scheduler fields used by the wrapper."""
    request = SimpleNamespace(request_id="request-1", status=status)
    state = SimpleNamespace(created_requests=created, processed_requests=processed)
    return None, object(), request, state


class FinalUpdateTests(unittest.IsolatedAsyncioTestCase):
    """Exercise the shutdown-before-buffer race without a server."""

    async def test_delayed_terminal_update_is_yielded(self) -> None:
        """A terminal update arriving after source exhaustion stays in the report."""
        buffered_updates = asyncio.Queue()

        async def original_updates():
            yield request_update("queued", 1, 0)
            yield request_update("in_progress", 1, 0)

        async def receive_update(timeout):
            return await asyncio.wait_for(buffered_updates.get(), timeout)

        async def place_final_update():
            await asyncio.sleep(0.01)
            buffered_updates.put_nowait(request_update("completed", 1, 1))

        writer = asyncio.create_task(place_final_update())
        updates = [update async for update in finish_request_updates(
            original_updates(), receive_update, timeout_seconds=0.1
        )]
        await writer
        self.assertEqual([update[2].status for update in updates],
                         ["queued", "in_progress", "completed"])

    async def test_missing_terminal_update_fails(self) -> None:
        """An absent final response cannot produce a success-shaped report."""
        async def original_updates():
            yield request_update("queued", 1, 0)

        async def receive_update(timeout):
            await asyncio.sleep(timeout)
            raise asyncio.TimeoutError

        with self.assertRaisesRegex(RuntimeError, "final request update"):
            async for _ in finish_request_updates(
                original_updates(), receive_update, timeout_seconds=0.01
            ):
                pass

    async def test_complete_source_does_not_poll_again(self) -> None:
        """The normal GuideLLM path keeps its existing update sequence."""
        async def original_updates():
            yield request_update("queued", 1, 0)
            yield request_update("completed", 1, 1)

        async def receive_update(_timeout):
            self.fail("complete source unexpectedly polled the buffer")

        updates = [update async for update in finish_request_updates(
            original_updates(), receive_update, timeout_seconds=0.01
        )]
        self.assertEqual(len(updates), 2)


class CliGuardTests(unittest.TestCase):
    """Keep the private API patch tied to the inspected release."""

    def test_unsupported_guidellm_version_fails_before_cli(self) -> None:
        """A changed GuideLLM implementation must not be silently patched."""
        with patch("p2_guidellm.metadata.version", return_value="0.8.2"):
            with self.assertRaisesRegex(RuntimeError, "GuideLLM 0.8.1"):
                main()
