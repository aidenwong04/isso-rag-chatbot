"""
mcp_link - the host's connection to the MCP server, which survives a server restart.

When the MCP Pod is deleted, Kubernetes starts a new one behind the same
Service URL, but the new server knows nothing: no session, no run, no
current item (brief, "The packet state"). The link then:

  1. reconnects: a new session to the same URL, retried every RETRY_SECONDS
     until the new Pod is ready, for at most RECONNECT_LIMIT_SECONDS
  2. refills the server through the refill callback: restore_packets with the
     run's packet state from Postgres, then set_alert for the current item
  3. retries the tool call that failed

If the server does not come back in time, the link raises and the agent
process exits; Kubernetes restarts it, and the normal resume takes over.

Why a background task: the MCP client runs its transport in a task group,
and when the server dies that task group cancels the whole block it was
opened in. Opened around the graph run, it would cancel the run. Here each
connection lives in a task of its own, so a dead server ends only that task.
"""

import asyncio
import sys
import time
from collections.abc import Awaitable, Callable

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

RETRY_SECONDS = 2
RECONNECT_LIMIT_SECONDS = 60
CALL_TIMEOUT_SECONDS = 120   # a tool call with no reply this long is treated as a lost server
# One connection attempt, or one refill call during a reconnect, with no answer
# this long counts as failed, so a server that accepts connections but never
# answers cannot hold the reconnect past RECONNECT_LIMIT_SECONDS.
CONNECT_TIMEOUT_SECONDS = 10


class ServerLost(Exception):
    """The MCP server did not come back within RECONNECT_LIMIT_SECONDS."""


class MCPLink:
    def __init__(self, url: str):
        self.url = url
        self.session: ClientSession | None = None
        self._task: asyncio.Task | None = None
        self._stop: asyncio.Event | None = None
        # Set by the host once a run is loaded on the server: puts the run and
        # the current item back on a new server (MCPController.refill).
        self.refill: Callable[[], Awaitable[None]] | None = None
        # Called after each reconnect with (attempts, seconds waited), for the trace.
        self.on_reconnect: Callable[[int, float], None] | None = None
        self._dropped: set[asyncio.Task] = set()   # cancelled connection tasks still finishing

    async def __aenter__(self) -> "MCPLink":
        await self._connect()
        return self

    async def __aexit__(self, *exc) -> None:
        await self._close()

    async def _connect(self) -> None:
        """Opens one session in a background task and waits until it is initialized (or failed)."""
        ready: asyncio.Future = asyncio.get_running_loop().create_future()
        self._stop = asyncio.Event()
        stop = self._stop

        async def hold():
            try:
                async with streamable_http_client(self.url) as (read_stream, write_stream):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        self.session = session
                        ready.set_result(None)
                        await stop.wait()
            except BaseException as e:   # the server died or never answered
                if not ready.done():
                    ready.set_exception(ConnectionError(f"cannot reach the MCP server at {self.url}: "
                                                        f"{type(e).__name__}"))

        self._task = asyncio.create_task(hold())
        try:
            done, _ = await asyncio.wait({ready}, timeout=CONNECT_TIMEOUT_SECONDS)
            if not done:
                raise ConnectionError(f"the MCP server at {self.url} did not finish the handshake "
                                      f"within {CONNECT_TIMEOUT_SECONDS}s")
            ready.result()
        except BaseException:
            # Timed out, failed, or cancelled by the reconnect deadline: stop
            # the half-open connection now. ready is cancelled first, so the
            # task has no one to report its own failure to.
            ready.cancel()
            self._task.cancel()
            self._task, self.session = None, None
            raise

    async def _close(self) -> None:
        """The polite close at the end of a run: ends the session, then waits up to 5s."""
        self.session = None
        if self._task is not None:
            self._stop.set()
            try:
                await asyncio.wait_for(self._task, 5)
            except BaseException:
                self._task.cancel()
            self._task = None

    def _drop(self) -> None:
        """
        Drops a dead connection during a reconnect: cancels its task without
        waiting, so the reconnect deadline never waits on a server that is
        gone. The task is kept until it finishes, so asyncio does not
        collect it while it still runs.
        """
        self.session = None
        if self._task is not None:
            self._task.cancel()
            self._dropped.add(self._task)
            self._task.add_done_callback(self._dropped.discard)
            self._task = None

    async def _reconnect(self) -> None:
        """
        A new session and a refilled server, or ServerLost at
        RECONNECT_LIMIT_SECONDS. Each attempt (connect and refill together)
        gets only the time left, so no attempt can run past the limit.
        """
        start = time.monotonic()
        deadline = start + RECONNECT_LIMIT_SECONDS
        attempts = 0
        error: Exception | None = None
        while (remaining := deadline - time.monotonic()) > 0:
            attempts += 1
            self._drop()
            try:
                await asyncio.wait_for(self._connect_and_refill(), remaining)
            except Exception as e:   # TimeoutError included
                error = e
                await asyncio.sleep(min(RETRY_SECONDS, max(0.0, deadline - time.monotonic())))
                continue
            waited = time.monotonic() - start
            print(f"mcp_link: reconnected to {self.url} after {waited:.1f}s ({attempts} attempts)",
                  file=sys.stderr)
            if self.on_reconnect is not None:
                self.on_reconnect(attempts, waited)
            return
        self._drop()
        raise ServerLost(f"the MCP server at {self.url} did not come back within "
                         f"{RECONNECT_LIMIT_SECONDS}s: {error!r}") from error

    async def _connect_and_refill(self) -> None:
        await self._connect()
        if self.refill is not None:
            await self.refill()

    async def call_tool_once(self, name: str, arguments: dict, timeout: float = CALL_TIMEOUT_SECONDS):
        """One call on the current session, with no reconnect (the refill uses this)."""
        if self.session is None or self._task is None or self._task.done():
            raise ConnectionError("no live MCP session")
        # Raced against the connection task: when the server dies, that task
        # ends at once, and a call still waiting for its reply is given up.
        call = asyncio.create_task(self.session.call_tool(name, arguments))
        done, _ = await asyncio.wait({call, self._task}, timeout=timeout,
                                     return_when=asyncio.FIRST_COMPLETED)
        if call in done:
            return call.result()
        call.cancel()
        raise ConnectionError(f"{name}: the MCP connection ended before the reply")

    async def call_tool(self, name: str, arguments: dict):
        """
        A tool call that survives a server restart. A tool's own error comes
        back as a result (is_error), never as an exception, so an exception
        here means the connection is gone: reconnect, refill, retry once.
        """
        try:
            return await self.call_tool_once(name, arguments)
        except Exception as e:
            print(f"mcp_link: {name} failed ({type(e).__name__}); reconnecting", file=sys.stderr)
        await self._reconnect()
        return await self.call_tool_once(name, arguments)

    async def list_tools(self):
        return await self.session.list_tools()
