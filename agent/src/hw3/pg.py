"""
pg - the agent's Postgres connections, which wait out a Postgres restart.

When the Postgres Pod is deleted, every open connection breaks. Without help
the next write raises, the agent exits, and the restarted container
crash-loops until the new Pod is ready (an init container runs only when a
Pod starts, not when a container restarts). Instead, every read and write
goes through Postgres.run(): on a lost connection it reconnects every
RETRY_SECONDS and does the same operation again, so the graph step in
progress keeps its result and no model call is made twice. If Postgres is
not back within OUTAGE_LIMIT_SECONDS, PostgresLost ends the process and the
restart takes over.

A failed write may still have committed: the connection can break after
Postgres committed but before the reply arrived. Every retried operation is
therefore safe to repeat:
  - reads, and CREATE ... IF NOT EXISTS;
  - LangGraph's checkpoint writes, which are upserts (INSERT ... ON CONFLICT);
  - the ledger, results and packet_items inserts, keyed so that a repeat hits
    a unique violation. run(..., insert=True) takes that violation, on a
    repeat only, as "the first try committed".

Two connections, as before: the checkpoint saver's (dict rows, no prepared
statements, as AsyncPostgresSaver.from_conn_string opens it) and the one the
ledger and store share (tuple rows). A reconnect replaces both.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

import psycopg
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row

RETRY_SECONDS = 2.0
OUTAGE_LIMIT_SECONDS = 120.0
CONNECT_TIMEOUT_SECONDS = 5   # libpq connect_timeout, whole seconds
# A single read or write takes milliseconds. One that takes longer than this
# is treated as a lost connection: a peer that vanished without closing the
# socket would otherwise hang it until TCP gives up, minutes later.
OPERATION_TIMEOUT_SECONDS = 30.0

# SQLSTATEs that mean the connection or the server went away, or the server
# is starting or full: worth waiting for. Class 08 is every connection
# exception; from class 57 only the shutdowns and "cannot connect now", not a
# statement_timeout (57014); from class 53 only too_many_connections, not a
# full disk or memory. Anything else, for example a missing table, is a
# mistake that waiting will not fix, and raises at once.
TRANSIENT_SQLSTATES = ("57P01", "57P02", "57P03", "53300")
# An error while connecting has no SQLSTATE in psycopg, only libpq's message.
# Without "FATAL:" the server was not reached (refused, name not resolved,
# timed out): wait. With it, the server answered and refused: a wrong
# password or a missing database raises at once, except for the refusals of
# a server that is starting or stopping (SQLSTATE 57P03, 53300), whose
# messages are these. The postgres image's server messages are in English.
TRANSIENT_FATAL_MESSAGES = (
    "the database system is starting up",
    "the database system is shutting down",
    "the database system is not yet accepting connections",
    "the database system is in recovery mode",
    "sorry, too many clients already",
    "remaining connection slots are reserved",
)

T = TypeVar("T")


class PostgresLost(Exception):
    """Postgres stayed unreachable for OUTAGE_LIMIT_SECONDS."""


def is_transient(error: psycopg.OperationalError) -> bool:
    if error.sqlstate is not None:
        return error.sqlstate.startswith("08") or error.sqlstate in TRANSIENT_SQLSTATES
    message = str(error)
    return "FATAL:" not in message or any(m in message for m in TRANSIENT_FATAL_MESSAGES)


class Postgres:
    """
    The run's Postgres connections and the retry around them.

        async with Postgres(conninfo) as pg:
            rows = await pg.run(lambda: pg.db.execute(...))

    pg.db is the ledger's and store's connection and pg.saver the checkpoint
    saver; both are replaced by a reconnect, so an operation must read pg.db
    when it runs (inside the lambda), never hold on to an old one.
    on_reconnect(attempts, waited_seconds), if set, is called after each
    successful reconnect; run() uses it for a trace event.
    """

    def __init__(self, conninfo: str):
        self.conninfo = conninfo
        self.db: psycopg.AsyncConnection | None = None
        self.saver = RetryingSaver(self)
        self.on_reconnect: Callable[[int, float], None] | None = None
        self._generation = 0          # counts reconnects; see _reconnect
        self._lock = asyncio.Lock()

    async def __aenter__(self) -> "Postgres":
        # Postgres may itself be starting (the agent and a new Postgres Pod
        # can come up together), so the first connect waits like a reconnect.
        await self._reconnect(self._generation, first=True)
        return self

    async def __aexit__(self, *exc) -> None:
        await self._close()

    async def run(self, operation: Callable[[], Awaitable[T]], *, insert: bool = False) -> T | None:
        """
        Runs operation(); on a lost connection, reconnects and runs it again,
        until it succeeds or OUTAGE_LIMIT_SECONDS have passed since its first
        failure (then PostgresLost). The limit holds even when each reconnect
        succeeds and the operation keeps failing.
        insert=True: operation inserts rows under a unique key, and a unique
        violation on a repeat means the first try committed; run returns None.
        """
        repeated = False
        first_failure: float | None = None
        while True:
            generation = self._generation
            try:
                return await asyncio.wait_for(operation(), OPERATION_TIMEOUT_SECONDS)
            except psycopg.errors.UniqueViolation:
                if insert and repeated:
                    return None
                raise
            except psycopg.OperationalError as e:
                if not is_transient(e):
                    raise
            except TimeoutError:
                pass
            repeated = True
            now = time.monotonic()
            first_failure = first_failure or now
            if now - first_failure > OUTAGE_LIMIT_SECONDS:
                raise PostgresLost(f"an operation kept failing for {now - first_failure:.0f}s after reconnects")
            await self._reconnect(generation)

    async def _reconnect(self, generation: int, first: bool = False) -> None:
        """
        Replaces both connections. Several operations can fail on the same
        outage (a checkpoint write and a ledger write); the lock and the
        generation make the first one reconnect and the others just retry.
        """
        async with self._lock:
            if self._generation != generation:
                return                       # another operation already reconnected
            await self._close()
            started = time.monotonic()
            attempts = 0
            while True:
                attempts += 1
                try:
                    await self._open()
                    break
                except psycopg.OperationalError as e:
                    if not is_transient(e):
                        raise
                    waited = time.monotonic() - started
                    if waited + RETRY_SECONDS > OUTAGE_LIMIT_SECONDS:
                        raise PostgresLost(
                            f"Postgres unreachable for {waited:.0f}s ({attempts} attempts): {e}") from e
                    await asyncio.sleep(RETRY_SECONDS)
            self._generation += 1
            if not first and self.on_reconnect is not None:
                self.on_reconnect(attempts, time.monotonic() - started)

    async def _open(self) -> None:
        db = await psycopg.AsyncConnection.connect(
            self.conninfo, autocommit=True, connect_timeout=CONNECT_TIMEOUT_SECONDS)
        try:
            saver_conn = await psycopg.AsyncConnection.connect(
                self.conninfo, autocommit=True, prepare_threshold=0, row_factory=dict_row,
                connect_timeout=CONNECT_TIMEOUT_SECONDS)
        except BaseException:
            await db.close()
            raise
        self.db = db
        self.saver.conn = saver_conn

    async def _close(self) -> None:
        """Closes both connections; a broken one closes without waiting on the server."""
        for conn in (self.db, self.saver.conn):
            if conn is not None:
                try:
                    await conn.close()
                except Exception:
                    pass
        self.db = None
        self.saver.conn = None


class RetryingSaver(AsyncPostgresSaver):
    """
    LangGraph's Postgres checkpointer with each method the graph uses run
    through Postgres.run. Its connection (self.conn) is set and replaced by
    Postgres; the methods read it on every call, so a retry uses the new one.
    Checkpoint writes are upserts, so repeating one is harmless.
    """

    def __init__(self, pg: Postgres):
        super().__init__(conn=None)
        self.pg = pg

    async def setup(self) -> None:
        await self.pg.run(lambda: AsyncPostgresSaver.setup(self))

    async def aget_tuple(self, config):
        return await self.pg.run(lambda: AsyncPostgresSaver.aget_tuple(self, config))

    async def aput(self, config, checkpoint, metadata, new_versions):
        return await self.pg.run(lambda: AsyncPostgresSaver.aput(self, config, checkpoint, metadata, new_versions))

    async def aput_writes(self, config, writes, task_id, task_path=""):
        return await self.pg.run(lambda: AsyncPostgresSaver.aput_writes(self, config, writes, task_id, task_path))
