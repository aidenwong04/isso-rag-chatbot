"""
ledger - the two-phase record of model calls, in Postgres so it survives a kill.

Before each model request the agent commits a call_started row; after the
reply it adds a call_finished row with the provider usage. A call_started row
with no call_finished row is open: the provider may have charged it, but the
budget never counts it. The table is append-only: rows are only ever inserted,
never updated or deleted, and nothing resets it at startup.

The functions take a psycopg AsyncConnection opened with autocommit=True,
so each single insert commits as soon as it runs. The Ledger runs each one
through pg.Postgres.run, which waits out a Postgres restart and repeats the
operation; a repeated insert whose first try committed hits the primary key,
and run(insert=True) counts that as done. Values always go in as %s
parameters, never into the SQL text.
"""

import json
import os
import time
from pathlib import Path

from psycopg.types.json import Jsonb

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS ledger (
    run_id    text             NOT NULL,
    call_id   text             NOT NULL,
    alert_id  text             NOT NULL,
    attempt   integer          NOT NULL,
    status    text             NOT NULL CHECK (status IN ('call_started', 'call_finished')),
    ts        double precision NOT NULL,
    usage     jsonb,
    -- usage only on call_finished, as ledger.schema.json requires
    CHECK ((status = 'call_finished') = (usage IS NOT NULL)),
    PRIMARY KEY (run_id, call_id, status)
)
"""


async def create_table(conn) -> None:
    """Makes the ledger table if it does not exist yet; safe at every start."""
    await conn.execute(CREATE_TABLE)


async def record_call_started(conn, run_id: str, call_id: str, alert_id: str, attempt: int) -> None:
    """
    Commits the call_started row for one model call. Call it before sending
    the request: a kill between the two then leaves an open row for a call
    that may not have happened, never a charge with no row at all.
    """
    await conn.execute(
        "INSERT INTO ledger (run_id, call_id, alert_id, attempt, status, ts) "
        "VALUES (%s, %s, %s, %s, 'call_started', %s)",
        (run_id, call_id, alert_id, attempt, time.time()),
    )


async def record_call_finished(conn, run_id: str, call_id: str, alert_id: str, attempt: int,
                               usage: dict) -> None:
    """
    Commits the call_finished row for one model call, with the provider usage
    exactly as the model_call trace event records it (input, output, and any
    cache counters reported). Only these rows count toward the budget.
    """
    await conn.execute(
        "INSERT INTO ledger (run_id, call_id, alert_id, attempt, status, ts, usage) "
        "VALUES (%s, %s, %s, %s, 'call_finished', %s, %s)",
        (run_id, call_id, alert_id, attempt, time.time(), Jsonb(usage)),
    )


class Ledger:
    """
    The run's ledger writer, held in RunContext like the tracer: the open
    connection, the run ID, the current attempt, and this attempt's call
    counter. call_id is a<attempt>-call-<n>: the counter starts again at 1 in
    each attempt, and the attempt (from run(), one more than the trace's last
    resume event) keeps the IDs of different attempts apart.

    charged is the run's budget charge: input + output over every call_finished
    row of the run, all attempts included. It is the one token total: the
    budget guard and report.json read it. The graph state cannot hold it,
    because a kill after a call_finished row but before that step's checkpoint
    leaves a charge the restored state never saw.
    """

    def __init__(self, pg, run_id: str):
        self.pg = pg
        self.run_id = run_id
        self.attempt: int | None = None
        self.calls = 0
        self.charged = 0

    async def begin_attempt(self, attempt: int) -> None:
        """Starts an attempt: its call counter at 0, and the charge so far read from Postgres."""
        self.attempt = attempt
        self.calls = 0
        rows = await self._query(
            "SELECT coalesce(sum((usage->>'input')::bigint + (usage->>'output')::bigint), 0) "
            "FROM ledger WHERE run_id = %s AND status = 'call_finished'",
            (self.run_id,),
        )
        self.charged = int(rows[0][0])

    async def call_started(self, alert_id: str) -> str:
        """Commits a new call's call_started row and returns its call_id."""
        if self.attempt is None:
            raise RuntimeError("the ledger has no attempt: run() calls begin_attempt first")
        self.calls += 1
        call_id = f"a{self.attempt}-call-{self.calls}"
        await self.pg.run(lambda: record_call_started(self.pg.db, self.run_id, call_id, alert_id, self.attempt),
                          insert=True)
        return call_id

    async def call_finished(self, call_id: str, alert_id: str, usage: dict) -> None:
        await self.pg.run(lambda: record_call_finished(self.pg.db, self.run_id, call_id, alert_id, self.attempt,
                                                       usage),
                          insert=True)
        self.charged += usage["input"] + usage["output"]

    async def finished_calls(self) -> list[tuple[str, str, dict]]:
        """(call_id, alert_id, usage) of every call_finished row of the run, in order."""
        return await self._query(
            "SELECT call_id, alert_id, usage FROM ledger WHERE run_id = %s AND status = 'call_finished' ORDER BY ts",
            (self.run_id,))

    async def _query(self, sql: str, params: tuple) -> list[tuple]:
        """Runs one read and fetches its rows, both inside the retry."""
        async def query():
            cursor = await self.pg.db.execute(sql, params)
            return await cursor.fetchall()
        return await self.pg.run(query)

    async def export(self, path: Path) -> None:
        """
        Writes ledger.jsonl: every row of the run, all attempts, in the order
        written, one JSON object per line as ledger.schema.json describes.
        Postgres stays the ledger; the file is rewritten whole each time, via
        a temporary file, so a kill mid-export leaves the previous file.
        """
        rows = await self._query(
            "SELECT call_id, run_id, alert_id, attempt, status, ts, usage FROM ledger "
            "WHERE run_id = %s ORDER BY ts, status DESC",
            (self.run_id,),
        )
        partial = Path(f"{path}.partial")
        with open(partial, "w", encoding="utf-8") as f:
            for call_id, run_id, alert_id, attempt, status, ts, usage in rows:
                row = {"call_id": call_id, "run_id": run_id, "alert_id": alert_id,
                       "attempt": attempt, "status": status, "ts": ts}
                if usage is not None:
                    row["usage"] = usage
                f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(partial, path)
