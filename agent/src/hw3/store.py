"""
store - the results table and the packet state, in Postgres so they survive a kill.

An item is settled when its report row and evidence update are final. The
moment it settles, the host writes its results row, and (for an accepted
update) its packet item, in ONE transaction: both are saved or neither is.
A kill can then land only before the write (the item is redone) or after it
(the item is skipped), never between them, so the packets never hold an
item the report did not accept and never miss one it did (brief, "The packet
state").

Both tables are keyed on (run_id, alert_id): one database holds every run,
and inside a run no alert_id appears twice. report.json is built from the
results table, and restore_packets gets its items from packet_items.

The Store shares the ledger's connection (autocommit, so the transaction
blocks below are the only multi-statement writes) and its retry: each read
and each settle runs through pg.Postgres.run. A settle repeated after its
first try committed hits the results primary key, which counts as done. It keeps the run's settled
items in memory too, loaded at each attempt, so the graph can check "is this
item already settled?" without a query.
"""

from psycopg.types.json import Jsonb

CREATE_TABLES = """
CREATE TABLE IF NOT EXISTS results (
    run_id           text   NOT NULL,
    alert_id         text   NOT NULL,
    row_data         jsonb  NOT NULL,   -- the report.json row, without evidence_update
    evidence_update  jsonb  NOT NULL,
    PRIMARY KEY (run_id, alert_id)
);
CREATE TABLE IF NOT EXISTS packet_items (
    seq       bigserial,                -- the order items were accepted in
    run_id    text  NOT NULL,
    alert_id  text  NOT NULL,
    query_id  text  NOT NULL,
    chunk_id  text  NOT NULL,
    quote     text  NOT NULL,
    source    text  NOT NULL,
    url       text  NOT NULL,
    PRIMARY KEY (run_id, alert_id)      -- at most one accepted item per alert
);
"""


async def create_tables(conn) -> None:
    """Makes the results and packet_items tables if they do not exist yet; safe at every start."""
    await conn.execute(CREATE_TABLES)


class Store:
    """The run's results and packet state: settled items in memory, written through to Postgres."""

    def __init__(self, pg, run_id: str):
        self.pg = pg
        self.run_id = run_id
        self.settled: dict[str, tuple[dict, dict]] = {}   # alert_id -> (row, evidence update)

    async def load(self) -> None:
        """Reads the run's settled items; called at the start of each attempt."""
        rows = await self._query(
            "SELECT alert_id, row_data, evidence_update FROM results WHERE run_id = %s", (self.run_id,))
        self.settled = {alert_id: (row, update) for alert_id, row, update in rows}

    async def settle(self, alert_id: str, row: dict, update: dict, item: dict | None = None) -> None:
        """
        Commits one settled item: its results row and, when its update was
        accepted, its packet item, in one transaction. item is the accepted
        packet item with its query_id ({query_id, chunk_id, quote, source, url}).
        """
        async def write():
            db = self.pg.db
            async with db.transaction():
                await db.execute(
                    "INSERT INTO results (run_id, alert_id, row_data, evidence_update) VALUES (%s, %s, %s, %s)",
                    (self.run_id, alert_id, Jsonb(row), Jsonb(update)))
                if item is not None:
                    await db.execute(
                        "INSERT INTO packet_items (run_id, alert_id, query_id, chunk_id, quote, source, url) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                        (self.run_id, alert_id, item["query_id"], item["chunk_id"], item["quote"],
                         item["source"], item["url"]))
        await self.pg.run(write, insert=True)
        self.settled[alert_id] = (row, update)

    async def packet_items(self) -> list[dict]:
        """The run's accepted packet items in the order accepted: what restore_packets gets."""
        rows = await self._query(
            "SELECT query_id, chunk_id, quote, source, url FROM packet_items WHERE run_id = %s ORDER BY seq",
            (self.run_id,))
        return [{"query_id": q, "chunk_id": c, "quote": quote, "source": s, "url": u}
                for q, c, quote, s, u in rows]

    async def _query(self, sql: str, params: tuple) -> list[tuple]:
        """Runs one read and fetches its rows, both inside the retry."""
        async def query():
            cursor = await self.pg.db.execute(sql, params)
            return await cursor.fetchall()
        return await self.pg.run(query)
