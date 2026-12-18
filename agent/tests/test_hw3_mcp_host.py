"""
End-to-end tests for the HW3 MCP host, with a scripted stand-in for the model.

    env/bin/python -m unittest discover -s agent/tests -v

Only the model is replaced. Each run starts the real MCP server as a
subprocess on a free local port, with its own temporary runs folder; the
host connects to it over streamable HTTP, discovers its tools, and runs the
real graph against the frozen dev inputs, so these tests cover discovery, the
dispatcher, the server's refusals, phases, settlement, evidence updates, and
finalize. The server's log is kept in the run's temporary folder. The host
checkpoints to the local Postgres (hw3-pg), so the tests need PGPASSWORD set
and skip without it; each run uses its own run ID and deletes its checkpoints.

The script gives some items deliberately bad behavior: a host-only control, an
out-of-scope read, an unknown tool, malformed JSON, a string label, repeated
reads, a stalled evidence phase, and forged quotes. Every report and trace
line is validated against the HW2 schemas.
"""

import asyncio
import contextlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from unittest import mock
from pathlib import Path
from types import SimpleNamespace

import psycopg
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "agent" / "src" / "hw3"))

import cli  # noqa: E402
import ledger as ledger_module  # noqa: E402
import mcp_link  # noqa: E402
import pg as pg_module  # noqa: E402
import store  # noqa: E402

PREPARED_DEV = REPO_ROOT / "agent" / "prepared" / "dev"
SCHEMAS = REPO_ROOT / "agent" / "schemas"
HW3_SCHEMAS = SCHEMAS / "hw3"   # the HW3 trace adds resume events
# The local Postgres the host checkpoints to (the hw3-pg container in the HW3
# README); the password comes from PGPASSWORD, never from this file.
POSTGRES = '[postgres]\nhost = "127.0.0.1"\nport = 5432\ndatabase = "hw3"\nuser = "agent"\npassword_var = "PGPASSWORD"\n'


# --- The scripted model --------------------------------------------------------------

def call(name, arguments, raw=None):
    return {"name": name, "arguments": raw if raw is not None else json.dumps(arguments)}


class ScriptedModel:
    """
    Stands in for AsyncOpenAI. For each conversation it looks at the item and
    the messages so far and returns the scripted next tool call. Items are
    identified by their position in the frozen dev order.
    """

    def __init__(self):
        self.order = [c["chunk_id"] for c in json.loads((PREPARED_DEV / "candidates.json").read_text())]
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    @staticmethod
    def target(messages):
        first_user = next(m for m in messages if m["role"] == "user")
        return first_user["content"].rsplit("Passage to judge: ", 1)[1].strip()

    @staticmethod
    def target_text(messages, chunk_id):
        for m in messages:
            if m["role"] == "tool" and m["content"].startswith("{"):
                for chunk in json.loads(m["content"]).get("chunks", []):
                    if chunk["chunk_id"] == chunk_id:
                        return chunk["text"]
        raise AssertionError("the target was never read")

    def script(self, i, chunk, messages):
        """The ordered tool calls for item i, given how many turns it has had."""
        page = chunk.rsplit("::", 1)[0]
        normal = [call("read", {"chunk_id": chunk}),
                  call("classify", {"label": 1, "rationale": "It answers part of the question.", "evidence": [chunk]})]
        evidence_phase = any(m["role"] == "user" and "evidence phase has started" in m["content"] for m in messages)
        if evidence_phase:
            text = self.target_text(messages, chunk)
            if i == 6:   # stalls: only reads the packet
                return [call("read_packet", {})] * 10
            if i == 7:   # only forged quotes
                return [call("write_evidence", {"quote": "Not in the passage, version %d." % n}) for n in range(10)]
            if i == 3:   # one forged quote, then a real one
                return [call("write_evidence", {"quote": "This sentence is forged."}),
                        call("write_evidence", {"quote": text[:40]})]
            return [call("write_evidence", {"quote": text[:40]})]
        if i == 1:
            return [call("read", {"chunk_id": chunk}),
                    call("classify", {"label": 0, "rationale": "It does not answer the question.", "evidence": [chunk]})]
        if i == 2:   # a host-only control first
            return [call("set_alert", {"alert_id": "dev-q01::x::1", "phase": "evidence"}),
                    call("read", {"chunk_id": chunk}),
                    call("classify", {"label": 0, "rationale": "No.", "evidence": [chunk]})]
        if i == 3:   # out of scope, unknown tool, then normal
            return [call("read", {"chunk_id": "about-your-visa::3"}),  # outside dev-q04's allowed set
                    call("delete_everything", {}),
                    *normal]
        if i == 4:   # the same string label three times: the SDK refuses, and the cap ends it
            bad = call("classify", {"label": "1", "rationale": "Yes.", "evidence": [chunk]})
            return [call("read", {"chunk_id": chunk}), bad, bad, bad]
        if i == 5:   # re-reads the target: no progress after three repeats
            return [call("read", {"chunk_id": chunk})] * 10
        if i == 8:   # malformed JSON first
            return [call("read", None, raw='{"chunk_id": '), *normal]
        if i % 2 and i != 7:   # item 7 needs label 1 to reach its evidence script
            return [normal[0], call("classify", {"label": 0, "rationale": f"Not about {page}.", "evidence": [chunk]})]
        return normal

    async def create(self, *, model, messages, tools, **kwargs):
        self.calls += 1
        chunk = self.target(messages)
        i = self.order.index(chunk)
        turns = sum(1 for m in messages if m["role"] == "assistant")
        evidence_start = next((n for n, m in enumerate(messages)
                               if m["role"] == "user" and "evidence phase has started" in m["content"]), None)
        if evidence_start is not None:
            turns = sum(1 for m in messages[evidence_start:] if m["role"] == "assistant")
        planned = self.script(i, chunk, messages)
        step = planned[min(turns, len(planned) - 1)]
        tool_call = SimpleNamespace(id=f"call_{self.calls}",
                                    function=SimpleNamespace(name=step["name"], arguments=step["arguments"]))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tool_call]))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10, prompt_tokens_details=None),
        )


# --- Helpers ---------------------------------------------------------------------------

def free_port() -> int:
    """A port that nothing is listening on, chosen by the OS (bind to port 0)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def server_command(runs: Path, port: int) -> list[str]:
    return [str(REPO_ROOT / "env" / "bin" / "python"), str(REPO_ROOT / "agent" / "src" / "hw3" / "mcp_server.py"),
            "--prepared-dir", str(REPO_ROOT / "agent" / "prepared"), "--runs-dir", str(runs),
            "--host", "127.0.0.1", "--port", str(port)]


def start_server(runs: Path, log: Path, timeout: float = 15.0) -> tuple[subprocess.Popen, str]:
    """
    Starts the real MCP server on a free local port, writing packets under
    runs/<run_id>/evidence/, and waits until it accepts connections. Returns the process and
    its MCP URL. Fails at once if the server exits during startup (for
    example, inputs that fail verification), with its log in the message.
    """
    port = free_port()
    with open(log, "w") as out:
        proc = subprocess.Popen(server_command(runs, port), stdout=out, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + timeout
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"MCP server exited with code {proc.returncode}:\n{log.read_text()}")
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            return proc, f"http://127.0.0.1:{port}/mcp"
        except OSError:
            if time.monotonic() > deadline:
                stop_server(proc)
                raise RuntimeError(f"MCP server not listening after {timeout:.0f}s:\n{log.read_text()}")
            time.sleep(0.1)


def stop_server(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


class SimulatedKill(Exception):
    """Raised where a kill would land, to test what the next attempt does."""


def leaves(e: BaseException) -> list[BaseException]:
    """The exceptions inside nested exception groups (the MCP client's task group wraps errors)."""
    if isinstance(e, BaseExceptionGroup):
        return [x for sub in e.exceptions for x in leaves(sub)]
    return [e]


def drop_checkpoints(run_id: str) -> None:
    """Deletes one test run's checkpoints, ledger, results, and packet items, so test runs leave Postgres as they found it."""
    import psycopg
    with psycopg.connect(host="127.0.0.1", port=5432, dbname="hw3", user="agent",
                         password=os.environ["PGPASSWORD"]) as conn:
        for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
            conn.execute(f"delete from {table} where thread_id = %s", (run_id,))
        for table in ("ledger", "results", "packet_items"):
            if conn.execute("select to_regclass(%s)", (table,)).fetchone()[0]:
                conn.execute(f"delete from {table} where run_id = %s", (run_id,))


def terminate_agent_backends() -> None:
    """Ends every other connection of the agent user, as a Postgres shutdown does (AdminShutdown)."""
    with psycopg.connect(host="127.0.0.1", port=5432, dbname="hw3", user="agent",
                         password=os.environ["PGPASSWORD"]) as conn:
        conn.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                     "WHERE usename = 'agent' AND datname = 'hw3' AND pid <> pg_backend_pid()")


def run_host(work: Path, budget: dict | None = None, crash_after_first_accept: bool = False,
             restart_server_at_call: int | None = None, crash_after_call_finished: int | None = None,
             postgres_outage_at_call: int | None = None, outage_attempts: int = 0,
             lose_reply_after_commit_at_call: int | None = None):
    """
    Starts an MCP server for this run, runs the host against it with a
    temporary config and a run ID of its own (so no test resumes another's
    checkpoints), and stops the server; returns (status, report, trace,
    ledger rows, evidence dir).

    crash_after_first_accept: the first attempt crashes right after the first
    accepted item is committed to Postgres (results row and packet item), so
    before that step's checkpoint; a second attempt then resumes the run.

    crash_after_call_finished: the first attempt crashes right after that
    model call's call_finished row is committed, before its model_call event
    is written; a second attempt then resumes the run.

    restart_server_at_call: at that model call, the MCP server is killed and a
    new one starts on the same port, as a new MCP Pod behind the same Service;
    the reply's tool call then reaches a server that knows nothing.

    postgres_outage_at_call: at that model call, every agent connection to
    Postgres is terminated, as a Postgres Pod delete does, and the next
    outage_attempts reconnects fail, as while the new Pod starts. The
    reply's call_finished write then meets the broken connection.

    lose_reply_after_commit_at_call: that model call's call_finished insert
    commits, then the connection breaks before the reply arrives, so the
    host cannot tell whether it committed and writes it again.
    """
    run_id = f"test-{uuid.uuid4().hex[:12]}"
    runs = work / "runs"
    evidence = runs / run_id / "evidence"
    settings = {"max_tokens": 600000, "output_allowance": 1024, "max_steps": 300, "no_progress_limit": 3}
    settings.update(budget or {})
    proc, url = start_server(runs, work / "server.log")
    servers = [proc]
    try:
        config = work / "config.toml"
        config.write_text(
            '[scan]\ncorpus_version = "f186563d6a1e"\nk = 3\nquery_set = "dev"\n'
            '[model]\nprovider = "openai-compatible"\nbase_url = "http://unused.invalid/v1"\n'
            'name = "scripted"\napi_key_var = "UNUSED_KEY"\ntemperature = 0\n'
            "[budget]\n" + "".join(f"{k} = {v}\n" for k, v in settings.items()) +
            f'[run]\nid = "{run_id}"\n[checkpoint]\ndurability = "sync"\n' + POSTGRES +
            f'[mcp]\nurl = "{url}"\n'
        )
        output = work / "out"
        model = ScriptedModel()
        if restart_server_at_call is not None:
            reply = model.create
            port = int(url.rsplit(":", 1)[1].split("/")[0])

            async def create_then_restart(*args, **kwargs):
                response = await reply(*args, **kwargs)
                if model.calls == restart_server_at_call:
                    servers[-1].kill()
                    servers[-1].wait()
                    with open(work / "server-restarted.log", "w") as out:
                        servers.append(subprocess.Popen(server_command(runs, port), stdout=out,
                                                        stderr=subprocess.STDOUT))
                return response
            model.chat.completions.create = create_then_restart
        patches = []
        if postgres_outage_at_call is not None:
            reply_before_outage = model.chat.completions.create
            down = {"attempts": 0}
            open_connections = pg_module.Postgres._open

            async def create_then_outage(*args, **kwargs):
                response = await reply_before_outage(*args, **kwargs)
                if model.calls == postgres_outage_at_call:
                    terminate_agent_backends()
                    down["attempts"] = outage_attempts
                return response

            async def open_unless_down(self):
                if down["attempts"]:
                    down["attempts"] -= 1
                    raise psycopg.OperationalError("simulated: the new Postgres Pod is not ready")
                await open_connections(self)
            model.chat.completions.create = create_then_outage
            patches += [mock.patch.object(pg_module.Postgres, "_open", open_unless_down),
                        mock.patch.object(pg_module, "RETRY_SECONDS", 0.05)]
        if lose_reply_after_commit_at_call is not None:
            record = ledger_module.record_call_finished
            lost = {"done": False}

            async def commit_then_lose_reply(conn, run_id, call_id, *args):
                await record(conn, run_id, call_id, *args)
                if call_id == f"a1-call-{lose_reply_after_commit_at_call}" and not lost["done"]:
                    lost["done"] = True
                    raise psycopg.OperationalError("simulated: connection lost before the reply")
            patches.append(mock.patch.object(ledger_module, "record_call_finished", commit_then_lose_reply))
        for patch in patches:
            patch.start()
        if crash_after_call_finished is not None:
            finish = ledger_module.Ledger.call_finished

            async def finish_then_crash(self, call_id, alert_id, usage):
                await finish(self, call_id, alert_id, usage)
                if self.calls == crash_after_call_finished and self.attempt == 1:
                    raise SimulatedKill(call_id)

            with mock.patch.object(ledger_module.Ledger, "call_finished", finish_then_crash):
                try:
                    asyncio.run(cli.run_agent(PREPARED_DEV, output, config, model_client=model))
                except BaseException as e:
                    if not any(isinstance(x, SimulatedKill) for x in leaves(e)):
                        raise
        if crash_after_first_accept:
            settle = store.Store.settle

            async def settle_then_crash(self, alert_id, row, update, item=None):
                await settle(self, alert_id, row, update, item)
                if item is not None:
                    raise SimulatedKill(alert_id)

            with mock.patch.object(store.Store, "settle", settle_then_crash):
                try:
                    asyncio.run(cli.run_agent(PREPARED_DEV, output, config, model_client=model))
                except BaseException as e:
                    if not any(isinstance(x, SimulatedKill) for x in leaves(e)):
                        raise
        try:
            status = asyncio.run(cli.run_agent(PREPARED_DEV, output, config, model_client=model))
        finally:
            for patch in patches:
                patch.stop()
    finally:
        for server in servers:
            stop_server(server)
        drop_checkpoints(run_id)
    report = json.loads((output / "report.json").read_text())
    trace = [json.loads(line) for line in (output / "trace.jsonl").read_text().splitlines()]
    ledger = [json.loads(line) for line in (output / "ledger.jsonl").read_text().splitlines()]
    return status, report, trace, ledger, evidence


def check_tool_pairs(test, trace):
    """
    Trace invariant 6: inside an attempt, each tool_request is immediately
    followed by its tool_result. Only a kill can end an attempt between the
    two, so the next line is then the next attempt's resume.
    """
    for request, after in zip(trace, trace[1:] + [None]):
        if request["kind"] != "tool_request" or after is None or after["kind"] == "resume":
            continue
        test.assertEqual((after["kind"], after.get("tool")), ("tool_result", request["tool"]),
                         f"step {request['step']}: tool_request {request['tool']} is followed by {after['kind']}")


def check_ledger(test, ledger, report, trace):
    """
    The ledger rules of ledger.schema.json: each line validates; ts never goes
    down; a call_id has one call_started row and at most one call_finished row
    after it, with the same attempt; the charge (input + output over
    call_finished rows) equals report.json used_tokens; and the call_finished
    rows match the model_call events one to one, by call_id and usage.
    """
    validator = Draft202012Validator(json.loads((HW3_SCHEMAS / "ledger.schema.json").read_text()))
    for row in ledger:
        test.assertEqual(list(validator.iter_errors(row)), [], row)
        test.assertEqual(row["run_id"], trace[0]["run_id"])
    test.assertEqual([r["ts"] for r in ledger], sorted(r["ts"] for r in ledger))
    started, finished = {}, {}
    for row in ledger:
        rows = started if row["status"] == "call_started" else finished
        test.assertNotIn(row["call_id"], rows, f"second {row['status']} row for {row['call_id']}")
        if row["status"] == "call_finished":
            test.assertIn(row["call_id"], started, "call_finished before its call_started")
            test.assertEqual(row["attempt"], started[row["call_id"]]["attempt"])
        rows[row["call_id"]] = row
    charge = sum(r["usage"]["input"] + r["usage"]["output"] for r in finished.values())
    test.assertEqual(charge, report["budget"]["used_tokens"])
    calls = {e["call_id"]: e["usage"] for e in trace if e["kind"] == "model_call"}
    test.assertEqual(calls, {call_id: r["usage"] for call_id, r in finished.items()})


def schema(name):
    """A validator for one of the brief's HW3 schemas."""
    return Draft202012Validator(json.loads((HW3_SCHEMAS / name).read_text()))


# --- Tests -------------------------------------------------------------------------------

NEEDS_POSTGRES = unittest.skipUnless(os.environ.get("PGPASSWORD"), "needs the local Postgres (hw3-pg) and PGPASSWORD")


@NEEDS_POSTGRES
class FullRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.status, cls.report, cls.trace, cls.ledger, cls.evidence = run_host(Path(cls._tmp.name))
        cls.rows = {r["alert_id"]: r for r in cls.report["alerts"]}
        cls.order = [c["alert_id"] for c in json.loads((PREPARED_DEV / "candidates.json").read_text())]

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def row(self, i):
        return self.rows[self.order[i]]

    def events(self, i, **match):
        return [e for e in self.trace if e["alert_id"] == self.order[i]
                and all(e.get(k) == v for k, v in match.items())]

    def test_schemas(self):
        self.assertEqual(list(schema("report.schema.json").iter_errors(self.report)), [])
        trace_schema = Draft202012Validator(json.loads((HW3_SCHEMAS / "trace.schema.json").read_text()))
        for event in self.trace:
            self.assertEqual(list(trace_schema.iter_errors(event)), [], event)

    def test_ledger(self):
        """ledger.jsonl follows ledger.schema.json and its rules across lines."""
        check_ledger(self, self.ledger, self.report, self.trace)

    def test_completed_in_frozen_order(self):
        self.assertEqual(self.status, "completed")
        self.assertEqual([r["alert_id"] for r in self.report["alerts"]], self.order)
        self.assertEqual(self.report["agent_kind"], "mcp")
        self.assertEqual(self.report["target"]["query_set"], "dev")

    def test_discovery_excludes_host_only(self):
        discovery = [e for e in self.trace if e["kind"] == "discovery"]
        self.assertEqual(len(discovery), 1)
        self.assertTrue({"read", "classify", "write_evidence"} <= set(discovery[0]["tools"]))
        self.assertFalse({"set_alert", "restore_packets"} & set(discovery[0]["tools"]))

    def test_one_settlement_and_one_update_per_row(self):
        for alert_id in self.order:
            settlements = [e for e in self.trace if e["alert_id"] == alert_id and "alert_status" in e]
            updates = [e for e in self.trace if e["alert_id"] == alert_id and e.get("node") == "evidence_update"]
            self.assertEqual(len(settlements), 1, alert_id)
            self.assertEqual(len(updates), 1, alert_id)

    def test_label_1_accepted_with_packet_on_disk(self):
        row = self.row(0)
        self.assertEqual((row["status"], row["label"]), ("classified", 1))
        self.assertEqual(row["evidence_update"]["status"], "accepted")
        self.assertTrue(all(row["evidence_update"]["checks"].values()))
        packet = json.loads((self.evidence / f"{row['query_id']}.json").read_text())
        self.assertIn(row["chunk_id"], [item["chunk_id"] for item in packet["items"]])
        self.assertTrue(self.events(0, kind="routing", decision="assemble_evidence", by="runtime"))

    def test_label_0_skips_evidence_by_runtime(self):
        row = self.row(1)
        self.assertEqual((row["label"], row["evidence_update"]["status"]), (0, "skipped"))
        self.assertTrue(self.events(1, kind="routing", decision="skip_evidence", by="runtime"))

    def test_host_only_refused_by_dispatcher(self):
        result = self.events(2, kind="tool_result", tool="set_alert")[0]
        self.assertEqual((result["ok"], result["error_kind"], result["refused_by"]), (False, "refusal", "dispatcher"))
        self.assertEqual(self.row(2)["label"], 0)  # the item went on normally

    def test_out_of_scope_refused_by_server_and_unknown_tool_by_dispatcher(self):
        read = self.events(3, kind="tool_result", tool="read")[0]
        self.assertEqual((read["error_kind"], read["refused_by"]), ("refusal", "server"))
        self.assertIn("refused: chunk_id outside allowed set", read["error"])
        unknown = self.events(3, kind="tool_result", tool="delete_everything")[0]
        self.assertEqual(unknown["refused_by"], "dispatcher")
        # A forged quote was refused, then a real one accepted.
        writes = self.events(3, kind="tool_result", tool="write_evidence")
        self.assertEqual([w["ok"] for w in writes], [False, True])
        self.assertEqual(self.row(3)["evidence_update"]["status"], "accepted")

    def test_string_label_refused_and_capped(self):
        results = self.events(4, kind="tool_result", tool="classify")
        self.assertEqual(len(results), 3)
        self.assertTrue(all(r["refused_by"] == "server" and "validation error" in r["error"] for r in results))
        self.assertEqual((self.row(4)["status"], self.row(4)["label"]), ("error", None))

    def test_repeated_reads_end_the_item_not_the_run(self):
        row = self.row(5)
        self.assertEqual(row["status"], "error")
        self.assertIn("No progress", row["rationale"])
        self.assertEqual(len(self.events(5, kind="model_call")), 4)  # one new read, then three repeats
        self.assertEqual(self.row(6)["status"], "classified")      # the next item still ran

    def test_stalled_evidence_phase_keeps_label(self):
        row = self.row(6)
        self.assertEqual((row["label"], row["evidence_update"]["status"]), (1, "skipped"))

    def test_forged_quotes_rejected(self):
        row = self.row(7)
        self.assertEqual((row["label"], row["evidence_update"]["status"]), (1, "rejected"))
        self.assertIn("refused: quote is not an exact substring", row["evidence_update"]["reason"])

    def test_malformed_json_refused_by_dispatcher(self):
        first = self.events(8, kind="tool_result")[0]
        self.assertEqual(first["refused_by"], "dispatcher")
        self.assertEqual(self.events(8, kind="tool_request")[0]["args"], {"raw": '{"chunk_id": '})

    def test_requests_and_results_pair_up(self):
        kinds = [e["kind"] for e in self.trace if e["kind"] in ("tool_request", "tool_result")]
        self.assertEqual(kinds, ["tool_request", "tool_result"] * (len(kinds) // 2))


@NEEDS_POSTGRES
class StepLimit(unittest.TestCase):
    def test_max_steps_ends_run_and_settles_leftovers(self):
        with tempfile.TemporaryDirectory() as tmp:
            status, report, trace, ledger, _ = run_host(Path(tmp), {"max_steps": 5})
        self.assertEqual(status, "max_steps")
        self.assertEqual(list(schema("report.schema.json").iter_errors(report)), [])
        statuses = [r["status"] for r in report["alerts"]]
        self.assertEqual(statuses[0], "classified")
        self.assertTrue(all(s == "budget_exhausted" for s in statuses[2:]))
        self.assertTrue(all(r["evidence_update"]["status"] in ("accepted", "skipped") for r in report["alerts"]))
        self.assertEqual(trace[-1]["kind"], "terminal")
        self.assertEqual(sum(r["status"] == "call_finished" for r in ledger), 5)
        check_ledger(self, ledger, report, trace)


@NEEDS_POSTGRES
class SettledBeforeCheckpoint(unittest.TestCase):
    """A kill after an item is committed to Postgres but before its checkpoint (brief, "The packet state")."""

    def test_settled_item_is_not_redone(self):
        with tempfile.TemporaryDirectory() as tmp:
            status, report, trace, ledger, evidence = run_host(Path(tmp), crash_after_first_accept=True)
            packets = [item for path in sorted(evidence.glob("*.json"))
                       for item in json.loads(path.read_text())["items"]]
        self.assertEqual(status, "completed")
        resumes = [i for i, e in enumerate(trace) if e["kind"] == "resume"]
        self.assertEqual(len(resumes), 2)
        crashed = next(r["alert_id"] for r in report["alerts"] if r["evidence_update"]["status"] == "accepted")
        # The second attempt makes no model call for the item the first one committed.
        self.assertFalse([e for e in trace[resumes[1]:] if e["kind"] == "model_call" and e["alert_id"] == crashed])
        ids = [r["alert_id"] for r in report["alerts"]]
        self.assertEqual(len(ids), len(set(ids)))
        accepted = sorted(r["chunk_id"] for r in report["alerts"] if r["evidence_update"]["status"] == "accepted")
        self.assertEqual(sorted(item["chunk_id"] for item in packets), accepted)
        check_ledger(self, ledger, report, trace)


class TwoHostsOneServer(unittest.TestCase):
    """Two hosts on one MCP server at once (two runs) keep their own run and item."""

    def test_sessions_are_isolated(self):
        candidates = json.loads((PREPARED_DEV / "candidates.json").read_text())
        # Two items with different chunks, so current_item tells them apart.
        first = candidates[0]
        second = next(c for c in candidates if c["chunk_id"] != first["chunk_id"])
        alerts = [first["alert_id"], second["alert_id"]]

        async def scenario(url):
            async with mcp_link.MCPLink(url) as a, mcp_link.MCPLink(url) as b:
                for link, run_id in ((a, "run-a"), (b, "run-b")):
                    result = await link.call_tool("restore_packets", {"run_id": run_id, "query_set": "dev", "items": []})
                    self.assertFalse(result.is_error, result)
                await a.call_tool("set_alert", {"alert_id": alerts[0], "phase": "classify"})
                await b.call_tool("set_alert", {"alert_id": alerts[1], "phase": "classify"})
                seen_a = (await a.call_tool("current_item", {})).structured_content["chunk_id"]
                seen_b = (await b.call_tool("current_item", {})).structured_content["chunk_id"]
                return seen_a, seen_b

        with tempfile.TemporaryDirectory() as tmp:
            proc, url = start_server(Path(tmp) / "runs", Path(tmp) / "server.log")
            try:
                seen = asyncio.run(scenario(url))
            finally:
                stop_server(proc)
        self.assertEqual(seen, (first["chunk_id"], second["chunk_id"]))


class EndedSessions(unittest.TestCase):
    """The server drops the Backend of each session the SDK has ended."""

    def test_forget_ended_sessions(self):
        sys.path.insert(0, str(REPO_ROOT / "agent" / "src" / "hw3"))
        import mcp_server
        manager = SimpleNamespace(_server_instances={"live": object()})
        with mock.patch.object(mcp_server, "mcp", SimpleNamespace(session_manager=manager)), \
                mock.patch.dict(mcp_server._sessions, {"live": "backend-1", "ended": "backend-2"}, clear=True):
            mcp_server.forget_ended_sessions()
            self.assertEqual(dict(mcp_server._sessions), {"live": "backend-1"})

    def test_sdk_still_has_the_session_table(self):
        """forget_ended_sessions reads a private SDK field; an SDK upgrade that renames it fails here."""
        import mcp_server
        mcp_server.mcp.streamable_http_app()
        self.assertIsInstance(mcp_server.mcp.session_manager._server_instances, dict)


async def enter_postgres(conninfo: str) -> None:
    """Opens a Postgres holder (inside the loop, as the saver needs) and closes it again."""
    async with pg_module.Postgres(conninfo):
        pass


@NEEDS_POSTGRES
class PostgresRestart(unittest.TestCase):
    """The Postgres Pod is deleted mid-run: the failed write waits for Postgres and runs again."""

    def test_run_waits_out_the_outage(self):
        with tempfile.TemporaryDirectory() as tmp:
            status, report, trace, ledger, _ = run_host(Path(tmp), postgres_outage_at_call=12, outage_attempts=3)
        self.assertEqual(status, "completed")
        # Waited out in the same process: one attempt, no repeated model call.
        self.assertEqual([e["attempt"] for e in trace if e["kind"] == "resume"], [1])
        reconnects = [e for e in trace if e.get("node") == "postgres_reconnect"]
        self.assertEqual([e["reconnect_attempts"] for e in reconnects], [4])
        check_tool_pairs(self, trace)
        finished = {r["call_id"] for r in ledger if r["status"] == "call_finished"}
        self.assertEqual({r["call_id"] for r in ledger}, finished, "a model call was left open")
        self.assertEqual(len(report["alerts"]), 30)
        check_ledger(self, ledger, report, trace)

    def test_write_that_committed_is_not_counted_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            status, report, trace, ledger, _ = run_host(Path(tmp), lose_reply_after_commit_at_call=7)
        self.assertEqual(status, "completed")
        self.assertEqual([r["status"] for r in ledger if r["call_id"] == "a1-call-7"],
                         ["call_started", "call_finished"])
        check_ledger(self, ledger, report, trace)   # the charge equals used_tokens: counted once

    def test_outage_past_the_limit_ends_the_process(self):
        closed = free_port()
        conninfo = f"host=127.0.0.1 port={closed} dbname=hw3 user=agent password=x"
        with mock.patch.object(pg_module, "OUTAGE_LIMIT_SECONDS", 0.5), \
                mock.patch.object(pg_module, "RETRY_SECONDS", 0.1):
            started = time.monotonic()
            with self.assertRaises(pg_module.PostgresLost):
                asyncio.run(enter_postgres(conninfo))
        self.assertLess(time.monotonic() - started, 2.0)

    def test_wrong_password_fails_at_once(self):
        """A mistake that waiting cannot fix is not retried for two minutes."""
        conninfo = "host=127.0.0.1 port=5432 dbname=hw3 user=agent password=wrong"
        started = time.monotonic()
        with self.assertRaises(psycopg.OperationalError) as caught:
            asyncio.run(enter_postgres(conninfo))
        self.assertNotIsInstance(caught.exception, pg_module.PostgresLost)
        self.assertLess(time.monotonic() - started, 5.0)


class RetrySemantics(unittest.TestCase):
    """Postgres.run on its own, with no database: which errors repeat an operation."""

    def run_op(self, operation, insert=False):
        async def main():
            pg = pg_module.Postgres("unused")   # the saver inside needs a running loop

            async def reconnect(generation, first=False):
                pg._generation += 1
            pg._reconnect = reconnect
            return await pg.run(operation, insert=insert)
        return asyncio.run(main())

    def failing_then(self, first_error, then):
        calls = {"n": 0}

        async def operation():
            calls["n"] += 1
            if calls["n"] == 1:
                raise first_error
            return then()
        return operation, calls

    def test_unique_violation_on_a_repeat_means_committed(self):
        op, calls = self.failing_then(psycopg.OperationalError("lost"),
                                      lambda: (_ for _ in ()).throw(psycopg.errors.UniqueViolation("dup")))
        self.assertIsNone(self.run_op(op, insert=True))
        self.assertEqual(calls["n"], 2)

    def test_unique_violation_on_the_first_try_is_a_bug(self):
        async def op():
            raise psycopg.errors.UniqueViolation("dup")
        with self.assertRaises(psycopg.errors.UniqueViolation):
            self.run_op(op, insert=True)

    def test_unique_violation_is_not_success_for_other_operations(self):
        op, _ = self.failing_then(psycopg.OperationalError("lost"),
                                  lambda: (_ for _ in ()).throw(psycopg.errors.UniqueViolation("dup")))
        with self.assertRaises(psycopg.errors.UniqueViolation):
            self.run_op(op)

    def test_lost_connection_repeats_the_operation(self):
        op, calls = self.failing_then(psycopg.errors.AdminShutdown("terminating"), lambda: "rows")
        self.assertEqual(self.run_op(op), "rows")
        self.assertEqual(calls["n"], 2)

    def test_which_connect_errors_are_waited_for(self):
        at = 'connection to server at "127.0.0.1", port 5432 failed: '
        for message, transient in [
                (at + "Connection refused", True),
                ("failed to resolve host 'postgres': [Errno 8] nodename nor servname provided", True),
                (at + "FATAL:  the database system is starting up", True),
                (at + "FATAL:  the database system is shutting down", True),
                (at + "FATAL:  sorry, too many clients already", True),
                (at + 'FATAL:  password authentication failed for user "agent"', False),
                (at + 'FATAL:  database "hw3" does not exist', False)]:
            self.assertIs(pg_module.is_transient(psycopg.OperationalError(message)), transient, message)

    def test_persistent_server_errors_are_not_outages(self):
        for error, transient in [(psycopg.errors.AdminShutdown("terminating"), True),
                                 (psycopg.errors.CannotConnectNow("starting up"), True),
                                 (psycopg.errors.TooManyConnections("full"), True),
                                 (psycopg.errors.ConnectionFailure("lost"), True),
                                 (psycopg.errors.QueryCanceled("statement timeout"), False),
                                 (psycopg.errors.DiskFull("disk full"), False),
                                 (psycopg.errors.OutOfMemory("out of memory"), False)]:
            self.assertIs(pg_module.is_transient(error), transient, type(error).__name__)

    def test_an_operation_that_keeps_failing_is_bounded(self):
        """Each reconnect succeeds, the operation fails every time: PostgresLost at the limit."""
        async def op():
            await asyncio.sleep(0.05)
            raise psycopg.errors.AdminShutdown("terminating")
        with mock.patch.object(pg_module, "OUTAGE_LIMIT_SECONDS", 0.3):
            started = time.monotonic()
            with self.assertRaises(pg_module.PostgresLost):
                self.run_op(op)
        self.assertLess(time.monotonic() - started, 2.0)

    def test_other_errors_raise_at_once(self):
        op, calls = self.failing_then(psycopg.errors.UndefinedTable("no table"), lambda: "rows")
        with self.assertRaises(psycopg.errors.UndefinedTable):
            self.run_op(op)
        self.assertEqual(calls["n"], 1)


@contextlib.contextmanager
def silent_server():
    """
    The URL of a server that accepts connections and never answers. The
    accept loop ends quietly when the listener closes, and the held
    connections are closed with it.
    """
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    held = []

    def accept_all():
        try:
            while True:
                held.append(listener.accept()[0])
        except OSError:
            pass                               # the listener closed

    thread = threading.Thread(target=accept_all, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{listener.getsockname()[1]}/mcp"
    finally:
        listener.close()
        thread.join(timeout=5)
        for conn in held:
            conn.close()


class SilentServer(unittest.TestCase):
    """A server that accepts connections but never answers must not hang the link."""

    def test_connect_gives_up(self):
        async def connect(url):
            async with mcp_link.MCPLink(url):
                pass

        with silent_server() as url:
            start = time.monotonic()
            with mock.patch.object(mcp_link, "CONNECT_TIMEOUT_SECONDS", 1):
                with self.assertRaises(ConnectionError):
                    asyncio.run(connect(url))
            self.assertLess(time.monotonic() - start, 5)

    def test_reconnect_keeps_its_limit(self):
        """ServerLost comes at RECONNECT_LIMIT_SECONDS, even when one connect attempt alone would take longer."""
        with silent_server() as url:
            link = mcp_link.MCPLink(url)
            start = time.monotonic()
            with mock.patch.object(mcp_link, "RECONNECT_LIMIT_SECONDS", 2):
                with self.assertRaises(mcp_link.ServerLost):
                    asyncio.run(link._reconnect())
            self.assertLess(time.monotonic() - start, 3)


@NEEDS_POSTGRES
class FinishedBeforeTraced(unittest.TestCase):
    """A kill after a call_finished row is committed but before its model_call event is written."""

    def test_missing_model_call_event_is_written_from_the_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            status, report, trace, ledger, _ = run_host(Path(tmp), crash_after_call_finished=5)
        self.assertEqual(status, "completed")
        recovered = [e for e in trace if e["kind"] == "model_call" and e.get("recovered_from") == "ledger"]
        self.assertEqual([e["call_id"] for e in recovered], ["a1-call-5"])
        # Written before the second attempt's resume event: it belongs to attempt 1.
        second_resume = [i for i, e in enumerate(trace) if e["kind"] == "resume"][1]
        self.assertEqual(trace[second_resume - 1]["call_id"], "a1-call-5")
        check_ledger(self, ledger, report, trace)


@NEEDS_POSTGRES
class MCPServerRestart(unittest.TestCase):
    """The MCP Pod is deleted mid-run (brief, "The packet state"): reconnect, refill, retry."""

    def test_run_continues_on_a_new_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, clean, *_ = run_host(Path(tmp))
        with tempfile.TemporaryDirectory() as tmp:
            status, report, trace, ledger, evidence = run_host(Path(tmp), restart_server_at_call=12)
            packets = [item for path in sorted(evidence.glob("*.json"))
                       for item in json.loads(path.read_text())["items"]]
        self.assertEqual(status, "completed")
        # One attempt: the agent process never restarted.
        self.assertEqual(sum(e["kind"] == "resume" for e in trace), 1)
        reconnects = [e for e in trace if e.get("node") == "mcp_reconnect"]
        self.assertEqual(len(reconnects), 1)
        self.assertTrue(reconnects[0]["restored_phases"])
        # The reconnect happened inside the failed tool call; it is written
        # after that call's tool_result, never between request and result.
        check_tool_pairs(self, trace)
        self.assertEqual(trace[trace.index(reconnects[0]) - 1]["kind"], "tool_result")
        key = lambda rep: [(r["alert_id"], r["status"], r["label"], r["evidence_update"]["status"])
                           for r in rep["alerts"]]
        self.assertEqual(key(report), key(clean))
        accepted = sorted(r["chunk_id"] for r in report["alerts"] if r["evidence_update"]["status"] == "accepted")
        self.assertEqual(sorted(item["chunk_id"] for item in packets), accepted)
        check_ledger(self, ledger, report, trace)


if __name__ == "__main__":
    unittest.main()
