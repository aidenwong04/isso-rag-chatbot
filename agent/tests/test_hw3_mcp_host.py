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
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from unittest import mock
from pathlib import Path
from types import SimpleNamespace

from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "agent" / "src" / "hw3"))

import cli  # noqa: E402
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


def start_server(runs: Path, log: Path, timeout: float = 15.0) -> tuple[subprocess.Popen, str]:
    """
    Starts the real MCP server on a free local port, writing packets under
    runs/<run_id>/evidence/, and waits until it accepts connections. Returns the process and
    its MCP URL. Fails at once if the server exits during startup (for
    example, inputs that fail verification), with its log in the message.
    """
    port = free_port()
    with open(log, "w") as out:
        proc = subprocess.Popen(
            [str(REPO_ROOT / "env" / "bin" / "python"), str(REPO_ROOT / "agent" / "src" / "hw3" / "mcp_server.py"),
             "--prepared-dir", str(REPO_ROOT / "agent" / "prepared"), "--runs-dir", str(runs),
             "--host", "127.0.0.1", "--port", str(port)],
            stdout=out, stderr=subprocess.STDOUT)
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


def run_host(work: Path, budget: dict | None = None, crash_after_first_accept: bool = False):
    """
    Starts an MCP server for this run, runs the host against it with a
    temporary config and a run ID of its own (so no test resumes another's
    checkpoints), and stops the server; returns (status, report, trace,
    ledger rows, evidence dir).

    crash_after_first_accept: the first attempt crashes right after the first
    accepted item is committed to Postgres (results row and packet item), so
    before that step's checkpoint; a second attempt then resumes the run.
    """
    run_id = f"test-{uuid.uuid4().hex[:12]}"
    runs = work / "runs"
    evidence = runs / run_id / "evidence"
    settings = {"max_tokens": 600000, "output_allowance": 1024, "max_steps": 300, "no_progress_limit": 3}
    settings.update(budget or {})
    proc, url = start_server(runs, work / "server.log")
    try:
        config = work / "config.toml"
        config.write_text(
            '[scan]\ncorpus_version = "f186563d6a1e"\nk = 3\n'
            '[model]\nprovider = "openai"\nname = "scripted"\ntemperature = 0\n'
            "[budget]\n" + "".join(f"{k} = {v}\n" for k, v in settings.items()) +
            '[agent]\nkind = "mcp"\n'
            f'[run]\nid = "{run_id}"\n' + POSTGRES +
            f'[mcp]\nurl = "{url}"\n'
        )
        output = work / "out"
        model = ScriptedModel()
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
        status = asyncio.run(cli.run_agent(PREPARED_DEV, output, config, model_client=model))
    finally:
        stop_server(proc)
        drop_checkpoints(run_id)
    report = json.loads((output / "report.json").read_text())
    trace = [json.loads(line) for line in (output / "trace.jsonl").read_text().splitlines()]
    ledger = [json.loads(line) for line in (output / "ledger.jsonl").read_text().splitlines()]
    return status, report, trace, ledger, evidence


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
    return Draft202012Validator(json.loads((SCHEMAS / name).read_text()))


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


if __name__ == "__main__":
    unittest.main()
