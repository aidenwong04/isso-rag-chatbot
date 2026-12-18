"""
check-run - checks one finished run against the brief: the pass criteria of
the staff kill tests (section 7.4), the packet rule (4.4), the trace
invariants that a kill can break (2, 3, 5, 6, 7), the ledger reconciliation
(5.5), and the three schemas. Prints one PASS or FAIL line per check, and
what each restart loaded and redid; exits 1 if any check fails.

    k8s/run/fetch-run.sh <run id>      # copies the outputs to agent/runs/hw3/<run id>
    env/bin/python k8s/run/check-run.py agent/runs/hw3/<run id>

Reads report.json, trace.jsonl, ledger.jsonl and evidence/ from the folder,
the frozen candidate list from agent/prepared, and the results table, the
ledger and the packet state of the run from Postgres (kubectl exec
postgres-0), so the folder is checked against the database it came from.
"""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator

REPO = Path(__file__).resolve().parents[2]
SCHEMAS = REPO / "agent/schemas/hw3"
PREPARED = REPO / "agent/prepared"


class Checks:
    def __init__(self):
        self.failed = 0

    def __call__(self, cond, msg: str) -> None:
        self.failed += not cond
        print(("PASS " if cond else "FAIL ") + msg)


def psql(sql: str) -> str:
    return subprocess.run(["kubectl", "-n", "isso", "exec", "postgres-0", "--", "psql", "-U", "agent",
                           "-d", "hw3", "-tAc", sql], capture_output=True, text=True, check=True).stdout.strip()


def invalid(schema: str, docs: list) -> int:
    validator = Draft202012Validator(json.loads((SCHEMAS / schema).read_text()))
    return sum(1 for doc in docs for _ in validator.iter_errors(doc))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("outputs", type=Path, help="the run's folder: report.json, trace.jsonl, ledger.jsonl, evidence/")
    out = parser.parse_args().outputs
    check = Checks()

    report = json.loads((out / "report.json").read_text())
    trace = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
    ledger = [json.loads(line) for line in (out / "ledger.jsonl").read_text().splitlines()]
    run_id = report.get("run_id")
    query_set = report["target"]["query_set"]
    candidates = json.loads((PREPARED / query_set / "candidates.json").read_text())
    print(f"run {run_id}, query set {query_set}, {len(candidates)} pairs")

    print("--- schemas")
    check(invalid("report.schema.json", [report]) == 0, "report.json validates")
    check(invalid("trace.schema.json", trace) == 0, f"all {len(trace)} trace events validate")
    check(invalid("ledger.schema.json", ledger) == 0, f"all {len(ledger)} ledger rows validate")

    print("--- 1. the run ID is the same before and after each kill")
    check(run_id == out.name, f"report run_id {run_id} names the run folder")
    check({e["run_id"] for e in trace} == {run_id}, "every trace event has the run ID")
    check({r["run_id"] for r in ledger} == {run_id}, "every ledger row has the run ID")

    print("--- 2. len(alerts) equals the pair count")
    alerts = report["alerts"]
    check(len(alerts) == len(candidates) == report["scan"]["alert_count"],
          f"len(alerts) = {len(alerts)} = scan.alert_count = the frozen candidate count")
    check([a["alert_id"] for a in alerts] == [c["alert_id"] for c in candidates],
          "rows keep the order of the frozen candidate list")

    print("--- 3. no alert_id twice in the results table or the report")
    total, distinct = psql(f"SELECT count(*), count(DISTINCT alert_id) FROM results WHERE run_id = '{run_id}'").split("|")
    check(total == distinct == str(len(candidates)), f"results table: {total} rows, {distinct} distinct alert_ids")
    twice = [a for a, n in Counter(a["alert_id"] for a in alerts).items() if n > 1]
    check(not twice, f"report alert_ids are unique{f' (twice: {twice})' if twice else ''}")

    print("--- 4. the ledger continues from its rows before each kill")
    resumes = [e for e in trace if e["kind"] == "resume"]
    attempts = sorted({r["attempt"] for r in ledger})
    check(attempts == list(range(1, len(resumes) + 1)),
          f"ledger rows of attempts {attempts}, one per resume event ({len(resumes)})")
    check(all(a["ts"] <= b["ts"] for a, b in zip(ledger, ledger[1:])), "ledger ts never goes down")
    rows = int(psql(f"SELECT count(*) FROM ledger WHERE run_id = '{run_id}'"))
    check(rows == len(ledger), f"the export holds all {rows} Postgres rows of the run")
    started = {r["call_id"]: r for r in ledger if r["status"] == "call_started"}
    finished = {r["call_id"]: r for r in ledger if r["status"] == "call_finished"}
    check(finished.keys() <= started.keys(), "every call_finished row has its call_started row")
    open_rows = [c for c in started if c not in finished]
    print(f"     open rows, possible charges with no record: "
          f"{[(c, 'attempt ' + str(started[c]['attempt'])) for c in open_rows] or 'none'}")
    used = sum(r["usage"]["input"] + r["usage"]["output"] for r in finished.values())
    check(used == report["budget"]["used_tokens"], f"finished usage {used} = report used_tokens")
    calls = {e["call_id"]: e for e in trace if e["kind"] == "model_call"}
    check(calls.keys() == finished.keys(), f"each of the {len(finished)} finished calls has one model_call event, "
          "and no open row has one")
    check(all(calls[c]["usage"] == finished[c]["usage"] for c in finished.keys() & calls.keys()),
          "each model_call event has its ledger row's usage")

    print("--- 5. the trace shows each restart, the checkpoint it loaded and its first pair")
    check([e["step"] for e in trace] == list(range(1, len(trace) + 1)),
          f"invariant 2: steps 1 to {len(trace)}, contiguous across attempts")
    terminals = [i for i, e in enumerate(trace) if e["kind"] == "terminal"]
    check(terminals == [len(trace) - 1], f"invariant 3: one terminal event, the last line ({trace[-1].get('status')})")
    starts = [i for i, e in enumerate(trace) if e["kind"] == "resume"]
    check(starts[:1] == [0] and [e["attempt"] for e in resumes] == list(range(1, len(resumes) + 1)),
          f"invariant 7: the first event is resume; attempts 1 to {len(resumes)}")
    check(resumes[0]["checkpoint_id"] is None and all(e["checkpoint_id"] for e in resumes[1:]),
          "attempt 1 loaded no checkpoint, every later attempt loaded one")
    for i, resume in zip(starts, resumes):
        first = next((e["alert_id"] for e in trace[i + 1:] if e["alert_id"]), None)
        cut = trace[i - 1] if i else None
        print(f"     attempt {resume['attempt']} (step {resume['step']}): checkpoint {resume['checkpoint_id']}, "
              f"next pair {resume['next_alert_id']}"
              + (f"; the attempt before ended at step {cut['step']}, {cut['kind']}"
                 f" {cut.get('tool') or cut.get('node') or cut.get('decision') or ''} of {cut['alert_id']}" if cut else ""))
        check(resume["next_alert_id"] in (first, None), f"attempt {resume['attempt']} works its next pair first")
    unpaired = [r["step"] for r, after in zip(trace, trace[1:]) if r["kind"] == "tool_request"
                and after["kind"] != "resume" and (after["kind"], after.get("tool")) != ("tool_result", r["tool"])]
    check(not unpaired, "invariant 6: each tool_request is followed by its tool_result, or by a resume after a kill"
          + (f" (not at steps {unpaired})" if unpaired else ""))
    mismatched, repeated = [], []
    for a in alerts:
        mine = [e for e in trace if e["alert_id"] == a["alert_id"] and e["kind"] == "state_change"]
        labels = [e for e in mine if e.get("node") == "classify"]
        updates = [e for e in mine if e.get("node") == "evidence_update"]
        if len(updates) > 1:
            repeated.append(a["alert_id"])
        if (labels and (labels[-1]["alert_status"], labels[-1]["label"]) != (a["status"], a["label"])
                or not updates or updates[-1]["checks"] != a["evidence_update"]["checks"]):
            mismatched.append(a["alert_id"])
    check(not mismatched, "invariant 5: each pair's last classify and evidence_update events match its row"
          + (f" (not {mismatched})" if mismatched else ""))
    print(f"     pairs whose evidence_update was repeated after a kill: {repeated or 'none'}")
    reconnects = [(e["step"], e["node"], e["reconnect_attempts"], e["waited_s"]) for e in trace
                  if e.get("node") in ("mcp_reconnect", "postgres_reconnect")]
    print(f"     reconnects (step, kind, attempts, waited s): {reconnects or 'none'}")

    print("--- the packets equal the accepted updates (section 4.4)")
    accepted = {(a["query_id"], a["chunk_id"]) for a in alerts if a["evidence_update"]["status"] == "accepted"}
    files = sorted((out / "evidence").glob("*.json"))
    items = {}
    misplaced = []
    for path in files:
        packet = json.loads(path.read_text())
        if path.stem != packet["query_id"]:
            misplaced.append(path.name)
        for item in packet["items"]:
            items[(packet["query_id"], item["chunk_id"])] = item
    check(not misplaced, f"each of the {len(files)} packet files holds its own query")
    check(items.keys() == accepted, f"packet items ({len(items)}) = accepted updates in the report ({len(accepted)})")
    state = {(r["query_id"], r["chunk_id"]): r for r in json.loads(psql(
        f"SELECT coalesce(json_agg(p), '[]') FROM packet_items p WHERE run_id = '{run_id}'"))}
    check(state.keys() == accepted, f"Postgres packet state ({len(state)}) = accepted updates")
    check(all({k: items[key][k] for k in ("quote", "source", "url")} == {k: state[key][k] for k in ("quote", "source", "url")}
              for key in items.keys() & state.keys()), "each packet item equals its Postgres record")

    print(f"=== {'ALL PASS' if not check.failed else f'{check.failed} CHECKS FAILED'}")
    sys.exit(1 if check.failed else 0)


if __name__ == "__main__":
    main()
