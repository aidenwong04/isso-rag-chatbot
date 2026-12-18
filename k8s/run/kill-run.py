#!/usr/bin/env python3
"""
kill-run - starts one run and kills it four times, once per staff kill method
(brief section "How staff test the deployment"), covering the three kill
points. Our own kill runs (brief 7.6); the brief gives no script.

    HW3 stack applied, inputs loaded, test Pod not needed:
    k8s/run/kill-run.py <run id> <dev|heldout-a|heldout-b> [--log <file>]

The schedule, in order:

    1. process kill      between pairs   after 3 or more pairs are settled
    2. MCP Pod delete    during a tool call
    3. Postgres Pod delete   during a model call
    4. agent Pod delete  during a model call

Each kill point is seen from outside the agent process:

    model call     the ledger has a call_started row with no call_finished
                   in the current attempt
    tool call      a model-facing tool_request line is written (the trace is
                   followed with tail -f: a tool call takes well under a
                   second, too short to catch by polling)
    between pairs  the line that ends a pair (its evidence_update state
                   change) has just been written. The next pair's first
                   model call starts 9 to 24 ms later (measured), too soon
                   to hit by polling through kubectl, so a watcher inside the
                   agent container follows the trace and kill -9s the agent
                   the moment that line appears.

After a process kill or an agent Pod delete, the next kill waits for the
next attempt's resume event. After an MCP or Postgres Pod delete, it waits
for the agent's own reconnect event, so each outage really reaches the
agent before the next kill. Every step is logged, with the evidence of the
kill point, to stdout and to --log.

Standard library only; needs kubectl with the cluster's context.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NAMESPACE = "isso"
AGENT_PID_PATTERN = r"^python .*hw3/cli\.py"   # anchored: tini's command line also holds hw3/cli.py
RESULTS_BEFORE_FIRST_KILL = 3
TIMEOUT_SECONDS = 600


class KillRun:
    def __init__(self, run_id: str, log_path: Path | None):
        self.run_id = run_id
        self.trace = f"/work/runs/{run_id}/trace.jsonl"
        self.log_file = open(log_path, "a", encoding="utf-8") if log_path else None
        self.attempt = 1

    # --- plumbing ------------------------------------------------------------

    def log(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        if self.log_file:
            self.log_file.write(line + "\n")
            self.log_file.flush()

    def kubectl(self, *args: str, check: bool = False, timeout: float = 30) -> subprocess.CompletedProcess:
        p = subprocess.run(["kubectl", "-n", NAMESPACE, *args], capture_output=True, text=True, timeout=timeout)
        if check and p.returncode:
            raise RuntimeError(f"kubectl {' '.join(args)}: {p.stderr.strip()}")
        return p

    def in_agent(self, pod: str, *command: str, timeout: float = 30) -> subprocess.CompletedProcess:
        return self.kubectl("exec", pod, "-c", "agent", "--", *command, timeout=timeout)

    def psql(self, sql: str) -> str | None:
        """None while Postgres is unreachable (during its own Pod delete)."""
        p = self.kubectl("exec", "postgres-0", "--", "psql", "-U", "agent", "-d", "hw3", "-tAc", sql)
        return p.stdout.strip() if p.returncode == 0 else None

    # --- what the run is doing -------------------------------------------------

    def agent_pod(self) -> str | None:
        """The Job's Pod whose agent container is running, if any."""
        p = self.kubectl("get", "pod", "-l", f"job-name=agent-{self.run_id}", "-o",
                         "jsonpath={range .items[*]}{.metadata.name} {.status.phase} {.metadata.deletionTimestamp} "
                         "{.status.containerStatuses[0].state.running.startedAt}{'\\n'}{end}")
        for line in p.stdout.splitlines():
            name, phase, *rest = line.split()
            # A Pod being deleted has a deletionTimestamp: rest then has two fields.
            if phase == "Running" and len(rest) == 1:
                return name
        return None

    def events(self, pod: str, pattern: str) -> list[dict]:
        p = self.in_agent(pod, "grep", pattern, self.trace)
        return [json.loads(line) for line in p.stdout.splitlines()] if p.returncode == 0 else []

    def results(self) -> int | None:
        n = self.psql(f"SELECT count(*) FROM results WHERE run_id = '{self.run_id}'")
        return int(n) if n else None

    def open_call(self) -> str | None:
        return self.psql(
            f"SELECT call_id FROM ledger s WHERE run_id = '{self.run_id}' AND attempt = {self.attempt} "
            "AND status = 'call_started' AND NOT EXISTS (SELECT 1 FROM ledger f WHERE "
            "f.run_id = s.run_id AND f.call_id = s.call_id AND f.status = 'call_finished') LIMIT 1") or None

    def agent_pid(self, pod: str) -> str:
        p = self.in_agent(pod, "pgrep", "-f", AGENT_PID_PATTERN)
        pids = p.stdout.split()
        if len(pids) != 1:
            raise RuntimeError(f"expected one agent process in {pod}, found {pids}")
        return pids[0]

    # --- waiting -------------------------------------------------------------

    def until(self, what: str, probe, interval: float = 0.3):
        """Calls probe until it returns something truthy; returns that."""
        deadline = time.monotonic() + TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            found = probe()
            if found:
                return found
            time.sleep(interval)
        raise TimeoutError(f"run {self.run_id}: {what} within {TIMEOUT_SECONDS} s")

    def wait_for_attempt(self, n: int) -> None:
        def resumed():
            pod = self.agent_pod()
            resumes = self.events(pod, '"kind": "resume"') if pod else []
            return resumes[-1] if len(resumes) >= n else None
        resume = self.until(f"the resume event of attempt {n}", resumed, interval=0.5)
        self.attempt = n
        fields = {k: resume[k] for k in ("step", "attempt", "checkpoint_id", "next_alert_id")}
        self.log(f"attempt {n} running: resume {json.dumps(fields)}")

    def at_model_call(self):
        pod = self.agent_pod()
        call = pod and self.open_call()
        return call and (pod, f"open ledger row {call} in attempt {self.attempt}")

    def next_tool_request(self) -> tuple[str, str]:
        """
        Follows the trace as it is written (kubectl exec tail -f) and returns
        at the first model-facing tool_request. A tool call takes well under
        a second, so polling the last line through kubectl rarely lands in
        one; the stream sees every line.
        """
        pod = self.until("a running agent", self.agent_pod)
        follow = subprocess.Popen(["kubectl", "-n", NAMESPACE, "exec", pod, "-c", "agent", "--",
                                   "tail", "-n", "0", "-f", self.trace], stdout=subprocess.PIPE, text=True)
        try:
            for line in follow.stdout:
                event = json.loads(line)
                if event["kind"] == "tool_request" and not event.get("host_only"):
                    return pod, (f"trace line written, step {event['step']}: tool_request {event['tool']} "
                                 f"for {event['alert_id']}")
        finally:
            follow.kill()
            follow.wait()
        raise RuntimeError(f"the trace of {pod} ended with no tool call")

    # --- the four kills ------------------------------------------------------

    def process_kill_between_pairs(self) -> None:
        self.until(f"{RESULTS_BEFORE_FIRST_KILL} settled pairs",
                   lambda: (self.results() or 0) >= RESULTS_BEFORE_FIRST_KILL, interval=0.5)
        pod = self.agent_pod()
        pid = self.agent_pid(pod)
        before = self.results()
        watcher = (f"tail -n 0 -f {self.trace} | grep -m 1 -q '\"node\": \"evidence_update\"'; kill -9 {pid}")
        self.in_agent(pod, "sh", "-c", watcher, timeout=TIMEOUT_SECONDS)
        self.log(f"kill 1: process kill between pairs: kill -9 {pid} in {pod} by an in-container watcher, "
                 f"on the next evidence_update line; {before} results rows before")
        self.wait_for_attempt(self.attempt + 1)

    def mcp_pod_delete_during_tool_call(self) -> None:
        pod, seen = self.next_tool_request()
        self.outage("MCP Pod delete during a tool call", seen,
                    self.kubectl("get", "pod", "-l", "app=mcp-server", "-o",
                                 "jsonpath={.items[0].metadata.name}").stdout, "mcp_reconnect", pod)

    def postgres_pod_delete_during_model_call(self) -> None:
        pod, seen = self.until("a model call", self.at_model_call)
        self.outage("Postgres Pod delete during a model call", seen, "postgres-0", "postgres_reconnect", pod)

    def outage(self, label: str, seen: str, victim: str, reconnect_node: str, pod: str) -> None:
        """Deletes a server Pod, then waits for the agent's reconnect event."""
        pattern = f'"node": "{reconnect_node}"'
        reconnects = len(self.events(pod, pattern))
        before = self.results()
        self.kubectl("delete", "pod", victim, "--wait=false", check=True)
        self.log(f"kill {self.kill_number}: {label}: {seen}; kubectl delete pod {victim}; {before} results rows before")

        def reconnected():
            pod = self.agent_pod()
            found = self.events(pod, pattern) if pod else []
            return found[-1] if len(found) > reconnects else None
        e = self.until(f"the agent's {reconnect_node} event", reconnected, interval=1)
        self.log(f"agent recovered: step {e['step']} {reconnect_node}, {e['reconnect_attempts']} reconnect "
                 f"attempts, waited {e['waited_s']} s, during {e['alert_id']}")

    def agent_pod_delete_during_model_call(self) -> None:
        pod, seen = self.until("a model call", self.at_model_call)
        before = self.results()
        self.kubectl("delete", "pod", pod, "--wait=false", check=True)
        self.log(f"kill 4: agent Pod delete during a model call: {seen}; kubectl delete pod {pod}; "
                 f"{before} results rows before")
        self.wait_for_attempt(self.attempt + 1)

    # --- the run -------------------------------------------------------------

    def run(self, query_set: str) -> None:
        self.log(f"=== run {self.run_id} ({query_set})")
        p = subprocess.run([str(REPO / "k8s/run/start-run.sh"), query_set], capture_output=True, text=True,
                           env={**os.environ, "HW3_RUN_ID": self.run_id})
        if p.returncode:
            sys.exit(f"start-run.sh failed: {p.stderr.strip()}")
        self.wait_for_attempt(1)
        for self.kill_number, kill in enumerate((self.process_kill_between_pairs,
                                                 self.mcp_pod_delete_during_tool_call,
                                                 self.postgres_pod_delete_during_model_call,
                                                 self.agent_pod_delete_during_model_call), 1):
            kill()
        self.kubectl("wait", "--for=condition=complete", f"job/agent-{self.run_id}",
                     f"--timeout={TIMEOUT_SECONDS}s", timeout=TIMEOUT_SECONDS + 20)
        status = self.kubectl("get", "job", f"agent-{self.run_id}", "-o",
                              "jsonpath=succeeded={.status.succeeded} failed={.status.failed}").stdout
        # failed counts the deleted agent Pod: one of the restarts the backoffLimit allows.
        self.log(f"job complete: {status}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_id")
    parser.add_argument("query_set", choices=["dev", "heldout-a", "heldout-b"])
    parser.add_argument("--log", type=Path, help="also append the log to this file")
    args = parser.parse_args()
    KillRun(args.run_id, args.log).run(args.query_set)


if __name__ == "__main__":
    main()
