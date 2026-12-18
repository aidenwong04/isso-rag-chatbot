import json
import time
from pathlib import Path


class Tracer():
    """
    Appends events to trace.jsonl. One run keeps one trace across every
    restart (HW3 trace invariants 2 and 3): opening an existing trace continues
    its step numbering and its usage totals from the lines already there, and
    remembers how many attempts (resume events) and terminal events it holds.

    Invariant 6: inside an attempt, each tool_request is immediately followed
    by its tool_result. An event emitted while a tool call is open (a
    reconnect waited out inside the failed call, say) is held and written
    right after the tool_result. A kill during the call drops the held
    events with the attempt, which ends on the open tool_request anyway.
    """

    def __init__(self, output_path, run_id: str):
        self.run_id = run_id
        self.step_count = 1
        self.usage = {"input": 0, "output": 0}
        self.attempts = 0
        self.terminated = False
        self.call_ids: set[str] = set()   # call_id of every model_call event so far
        self.tool_call_open = False       # a tool_request is waiting for its tool_result
        self.held: list[tuple] = []       # events emitted while it waits
        path = Path(output_path)
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                event = json.loads(line)
                self.step_count = event["step"] + 1
                if event["kind"] == "model_call":
                    self.call_ids.add(event.get("call_id"))
                    for counter, n in event["usage"].items():
                        self.usage[counter] = self.usage.get(counter, 0) + n
                elif event["kind"] == "resume":
                    self.attempts = event["attempt"]
                elif event["kind"] == "terminal":
                    self.terminated = True
        self.file = open(path, mode="a", buffering=1)

    def emit(self, kind, alert_id=None, **fields):
        if self.tool_call_open and kind != "tool_result":
            self.held.append((kind, alert_id, fields))
            return
        self._write(kind, alert_id, fields)
        if kind == "tool_request":
            self.tool_call_open = True
        elif kind == "tool_result":
            self.tool_call_open = False
            held, self.held = self.held, []
            for event in held:
                self._write(*event)

    def _write(self, kind, alert_id, fields):
        if kind == "model_call":
            self.call_ids.add(fields.get("call_id"))
            # Every counter the call reported, cache_read included, so that
            # usage_total matches the model_call events counter by counter.
            for counter, n in fields["usage"].items():
                self.usage[counter] = self.usage.get(counter, 0) + n

        event = {"step": self.step_count,
                 "ts": time.time(),
                 "run_id": self.run_id,
                 "alert_id": alert_id,
                 "kind": kind
                 }
        for k, v in fields.items():
            event[k] = v
        if kind == "terminal":
            event["usage_total"] = self.usage.copy()
            self.terminated = True
        if kind == "resume":
            self.attempts = fields["attempt"]

        json.dump(event, self.file)
        self.file.write("\n")
        self.step_count += 1

    def close(self):
        self.file.close()
