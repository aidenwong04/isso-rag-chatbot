"""
agents - what differs between the MCP and CodeAct agents, behind one interface.

The graph (nodes.py) is shared: discovery, next_alert, guard, model, the
dispatcher's validation and settlement, report, finalize. Each agent supplies:

  controller   the host's trusted operations: set_alert, current_item,
               restore_packets, classify, write_evidence. MCPController goes
               through the MCP session (the host never opens target files);
               BackendController calls the CodeAct parent's own Backend.
  tool_defs    the tools offered to the model, in the provider's format
  execute()    runs one validated model tool call and returns an Outcome plus
               the passages it delivered to the model

CodeActAgent lives in codeact.py.
"""

import json
from dataclasses import dataclass, field

from mcp_link import CONNECT_TIMEOUT_SECONDS

# Server controls only the host calls. Never offered to the model; the
# dispatcher refuses them by name if the model asks anyway (brief line 183).
HOST_ONLY = frozenset({"set_alert", "restore_packets"})


@dataclass
class Outcome:
    """One operation's result, the same shape for both agents."""
    ok: bool
    payload: dict | None = None      # structured result on success
    error: str | None = None         # the error text the model sees on failure
    error_kind: str | None = None    # "refusal" or "execution"
    refused_by: str | None = None    # "dispatcher", "server", or "kernel" for refusals
    delivered: set[str] = field(default_factory=set)  # chunk ids shown to the model
    trace: dict = field(default_factory=dict)          # extra fields for the tool_result event
    text: str | None = None          # plain-text reply instead of JSON (CodeAct script output)

    def reply(self) -> str:
        """The tool message content the model sees."""
        if self.text is not None:
            return self.text
        if self.ok:
            return json.dumps(self.payload, ensure_ascii=False)
        return self.error


def mcp_error_kind(tool: str, text: str) -> tuple[str, str | None]:
    """
    (error_kind, refused_by) for an MCP error result. mcp 2.3.0 prefixes
    every ToolError with "Error executing tool <name>: ", so the reason is
    read after that prefix. A bare "Error executing tool <name>" is a crash
    inside the tool, whose details stay in the server's log.
    """
    prefix = f"Error executing tool {tool}: "
    if not text.startswith(prefix):
        return "execution", None
    detail = text[len(prefix):]
    if detail.startswith("refused:") or "validation error for" in detail:
        return "refusal", "server"
    return "execution", None


def backend_error_kind(msg: str) -> tuple[str, str | None]:
    """(error_kind, refused_by) for a Backend result run by the CodeAct harness itself."""
    if msg.startswith("refused:"):
        return "refusal", "dispatcher"
    return "execution", None


# --- Controllers ----------------------------------------------------------------------

READ_TOOLS = ("read", "read_neighbors")


def successful_reads(message_history: list[dict]) -> list[tuple[str, dict]]:
    """
    The item's successful read calls, from its conversation (the checkpoint's
    message_history): each read tool call whose reply is a JSON result. A
    refused call's reply is plain text.
    """
    replies = {m.get("tool_call_id"): m.get("content") for m in message_history if m.get("role") == "tool"}
    reads = []
    for message in message_history:
        for call in message.get("tool_calls") or []:
            name = call["function"]["name"]
            if name not in READ_TOOLS:
                continue
            try:
                ok = isinstance(json.loads(replies.get(call["id"]) or ""), dict)
                arguments = json.loads(call["function"]["arguments"])
            except json.JSONDecodeError:
                continue
            if ok:
                reads.append((name, arguments))
    return reads


class MCPController:
    """
    The host's operations, as calls to the MCP server through an MCPLink.
    It remembers what it last set on the server (the current item, the
    phases set for it, and the item's successful reads), so that refill() can
    put the same on a restarted server before the link retries the call that
    failed. The reads matter: the server accepts classify evidence only from
    chunks it has shown the model for this item, and set_alert(classify)
    starts that record empty.
    """

    def __init__(self, link):
        self.link = link
        self.alert_id: str | None = None
        self.phases: list[str] = []
        self.reads: list[tuple[str, dict]] = []   # (tool, arguments) of this item's successful reads
        self.run: tuple | None = None   # (run_id, query_set, packet_items) once a run is loaded

    def track_run(self, run_id: str, query_set: str, packet_items) -> None:
        """packet_items: an async callable returning the run's accepted items (Store.packet_items)."""
        self.run = (run_id, query_set, packet_items)
        self.link.refill = self.refill

    async def refill(self) -> None:
        """Puts the run's packets and the current item back on a new server (brief, "The packet state")."""
        run_id, query_set, packet_items = self.run
        calls = [("restore_packets", {"run_id": run_id, "query_set": query_set, "items": await packet_items()})]
        if self.alert_id is not None:
            # classify, then the reads again (the server's shown set), then
            # evidence: set_alert(evidence) keeps the shown set.
            calls.append(("set_alert", {"alert_id": self.alert_id, "phase": "classify"}))
            calls += self.reads
            if "evidence" in self.phases:
                calls.append(("set_alert", {"alert_id": self.alert_id, "phase": "evidence"}))
        for name, arguments in calls:
            result = await self.link.call_tool_once(name, arguments, timeout=CONNECT_TIMEOUT_SECONDS)
            if result.is_error:
                raise RuntimeError(f"refill: {name} refused: {result.content[0].text if result.content else ''}")

    async def call(self, name: str, arguments: dict) -> Outcome:
        result = await self.link.call_tool(name, arguments)
        if result.is_error:
            text = result.content[0].text if result.content else f"Error executing tool {name}"
            kind, by = mcp_error_kind(name, text)
            return Outcome(False, error=text, error_kind=kind, refused_by=by)
        payload = result.structured_content
        if payload is None:
            payload = {"text": "\n".join(getattr(c, "text", "") for c in result.content)}
        return Outcome(True, payload=payload)

    async def set_alert(self, alert_id: str, phase: str) -> Outcome:
        outcome = await self.call("set_alert", {"alert_id": alert_id, "phase": phase})
        if not outcome.ok:
            # A refused set_alert clears the server's item, so there is nothing to refill.
            self.alert_id, self.phases, self.reads = None, [], []
        elif alert_id != self.alert_id or phase == "classify":
            self.alert_id, self.phases, self.reads = alert_id, [phase], []
        elif phase not in self.phases:
            self.phases.append(phase)
        return outcome

    async def current_item(self) -> Outcome:
        return await self.call("current_item", {})

    async def restore_packets(self, run_id: str, query_set: str, items: list[dict]) -> Outcome:
        return await self.call("restore_packets", {"run_id": run_id, "query_set": query_set, "items": items})


class BackendController:
    """The host's operations, as calls to the CodeAct parent's own Backend."""

    def __init__(self, backend):
        self.backend = backend

    @staticmethod
    def wrap(result: dict, shape_keys: tuple[str, ...] | None = None) -> Outcome:
        if not result["ok"]:
            kind, by = backend_error_kind(result["msg"])
            return Outcome(False, error=result["msg"], error_kind=kind, refused_by=by)
        payload = {k: v for k, v in result.items() if k != "ok" and (shape_keys is None or k in shape_keys)}
        return Outcome(True, payload=payload)

    async def set_alert(self, alert_id: str, phase: str) -> Outcome:
        return self.wrap(self.backend.set_alert(alert_id, phase))

    async def current_item(self) -> Outcome:
        return self.wrap(self.backend.current_item())

    async def restore_packets(self, run_id: str, query_set: str, items: list[dict]) -> Outcome:
        return self.wrap(self.backend.restore_packets(query_set, run_id, items))

    async def classify(self, arguments: dict, delivered: set[str]) -> Outcome:
        """
        HW1's checks, against the harness's delivered set: the passages it saw
        in the scripts' output, never anything the worker reported about
        itself. The parent Backend's observed set is replaced with it first.
        """
        self.backend.observed = set(delivered)
        return self.wrap(self.backend.classify(
            arguments.get("label"), arguments.get("rationale"), arguments.get("evidence")))

    async def write_evidence(self, quote) -> Outcome:
        return self.wrap(self.backend.write_evidence(quote), ("msg", "item", "diff", "checks"))


# --- The MCP agent ----------------------------------------------------------------------

class MCPAgent:
    kind = "mcp"
    via = "mcp"

    def __init__(self, link, server_name: str, listed_tools):
        self.server_name = server_name
        self.controller = MCPController(link)
        offered = [t for t in listed_tools if t.name not in HOST_ONLY]
        self.tool_names = frozenset(t.name for t in offered)
        self.tool_defs = [{"type": "function",
                           "function": {"name": t.name, "description": t.description or "",
                                        "parameters": t.input_schema}} for t in offered]

    def discovery_event(self, tracer) -> None:
        tracer.emit("discovery", server=self.server_name, tools=sorted(self.tool_names))

    def opening_messages(self, item: dict) -> list[dict]:
        from prompt import opening_messages
        return opening_messages(item)

    def evidence_message(self, chunk_id: str) -> dict:
        from prompt import evidence_phase_message
        return evidence_phase_message(chunk_id)

    async def start_item(self, alert_id: str) -> None:
        """Nothing per item: the server's set_alert resets its own item state."""

    async def execute(self, name: str, arguments: dict, state: dict) -> Outcome:
        """Every model tool goes to the server (brief line 148)."""
        outcome = await self.controller.call(name, arguments)
        if outcome.ok and name in READ_TOOLS:
            outcome.delivered = {chunk["chunk_id"] for chunk in outcome.payload.get("chunks", [])}
            self.controller.reads.append((name, arguments))
        return outcome

    async def close(self) -> None:
        """The CLI's async with block closes the link."""
