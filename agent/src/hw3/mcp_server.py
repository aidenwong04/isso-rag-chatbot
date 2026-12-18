"""
mcp_server - the MCP server for the HW3 MCP agent, over streamable HTTP.

A thin layer over Backend (api.py): each tool calls one Backend method and
turns its {"ok", "msg", ...} result into an MCP result. All behavior lives in
the Backend; this file is protocol only.

Adapted from the staff reference pattern, comse6998-019/hw2-tool-boundary
reference/cldk_mcp_server.py (MCPServer, @mcp.tool, ToolError).

Runs as its own process (its own Deployment in the cluster) and serves MCP at
http://<host>:<port>/mcp. Locally, for example:
    env/bin/python agent/src/hw3/mcp_server.py --prepared-dir agent/prepared \
        --runs-dir agent/work/hw3/runs --host 127.0.0.1 --port 8000

The default host is 0.0.0.0 because other Pods cannot connect to 127.0.0.1.
Diagnostics go to stderr through `log`.

Model-facing tools: current_item, read, read_neighbors, classify,
read_packet, write_evidence. Host-only: set_alert, restore_packets. The host
filters them out of what it offers the model, and its dispatcher rejects a
model request naming either (line 183); the server itself still serves them,
because the host and staff call them directly.

At startup, before serving, main() creates the Backend, which verifies the
prepared inputs against manifest.json. On failure the server exits 1 with the
reason on stderr. Only on success does it open the port, so the Pod's TCP
readiness probe on the port also means the inputs passed verification.

Open design questions:
  - Which parts of a Backend result does the model see as tool content?
  - ok: False becomes a ToolError. How does the trace tell a refusal
    ("refused: ...") from an execution error ("error: ...")?
  - mcp.example.json passes separate corpus, queries, and manifests roots;
    Backend takes one prepared_dir. Which one changes for the sandbox layout?
"""

import argparse
import copy
import logging
import sys
from pathlib import Path
from typing import TypedDict

from pydantic import StrictInt

from mcp.server import MCPServer                       # the SDK's main server class
from mcp.server.mcpserver import Context               # the request's session, for per-session state
from mcp.server.mcpserver.exceptions import ToolError  # raised when a tool refuses

from api import Backend

log = logging.getLogger("isso-mcp")

mcp = MCPServer("isso")

# The server's verified Backend, created in main() before serving. Tools never
# use it directly: it is the template for each session's own Backend.
_backend: Backend | None = None

# One Backend per MCP session (one per host connection). Each holds its own
# run and current item, so two hosts on this server at once (for example two
# query-set runs) can never act on each other's item or write into each
# other's packets. A copy shares the template's verified, read-only inputs
# (candidates, chunks, queries) and starts with no run and no item, as a
# restarted server does: the host's refill (restore_packets, set_alert) sets
# both. Sessions are told apart by the mcp-session-id header, which this
# server assigns at initialize and checks on every later request (the SDK
# refuses an unknown one). Each copy is small: it holds only per-run and
# per-item fields of its own.
_sessions: dict[str, Backend] = {}


def forget_ended_sessions() -> None:
    """
    Drops the Backends of sessions the SDK has ended (a client DELETE, or its
    idle timeout), so a long-lived server does not keep one per connection
    forever. The SDK has no session-end callback; its session manager's table
    of live sessions (a private field, mcp pinned in requirements.lock) is the
    record. Called whenever a new session appears, which is when entries grow.
    """
    try:
        live = mcp.session_manager._server_instances
    except (AttributeError, RuntimeError):   # stdio: no session manager, one client
        return
    for session_id in [sid for sid in _sessions if sid not in live]:
        del _sessions[session_id]


def backend(ctx: Context) -> Backend:
    """The Backend of the session that sent this request."""
    session_id = (ctx.headers or {}).get("mcp-session-id", "no-session")   # no header: stdio, one client
    session_backend = _sessions.get(session_id)
    if session_backend is None:
        forget_ended_sessions()
        session_backend = copy.copy(_backend)
        session_backend.run_id, session_backend.evidence_dir = None, None
        session_backend._clear_item()   # fresh per-item fields, never the template's
        _sessions[session_id] = session_backend
    return session_backend

# --- Result shapes -----------------------------------------------------------------
# One TypedDict per tool result. The SDK turns a tool's return annotation into
# that tool's output schema in tools/list (brief line 175: result schemas for
# every tool) and checks each return value against it.

class Chunk(TypedDict):
    """One canonical passage, as HW1's generate_chunk builds it."""
    chunk_id: str
    text: str
    heading: str
    breadcrumb: list[str]
    audience: str


class ChunksResult(TypedDict):
    """read and read_neighbors. msg notes omitted out-of-scope neighbors."""
    msg: str
    chunks: list[Chunk]


class CurrentItemResult(TypedDict):
    question: str
    audience: str
    chunk_id: str
    candidate_ids: list[str]


class ClassifyResult(TypedDict):
    """A passed check only: the host decides whether to accept the label."""
    msg: str


class PacketItem(TypedDict):
    chunk_id: str
    quote: str
    source: str
    url: str


class Packet(TypedDict):
    query_id: str
    items: list[PacketItem]


class PacketResult(TypedDict):
    packet: Packet


class Checks(TypedDict):
    applies: bool
    current_item_only: bool
    grounded: bool


class EvidenceResult(TypedDict):
    """write_evidence. The host records diff and checks in the report."""
    msg: str
    item: PacketItem
    diff: str
    checks: Checks


class RestoreResult(TypedDict):
    """restore_packets, host-only."""
    msg: str
    run_id: str
    query_set: str
    query_ids: list[str]
    items: int


class AlertResult(TypedDict):
    """set_alert, host-only."""
    msg: str
    alert_id: str
    query_id: str
    chunk_id: str
    phase: str


def unwrap(result: dict, shape: type):
    """
    Turns a Backend result into a tool return value, or raises ToolError.

    Failure (ok is False): raises ToolError with the Backend's message, so its
    "refused:" or "error:" prefix reaches the host after the SDK's own
    "Error executing tool <name>: " prefix.

    Success: returns exactly the keys `shape` (a TypedDict) declares. `ok` and
    anything else the Backend returned are dropped, so the model sees only
    the declared result, and a key the Backend forgot fails loudly here.
    """
    if not result["ok"]:
        raise ToolError(result["msg"])

    missing = [key for key in shape.__annotations__ if key not in result]
    if missing:
        # A Backend/shape mismatch is a server bug, not the model's mistake:
        # a plain exception becomes the SDK's generic crash result and is
        # logged with its traceback on stderr.
        raise RuntimeError(f"{shape.__name__} result is missing {missing}")
    return {key: result[key] for key in shape.__annotations__}


# --- Host-only control ---------------------------------------------------------

@mcp.tool(description=(
    "HOST-ONLY control, never offered to the model. Selects the current item (an alert_id from the frozen candidate lists) and phase ('classify' or 'evidence'). Every other tool acts on the item set here. A refused call clears the current item."
))
def set_alert(alert_id: str, phase: str, ctx: Context) -> AlertResult:
    """Host-only: selects the current item and phase. Never offered to the model."""
    result = backend(ctx).set_alert(alert_id, phase)
    return unwrap(result, AlertResult)


class RestoreItem(TypedDict):
    """One accepted evidence item, with the question whose packet holds it."""
    query_id: str
    chunk_id: str
    quote: str
    source: str
    url: str


@mcp.tool(description=(
    "HOST-ONLY control, never offered to the model. Names the current run and "
    "rewrites every packet of its query set ('dev', 'heldout-a', or 'heldout-b') "
    "under <runs>/<run_id>/evidence/ from the accepted items: empty for a new run, "
    "the run's accepted state on a resume. Called at each start of a run and after "
    "a server restart, before any item. Clears the current item."
))
def restore_packets(run_id: str, query_set: str, items: list[RestoreItem], ctx: Context) -> RestoreResult:
    """Host-only: makes the run's packets equal its accepted state."""
    result = backend(ctx).restore_packets(query_set, run_id, [dict(i) for i in items])
    return unwrap(result, RestoreResult)


# --- Model-facing tools ----------------------------------------------------------

@mcp.tool(description=(
    "Show the passage you are judging: the question, its audience, the target chunk id, and the ids of the question's candidate passages."
))
def current_item(ctx: Context) -> CurrentItemResult:
    """The question, audience, target chunk ID, and the question's candidate IDs."""
    result = backend(ctx).current_item()
    return unwrap(result, CurrentItemResult)


@mcp.tool(description=(
    "Show one chunk: its text, heading, breadcrumb, and audience. Only the question's candidate chunks and their immediate neighbors can be read; any other id is refused."
))
def read(chunk_id: str, ctx: Context) -> ChunksResult:
    """Canonical text and metadata for an allowed chunk."""
    result = backend(ctx).read(chunk_id)
    return unwrap(result, ChunksResult)


@mcp.tool(description=(
    'Show the chunks just before and after a chunk on the same page, for context that was cut off. Only neighbors you are allowed to read are returned, and the result says if any were left out. Neighbors of a neighbor cannot be read.'
))
def read_neighbors(chunk_id: str, ctx: Context) -> ChunksResult:
    """The allowed frozen neighbors of an allowed chunk."""
    result = backend(ctx).read_neighbors(chunk_id)
    return unwrap(result, ChunksResult)


@mcp.tool(description=(
    'Hand in your judgment for the passage you are working on: label 1 if the target passage itself answers all or part of the question for its audience, 0 if not. The rationale is at most 600 characters. Evidence lists chunk ids you have read for this passage and must include the target. Only allowed in the classify phase.'
))
# StrictInt: the SDK validates arguments with pydantic, which would otherwise
# turn "1", 1.0, and True into 1 before the Backend sees them. The HW1
# contract (brief line 200) accepts only the integer 0 or 1.
def classify(label: StrictInt, rationale: str, evidence: list[str], ctx: Context) -> ClassifyResult:
    """Checks a proposed label; the host decides whether to accept it."""
    result = backend(ctx).classify(label, rationale, evidence)
    return unwrap(result, ClassifyResult)


@mcp.tool(description=(
    'Show the evidence already collected for this question. Only allowed in the evidence phase.'
))
def read_packet(ctx: Context) -> PacketResult:
    """The current question's evidence packet (evidence phase only)."""
    result = backend(ctx).read_packet()
    return unwrap(result, PacketResult)


@mcp.tool(description=(
    "Add one quote from the target passage to this question's evidence. The quote must be copied exactly, character for character, from the target passage's text, and be at most 600 characters. Source and URL are filled in for you. Only allowed in the evidence phase, once per passage."
))
def write_evidence(quote: str, ctx: Context) -> EvidenceResult:
    """Writes the current chunk's evidence item if every check passes (evidence phase only)."""
    result = backend(ctx).write_evidence(quote)
    return unwrap(result, EvidenceResult)


# --- Entry point -----------------------------------------------------------------

def main() -> None:
    global _backend
    parser = argparse.ArgumentParser(description="ISSO HW3 MCP server (streamable HTTP)")
    parser.add_argument("--prepared-dir", type=Path, required=True,
                        help="folder written by prepare.py: chunks.json, neighbors.json, <set>/...")
    parser.add_argument("--runs-dir", type=Path, required=True,
                        help="writable folder holding <run_id>/evidence/<query_id>.json packets")
    parser.add_argument("--host", default="0.0.0.0",
                        help="address to bind; 0.0.0.0 so other Pods can connect (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000,
                        help="port to listen on; the MCP endpoint is /mcp (default: 8000)")
    args = parser.parse_args()

    # Logs go to stderr, which kubectl logs shows.
    logging.basicConfig(stream=sys.stderr, level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    log.info("starting: prepared=%s runs=%s", args.prepared_dir, args.runs_dir)

    # Verify and load the inputs before serving: bad inputs stop the server
    # loudly instead of refusing every tool call later.
    _backend = Backend(prepared_dir=args.prepared_dir, runs_dir=args.runs_dir)
    if _backend.verification_error:
        sys.exit(_backend.verification_error)

    # The port opens only here, after verification: the TCP readiness probe
    # passes only for a server whose inputs match the manifest.
    mcp.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
