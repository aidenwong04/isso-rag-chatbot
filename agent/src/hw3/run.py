"""
run - runs the HW3 graph for one run ID, from its start or from its last
checkpoint, as src/hw1/run.py.

Async, because the MCP client is: the graph runs with astream inside the
CLI's open MCP session. Each start of the process is one attempt of the run
(HW3 trace invariant 7). At each start, the runner reads the run's last
checkpoint and does one of three things:

  no checkpoint       a new run: the graph starts from its first node
  unfinished          a resume: the server gets the run's accepted packets
                      (from Postgres) and current item back, and the graph
                      continues from the checkpoint. Work after it can repeat,
                      except settled items: the results table keeps them.
  finished            nothing to run: only a run killed after its last
                      checkpoint but before finalize still needs finalize

Every attempt writes a resume event first. Only an attempt that ends the run
writes ledger.jsonl (exported from Postgres), the report, and the one
terminal event; an attempt that fails (for
example, Postgres or the MCP server unreachable) re-raises without them, so
the process exits non-zero and Kubernetes starts the next attempt.
"""

import json

from agents import successful_reads
from report import finalize
from state import RunContext

# Supersteps per model call (guard, model, dispatcher, next_alert), doubled
# for margin so max_steps always ends the run before LangGraph's own limit.
SUPERSTEPS_PER_MODEL_CALL = 10


def next_alert_id(state: dict, candidates: list[dict], settled: dict) -> str | None:
    """
    The item the run works on next: the current one, else the first one that
    is unfinished. Finished means settled in the checkpoint or in the results
    table (an attempt can settle an item and die before its checkpoint).
    """
    done = set(state.get("evidence_updates", {})) | set(settled)
    current = state.get("current_alert_id")
    if current and current not in done:
        return current
    return next((c["alert_id"] for c in candidates if c["alert_id"] not in done), None)


async def restore_server(state: dict, context: RunContext) -> None:
    """
    Puts the MCP server back where the run is: the run's accepted packets
    from Postgres (packet_items), then the current item and phase from the
    checkpoint, unless that item is already settled. A restarted server knows
    none of this, and the agent process may have died mid-item.
    """
    controller = context.agent.controller
    alert_id = state.get("current_alert_id")
    if alert_id and alert_id not in state.get("evidence_updates", {}) and alert_id not in context.store.settled:
        controller.alert_id = alert_id
        controller.phases = ["classify", "evidence"] if state.get("phase") == "evidence" else ["classify"]
        controller.reads = successful_reads(state.get("message_history", []))
    # The same refill as after an MCP server restart: packets, item, reads.
    await controller.refill()


async def run(app, context: RunContext) -> str:
    """
    context must already hold the run's Tracer, MCP session, and model client.
    run() owns closing the tracer.
    """
    tracer = context.tracer
    # The run ID is the checkpoint thread, so every restart of the same run
    # reads and writes the same checkpoints.
    config = {"recursion_limit": SUPERSTEPS_PER_MODEL_CALL * context.max_steps + 100,
              "configurable": {"thread_id": context.run_id}}
    try:
        snapshot = await app.aget_state(config)
        new_run = snapshot.created_at is None           # no checkpoint for this thread yet
        finished = not new_run and snapshot.next == ()  # the graph already reached its end
        state = dict(snapshot.values)
        with open(context.input_dir / "candidates.json", encoding="utf-8") as f:
            candidates = json.load(f)

        if finished and tracer.terminated:
            # Finished and finalized before: nothing to add to the trace or report.
            return state.get("terminal_status") or "completed"

        # A kill can land after a call_finished row is committed but before
        # its model_call event is written. The event belongs to the killed
        # attempt, so it is written now, before this attempt's resume event:
        # every call_finished row then has its model_call event.
        for call_id, alert_id, usage in await context.ledger.finished_calls():
            if call_id not in tracer.call_ids:
                tracer.emit("model_call", alert_id=alert_id, role="agent", model=context.model,
                            call_id=call_id, usage=usage, recovered_from="ledger")
        await context.ledger.begin_attempt(tracer.attempts + 1)
        await context.store.load()
        # From here on, a restarted MCP server is refilled with this run's
        # packets and current item before the failed call is retried.
        controller = context.agent.controller
        controller.track_run(context.run_id, context.query_set, context.store.packet_items)
        controller.link.on_reconnect = lambda attempts, waited: tracer.emit(
            "state_change", alert_id=controller.alert_id, node="mcp_reconnect",
            reconnect_attempts=attempts, waited_s=round(waited, 1), restored_phases=list(controller.phases))
        # The same for Postgres: a restart is waited out inside the failed
        # read or write (pg.py), and the trace records each reconnect.
        context.ledger.pg.on_reconnect = lambda attempts, waited: tracer.emit(
            "state_change", alert_id=controller.alert_id, node="postgres_reconnect",
            reconnect_attempts=attempts, waited_s=round(waited, 1))
        tracer.emit("resume", attempt=tracer.attempts + 1,
                    checkpoint_id=None if new_run else snapshot.config["configurable"]["checkpoint_id"],
                    next_alert_id=None if finished else next_alert_id(state, candidates, context.store.settled))

        last_state = state
        if not finished:
            if not new_run:
                await restore_server(state, context)
            # durability="sync": each step's checkpoint is written before the
            # next step starts, so a kill never loses a finished step (and
            # never repeats its model call). None continues from the checkpoint.
            async for last_state in app.astream({} if new_run else None, context=context,
                                                stream_mode="values", config=config, durability="sync"):
                pass

        terminal_status = last_state.get("terminal_status") or "crashed"
        # No model call comes after this, so the export holds the whole ledger.
        await context.ledger.export(context.output_dir / "ledger.jsonl")
        await finalize(last_state, terminal_status, context)
        return terminal_status
    finally:
        tracer.close()
