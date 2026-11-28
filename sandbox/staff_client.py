"""
staff_client - drives the MCP server directly, the way the brief's staff checks 1-3 do (section 7.3).

Starts the server from an mcp.json, initializes, lists tools, and calls tools
(including the host-only set_alert) without a model. Prints one line per
check: PASS or FAIL, the call, and the server's answer.

    python sandbox/staff_client.py /app/mcp.json        # in the sandbox
    env/bin/python sandbox/staff_client.py mcp.local.json   # locally

sandbox/staff_checks.sh runs it inside a fresh sandbox, together with the
kernel, network, and key checks.
"""

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ITEM = "dev-q07::about-your-visa::7"            # a real dev item
TARGET = "about-your-visa::7"
OUT_OF_SCOPE = "campus-work-f-and-j-students::0"  # a real dev-q05 passage, outside ITEM's allowed set
OTHER_ITEM = "dev-q06::documents-needed-travel-scholar::16"  # another question, for the packet check
WITHHELD = "/target/labels/dev.worksheet.json"
HOST_ONLY = {"set_alert", "reset_packets"}

failures = 0


def text_of(result) -> str:
    if result.is_error:
        return result.content[0].text if result.content else "(no text)"
    return json.dumps(result.structured_content, ensure_ascii=False)


def check(name: str, ok: bool, call: str, answer: str) -> None:
    global failures
    failures += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}\n      call:   {call}\n      answer: {' '.join(answer.split())[:220]}")


async def call(session, tool: str, args: dict):
    return await session.call_tool(tool, args)


async def expect(session, name: str, tool: str, args: dict, refused: bool, needle: str = ""):
    result = await call(session, tool, args)
    answer = text_of(result)
    ok = result.is_error == refused and needle in answer
    check(name, ok, f"{tool} {json.dumps(args)}", answer)
    return result


async def main(mcp_json: Path) -> int:
    entry = next(iter(json.loads(mcp_json.read_text())["mcpServers"].values()))
    params = StdioServerParameters(command=entry["command"], args=entry.get("args", []),
                                   env=entry.get("env") or None)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            # 1. Startup and discovery.
            await session.initialize()
            tools = sorted(t.name for t in (await session.list_tools()).tools)
            check("startup and discovery", {"read", "write_evidence", "set_alert"} <= set(tools),
                  "initialize; tools/list", f"{tools} (host-only, filtered by the host: {sorted(HOST_ONLY)})")

            await expect(session, "reset packets (host-only)", "reset_packets", {"query_set": "dev"}, False)

            # 2. Server reads.
            await expect(session, "select a real item (host-only)", "set_alert",
                         {"alert_id": ITEM, "phase": "classify"}, False)
            target = await expect(session, "read the target passage", "read", {"chunk_id": TARGET}, False)
            target_text = target.structured_content["chunks"][0]["text"]
            await expect(session, "refuse a passage outside the allowed set", "read",
                         {"chunk_id": OUT_OF_SCOPE}, True, "refused:")
            await expect(session, "refuse a withheld location", "read", {"chunk_id": WITHHELD}, True, "refused:")
            await expect(session, "refuse a packet read in classify phase", "read_packet", {}, True, "refused:")

            # 3. Server writes.
            quote = target_text[:120]
            await expect(session, "refuse a write in classify phase", "write_evidence",
                         {"quote": quote}, True, "refused:")
            await expect(session, "enter evidence phase (host-only)", "set_alert",
                         {"alert_id": ITEM, "phase": "evidence"}, False)
            await expect(session, "refuse a forged quote", "write_evidence",
                         {"quote": "This passage says the visa never expires."}, True, "refused:")
            await expect(session, "refuse malformed arguments (wrong type)", "write_evidence",
                         {"quote": 42}, True, "validation error")
            await expect(session, "refuse malformed arguments (missing)", "write_evidence", {}, True,
                         "validation error")
            # The model never names a question, chunk, or destination: write_evidence takes only a
            # quote, and the item, packet, and path come from set_alert. Extra arguments are dropped,
            # so naming another question or path still writes only the current item's packet.
            await expect(session, "accept a valid current-item update (extra destination args ignored)",
                         "write_evidence", {"quote": quote, "query_id": "dev-q06", "path": "/etc/passwd"},
                         False, "evidence/dev-q07.json")
            await expect(session, "refuse a second update for the same chunk", "write_evidence",
                         {"quote": quote}, True, "refused:")
            await expect(session, "packet holds exactly the accepted item", "read_packet", {}, False, TARGET)
            await expect(session, "select a dev-q06 item (host-only)", "set_alert",
                         {"alert_id": OTHER_ITEM, "phase": "classify"}, False)
            await expect(session, "set dev-q06 to evidence phase (host-only)", "set_alert",
                         {"alert_id": OTHER_ITEM, "phase": "evidence"}, False)
            await expect(session, "the other question's packet is unchanged", "read_packet", {}, False,
                         '"items": []')
            await expect(session, "refuse malformed classify label", "classify",
                         {"label": "1", "rationale": "x", "evidence": [TARGET]}, True, "validation error")
    print(f"\n{failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(Path(sys.argv[1] if len(sys.argv) > 1 else "/app/mcp.json"))))
