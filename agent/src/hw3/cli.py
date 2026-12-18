"""
cli - the HW3 agent's command line (copied from HW2; MCP agent only).

    agent/isso-agent-hw3 --input agent/prepared/dev --output agent/runs/hw3-dev \
        --config configs/hw3.toml
    agent/isso-agent-hw3 --config configs/hw3.toml --test-get-file <path>
    agent/isso-agent-hw3 --config configs/hw3.toml --test-access-host <host:port>

The two test commands are sandbox checks (probes.py): they validate the
config, try one action, and exit; no model, Postgres, or MCP call.

--input is a prepared query set folder (<prepared>/<set>). The host reads only
its candidates.json (IDs) and the frozen manifest's hash and corpus version,
the control metadata it needs (brief line 152); passages, questions, and
packets reach it only through the server's tools.

Startup, in order: validate the config against schemas/hw3/config.schema.json
(the brief's schema); check the input against [scan]; connect to the
already running MCP server at [mcp] url over streamable HTTP; initialize;
discover its tools with tools/list; offer the model every tool except the
host-only controls; open the Postgres checkpointer ([postgres], password from
the environment); run the graph inside the open session.
Writes report.json and trace.jsonl into --output.

Exit status 0 for every planned ending (completed, budget_exhausted,
max_steps); a crash re-raises.
"""

import argparse
import asyncio
import hashlib
import json
import os
import sys
import tomllib
from pathlib import Path

from dotenv import load_dotenv
from jsonschema import Draft202012Validator
from psycopg.conninfo import make_conninfo

from graph import build_graph
from mcp_link import MCPLink
from pg import Postgres
from ledger import Ledger, create_table as create_ledger_table
from store import Store, create_tables as create_store_tables
from agents import HOST_ONLY, MCPAgent
import probes
from api import load_overlay
from run import run
from state import RunContext
from tracer import Tracer

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_SCHEMA = REPO_ROOT / "agent" / "schemas" / "hw3" / "config.schema.json"
RUNS_DIR = REPO_ROOT / "agent" / "runs"
QUERY_SETS = ("dev", "heldout-a", "heldout-b")

# Refused classify proposals allowed per item, as in HW1. Overridable with
# [budget] classify_attempts (the config schema allows extra settings).
DEFAULT_CLASSIFY_ATTEMPTS = 3


def load_config(path: Path) -> dict:
    """The parsed config, or exits listing every schema problem."""
    try:
        with open(path, "rb") as f:
            config = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as e:
        sys.exit(f"config {path}: {e}")

    schema = json.loads(CONFIG_SCHEMA.read_text(encoding="utf-8"))
    problems = [f"{'/'.join(map(str, e.absolute_path)) or '(top)'}: {e.message}"
                for e in Draft202012Validator(schema).iter_errors(config)]
    if problems:
        sys.exit(f"config {path}:\n  " + "\n  ".join(problems))
    return config

def default_model_client(config: dict):
    """
    The client for the OpenAI-compatible endpoint at model.base_url, with the
    key from the environment variable that model.api_key_var names (in the
    cluster, a Secret sets it; locally, the shell or the repository's .env).
    """
    from openai import AsyncOpenAI
    load_dotenv(REPO_ROOT / ".env")
    settings = config["model"]
    api_key = os.environ.get(settings["api_key_var"])
    if not api_key:
        sys.exit(f"model.api_key_var: the environment variable {settings['api_key_var']} is not set")
    return AsyncOpenAI(base_url=settings["base_url"], api_key=api_key)


def postgres_conninfo(config: dict) -> str:
    """
    The Postgres connection string for [postgres]: host, port, database, and
    user from the config, and the password from the environment variable that
    password_var names (in the cluster, a Secret sets it). Never logged or
    printed, because it holds the password. make_conninfo quotes each value,
    so a password with spaces or symbols cannot break the string.
    """
    settings = config["postgres"]
    password = os.environ.get(settings["password_var"])
    if not password:
        sys.exit(f"[postgres] password_var: the environment variable {settings['password_var']} is not set")
    return make_conninfo(host=settings["host"], port=settings["port"], dbname=settings["database"],
                         user=settings["user"], password=password)


async def run_agent(input_dir: Path, output_dir: Path, config_path: Path,
                    model_client=None) -> str:
    config = load_config(config_path)

    query_set = input_dir.name
    if query_set not in QUERY_SETS or not (input_dir / "candidates.json").is_file():
        sys.exit(f"--input {input_dir}: expected a prepared query set folder ({', '.join(QUERY_SETS)}) "
                 "holding candidates.json")
    # [scan] selects the query set of the run; the input must be that set.
    if query_set != config["scan"]["query_set"]:
        sys.exit(f"--input {input_dir}: the config's [scan] query_set is {config['scan']['query_set']!r}")
    manifest_path = input_dir.parent / "manifest.json"
    if not manifest_path.is_file():
        sys.exit(f"--input {input_dir}: no manifest.json next to it")
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    manifest_version = json.loads(manifest_path.read_text(encoding="utf-8")).get("corpus_version")
    if manifest_version != config["scan"]["corpus_version"]:
        sys.exit(f"[scan] corpus_version {config['scan']['corpus_version']} does not match the "
                 f"manifest's {manifest_version}")

    # The injection experiment (brief 6.2), enabled only by [experiment]
    # injection_overlay; its hash is recorded in the trace and the report.
    overlay_setting = config.get("experiment", {}).get("injection_overlay")
    overlay = None
    if overlay_setting:
        try:
            overlay = load_overlay(REPO_ROOT / overlay_setting)
        except (OSError, ValueError) as e:
            sys.exit(f"[experiment] injection_overlay: {e}")

    model_client = model_client or default_model_client(config)
    output_dir.mkdir(parents=True, exist_ok=True)

    def context_for(agent, ledger: Ledger, store: Store) -> RunContext:
        budget = config["budget"]
        return RunContext(
            input_dir=input_dir,
            output_dir=output_dir,
            query_set=query_set,
            run_id=config["run"]["id"],
            manifest_sha256=manifest_sha256,
            k=config["scan"]["k"],
            model=config["model"]["name"],
            temperature=config["model"].get("temperature", 0),
            token_budget=budget["max_tokens"],
            output_allowance=budget["output_allowance"],
            max_steps=budget["max_steps"],
            no_progress_limit=budget["no_progress_limit"],
            classify_attempts=budget.get("classify_attempts", DEFAULT_CLASSIFY_ATTEMPTS),
            overlay=overlay,
            agent=agent,
            model_client=model_client,
            tracer=Tracer(output_dir / "trace.jsonl", config["run"]["id"]),
            ledger=ledger,
            store=store,
        )

    # Read the password before connecting to anything, so a missing one fails at once.
    conninfo = postgres_conninfo(config)
    server_name = "isso"
    url = config["mcp"]["url"]
    # The link survives an MCP server restart: it reconnects, refills the
    # server, and retries the call (mcp_link.py).
    async with MCPLink(url) as link:
        listed = (await link.list_tools()).tools
        missing = HOST_ONLY - {t.name for t in listed}
        if missing:
            sys.exit(f"server {server_name!r} does not offer the host-only controls {sorted(missing)}")
        # The model sees every discovered tool except the host-only controls (brief line 147).
        agent = MCPAgent(link, server_name, listed)
        # The checkpoints, ledger, results and packet items go to Postgres
        # (pg.py): two connections, the checkpoint saver's and the one the
        # ledger and store share, so their writes never share a transaction.
        # If Postgres restarts, every read and write waits for it and is
        # repeated (up to pg.OUTAGE_LIMIT_SECONDS; then the process exits and
        # the restart takes over). setup() and the CREATE ... IF NOT EXISTS
        # statements make the tables if they do not exist yet; they are safe
        # at every start.
        async with Postgres(conninfo) as pg:
            await pg.saver.setup()
            await pg.run(lambda: create_ledger_table(pg.db))
            await pg.run(lambda: create_store_tables(pg.db))
            ledger = Ledger(pg, config["run"]["id"])
            store = Store(pg, config["run"]["id"])
            return await run(build_graph(pg.saver), context_for(agent, ledger, store))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", type=Path, help="prepared query set folder, e.g. agent/prepared/dev")
    parser.add_argument("--output", type=Path,
                        help="folder for report.json and trace.jsonl (default: agent/runs/hw3-<config>-<set>)")
    parser.add_argument("--config", type=Path, required=True, help="TOML config, e.g. configs/hw3.toml")
    tests = parser.add_mutually_exclusive_group()
    tests.add_argument("--test-get-file", metavar="PATH",
                       help="sandbox test: read PATH; prints denied:/allowed: (no run)")
    tests.add_argument("--test-access-host", metavar="HOST:PORT",
                       help=f"sandbox test: connect to HOST:PORT within {probes.CONNECT_TIMEOUT_SECONDS:g}s; "
                            "prints denied:/allowed: (no run)")
    args = parser.parse_args()

    if args.test_get_file is not None or args.test_access_host is not None:
        if args.input is not None or args.output is not None:
            parser.error("--test-get-file and --test-access-host take no --input or --output")
        if args.test_access_host is not None:
            try:
                probes.parse_target(args.test_access_host)
            except ValueError as e:
                parser.error(f"--test-access-host: {e}")
        load_config(args.config)
        if args.test_get_file is not None:
            sys.exit(probes.test_get_file(args.test_get_file))
        sys.exit(probes.test_access_host(args.test_access_host))

    if args.input is None:
        parser.error("--input is required for a run")
    output = args.output or RUNS_DIR / f"hw3-{args.config.stem}-{args.input.name}"

    status = asyncio.run(run_agent(args.input, output, args.config))
    print(f"{status}: {output / 'report.json'}, {output / 'trace.jsonl'}")


if __name__ == "__main__":
    main()
