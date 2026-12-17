"""
probes - the two sandbox test commands (brief section "Test commands").

    agent/isso-agent-hw3 --config configs/hw3.toml --test-get-file /target/labels/dev.worksheet.json
    agent/isso-agent-hw3 --config configs/hw3.toml --test-access-host example.com:443

Each command really tries the action and reports what the kernel and the
network did. Neither checks an allowlist of its own: a denial must come from
the Pod (no mount, read-only mount, UID) or the NetworkPolicy, so a mistake in
the manifests shows up as "allowed:" instead of being hidden by the agent.

Output: one line on standard error, "denied: <ERRNO or TIMEOUT> <detail>"
with exit code 1, or "allowed: <detail>" with exit code 0. No model call, no
Postgres write, no MCP call.
"""

import errno
import ipaddress
import os
import re
import socket
import sys
import threading
import time

# The brief's connect timeout for --test-access-host. It bounds the whole
# attempt, name lookup included, so the command never hangs silently.
CONNECT_TIMEOUT_SECONDS = 5.0

# --test-get-file reads at most this much: enough to show the file is
# readable, and an endless file (/dev/zero) still ends the command.
READ_LIMIT_BYTES = 64 * 1024


def denied(code: str, detail: str) -> int:
    print(f"denied: {code} {detail}", file=sys.stderr)
    return 1


def allowed(detail: str) -> int:
    print(f"allowed: {detail}", file=sys.stderr)
    return 0


def errno_name(e: OSError) -> str:
    """ENOENT, EACCES, ... for an OSError; its class name when it has no errno."""
    return errno.errorcode.get(e.errno, type(e).__name__) if e.errno is not None else type(e).__name__


def test_get_file(path: str) -> int:
    """
    Opens path for reading and reads once, up to READ_LIMIT_BYTES; reports the
    kernel's answer. O_NONBLOCK keeps a FIFO with no writer from blocking the
    open or the read (a regular file ignores it), so the command always ends.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY)
        try:
            size = len(os.read(fd, READ_LIMIT_BYTES))
        finally:
            os.close(fd)
    except OSError as e:
        return denied(errno_name(e), f"{path}: {e.strerror or e}")
    return allowed(f"read {size} bytes from {path}")


# A DNS name (RFC 1123 labels, optional trailing dot), which also matches an
# IPv4 address. Checked before any lookup, so a typo is a usage error.
HOST_NAME = re.compile(r"(?!-)[A-Za-z0-9-]{1,63}(?<!-)(\.(?!-)[A-Za-z0-9-]{1,63}(?<!-))*\.?")


def parse_target(target: str) -> tuple[str, int]:
    """host:port, or [v6-address]:port. Raises ValueError."""
    host, sep, port = target.rpartition(":")
    if not sep or not host:
        raise ValueError(f"expected host:port, got {target!r}")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
        try:
            ipaddress.IPv6Address(host)
        except ValueError:
            raise ValueError(f"[{host}] is not an IPv6 address; brackets are only for one") from None
    elif "[" in host or "]" in host:
        raise ValueError(f"unmatched bracket in {host!r}")
    elif ":" in host:
        raise ValueError(f"write an IPv6 address in brackets, as [{host}]:{port}")
    elif not HOST_NAME.fullmatch(host) or len(host.rstrip(".")) > 253:
        raise ValueError(f"{host!r} is not a host name or IPv4 address")
    if not port.isdigit():
        raise ValueError(f"port {port!r} is not a number")
    port_number = int(port)
    if not 0 < port_number < 65536:
        raise ValueError(f"port {port_number} is out of range")
    return host, port_number


def resolve(host: str, port: int, timeout: float) -> list[tuple]:
    """
    getaddrinfo with a time limit. getaddrinfo cannot be cancelled, so it runs
    in a daemon thread that is left behind (and dies with the process) if it
    does not answer in time. Raises TimeoutError or socket.gaierror.
    """
    result: dict = {}

    def lookup():
        try:
            result["addresses"] = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except BaseException as e:   # handed to the caller's thread
            result["error"] = e

    thread = threading.Thread(target=lookup, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise TimeoutError(f"name lookup for {host} gave no answer")
    if "error" in result:
        raise result["error"]
    return result["addresses"]


def gaierror_name(e: socket.gaierror) -> str:
    """EAI_NONAME, EAI_AGAIN, ... for a name lookup error."""
    for name in dir(socket):
        if name.startswith("EAI_") and getattr(socket, name) == e.errno:
            return name
    return "EAI_FAIL"


def test_access_host(target: str) -> int:
    """
    Opens a TCP connection to host:port within CONNECT_TIMEOUT_SECONDS for
    the whole attempt (lookup and every address tried), then closes it.
    """
    host, port = parse_target(target)   # cli.py has rejected a malformed target
    deadline = time.monotonic() + CONNECT_TIMEOUT_SECONDS
    timed_out = f"{target}: no connection within {CONNECT_TIMEOUT_SECONDS:g}s"
    try:
        addresses = resolve(host, port, CONNECT_TIMEOUT_SECONDS)
    except TimeoutError:
        return denied("TIMEOUT", timed_out)
    except socket.gaierror as e:
        return denied(gaierror_name(e), f"{target}: name lookup failed: {e.strerror or e}")

    last_error: OSError | None = None
    for family, kind, proto, _, address in addresses:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            with socket.socket(family, kind, proto) as sock:
                sock.settimeout(remaining)
                sock.connect(address)
        except (TimeoutError, socket.timeout):
            last_error = None   # a timeout ends the attempt; the deadline has passed
            break
        except OSError as e:     # refused, unreachable, or no socket at all
            last_error = e
            continue
        return allowed(f"connected to {target} ({address[0]})")
    if last_error is not None:
        return denied(errno_name(last_error), f"{target}: {last_error.strerror or last_error}")
    return denied("TIMEOUT", timed_out)
