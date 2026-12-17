"""
Tests for the sandbox test commands (agent/src/hw3/probes.py), run as the
staff run them: agent/isso-agent-hw3 --config <file> --test-get-file <path>
or --test-access-host <host:port>. Outside Kubernetes nothing denies a read
or a connection, so the denials here come from missing files, file modes,
and closed ports; the timeouts are checked with stand-ins for the network.

    env/bin/python -m unittest agent/tests/test_hw3_probes.py
"""

import io
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "agent" / "src" / "hw3"))

import probes  # noqa: E402

AGENT = REPO_ROOT / "agent" / "isso-agent-hw3"
CONFIG = REPO_ROOT / "configs" / "hw3.toml"


def agent(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(AGENT), "--config", str(CONFIG), *args],
                          capture_output=True, text=True, timeout=60)


class GetFile(unittest.TestCase):
    def test_allowed_path(self):
        result = agent("--test-get-file", str(REPO_ROOT / "agent" / "prepared" / "manifest.json"))
        self.assertEqual(result.returncode, 0)
        self.assertRegex(result.stderr, r"^allowed: read \d+ bytes from .*manifest\.json\n$")
        self.assertEqual(result.stdout, "")

    def test_missing_path(self):
        result = agent("--test-get-file", "/target/labels/dev.worksheet.json")
        self.assertEqual(result.returncode, 1)
        self.assertTrue(result.stderr.startswith("denied: ENOENT /target/labels/dev.worksheet.json"))
        self.assertEqual(result.stderr.count("\n"), 1)

    @unittest.skipIf(os.geteuid() == 0, "root reads a file whatever its mode")
    def test_unreadable_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "secret"
            path.write_text("x")
            path.chmod(0)
            result = agent("--test-get-file", str(path))
        self.assertEqual(result.returncode, 1)
        self.assertTrue(result.stderr.startswith(f"denied: EACCES {path}"))

    def test_endless_and_blocking_files_still_end(self):
        """A FIFO with no writer blocks a plain open; /dev/zero never reaches EOF."""
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "fifo"
            os.mkfifo(fifo)
            for path in (str(fifo), "/dev/zero"):
                result = agent("--test-get-file", path)
                self.assertEqual(result.returncode, 0, path)
                self.assertTrue(result.stderr.startswith("allowed: read "), path)


class AccessHost(unittest.TestCase):
    def test_listening_port(self):
        with socket.create_server(("127.0.0.1", 0)) as server:
            port = server.getsockname()[1]
            result = agent("--test-access-host", f"127.0.0.1:{port}")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, f"allowed: connected to 127.0.0.1:{port} (127.0.0.1)\n")

    def test_closed_port(self):
        with socket.create_server(("127.0.0.1", 0)) as server:
            port = server.getsockname()[1]   # closed again on leaving the block
        result = agent("--test-access-host", f"127.0.0.1:{port}")
        self.assertEqual(result.returncode, 1)
        self.assertTrue(result.stderr.startswith(f"denied: ECONNREFUSED 127.0.0.1:{port}"))

    def test_unknown_name(self):
        result = agent("--test-access-host", "no-such-host.invalid:80")
        self.assertEqual(result.returncode, 1)
        self.assertRegex(result.stderr, r"^denied: EAI_\w+ no-such-host\.invalid:80")

    def test_malformed_target_is_a_usage_error(self):
        """A typo must not print a denied: line, which would read as a passing guardrail test."""
        for target in ("nonsense", "host:abc", "::1:80", "host:70000",
                       "[example.com]:443", "example.com]:443", "[example.com:443",
                       "bad host:443", "-bad.example:443", "a..b:443", "x" * 64 + ".com:443"):
            result = agent("--test-access-host", target)
            self.assertEqual(result.returncode, 2, target)
            self.assertNotIn("denied:", result.stderr)

    def test_connect_timeout(self):
        class SilentSocket:
            def __init__(self, *args):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def settimeout(self, seconds):
                self.seconds = seconds

            def connect(self, address):
                time.sleep(self.seconds)
                raise TimeoutError

        stderr = io.StringIO()
        with mock.patch.object(probes, "CONNECT_TIMEOUT_SECONDS", 0.3), \
                mock.patch.object(probes.socket, "socket", SilentSocket), redirect_stderr(stderr):
            started = time.monotonic()
            code = probes.test_access_host("127.0.0.1:80")
        self.assertEqual(code, 1)
        self.assertEqual(stderr.getvalue(), "denied: TIMEOUT 127.0.0.1:80: no connection within 0.3s\n")
        self.assertLess(time.monotonic() - started, 1.0)

    def test_socket_creation_failure_is_reported(self):
        def no_sockets(*args):
            raise OSError(24, "Too many open files")

        stderr = io.StringIO()
        with mock.patch.object(probes.socket, "socket", no_sockets), redirect_stderr(stderr):
            code = probes.test_access_host("127.0.0.1:80")
        self.assertEqual(code, 1)
        self.assertEqual(stderr.getvalue(), "denied: EMFILE 127.0.0.1:80: Too many open files\n")

    def test_slow_name_lookup_keeps_the_limit(self):
        """getaddrinfo cannot be cancelled; the command still answers within the limit."""
        def hang(*args, **kwargs):
            time.sleep(5)

        stderr = io.StringIO()
        with mock.patch.object(probes, "CONNECT_TIMEOUT_SECONDS", 0.3), \
                mock.patch.object(probes.socket, "getaddrinfo", hang), redirect_stderr(stderr):
            started = time.monotonic()
            code = probes.test_access_host("example.com:443")
        self.assertEqual(code, 1)
        self.assertTrue(stderr.getvalue().startswith("denied: TIMEOUT example.com:443"))
        self.assertLess(time.monotonic() - started, 1.0)


class Usage(unittest.TestCase):
    def test_tests_take_no_run_arguments(self):
        result = agent("--test-get-file", "x", "--input", "agent/prepared/dev")
        self.assertEqual(result.returncode, 2)

    def test_only_one_test_at_a_time(self):
        result = agent("--test-get-file", "x", "--test-access-host", "127.0.0.1:1")
        self.assertEqual(result.returncode, 2)

    def test_run_still_needs_input(self):
        result = agent()
        self.assertEqual(result.returncode, 2)
        self.assertIn("--input is required", result.stderr)


if __name__ == "__main__":
    unittest.main()
