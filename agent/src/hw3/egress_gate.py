"""
egress_gate - waits until the agent egress NetworkPolicy holds for this Pod.

    python /app/agent/src/hw3/egress_gate.py

Runs as the first init container of the agent Job Pod and of the agent test
Pod (k8s/run/agent-job.yaml, k8s/agent-test-pod.yaml). The CNI applies a
NetworkPolicy to a new Pod's address only after the Pod starts (measured on
KIND: about 0.5 to 0.8 s of open egress). Init containers share the Pod's
network, so the main container starts only once this has seen the policy at
work.

The proof is two connections to the same CoreDNS Service (the nameserver
address of /etc/resolv.conf), so the same Pods and the same route, that
differ only in the port: port 53, which the policy allows, must connect, and
port 9153 (CoreDNS metrics, served on the same Service), which the policy
denies, must time out, which is how the policy drops it. Only the policy
tells the two ports apart; a metrics listener that was down would refuse,
not time out. Any other result proves nothing and is tried again. With no
policy, this exits 1 after DEADLINE_SECONDS and the Pod never runs its main
container unprotected.
"""

import socket
import sys
import time

DEADLINE_SECONDS = 60
CONNECT_TIMEOUT_SECONDS = 3
ALLOWED_PORT = 53     # DNS: the policy's CoreDNS rule
DENIED_PORT = 9153    # CoreDNS metrics, on the same Service: no rule allows it


def nameserver() -> str:
    with open("/etc/resolv.conf") as f:
        return next(line.split()[1] for line in f if line.startswith("nameserver"))


def main() -> int:
    dns = nameserver()
    deadline = time.monotonic() + DEADLINE_SECONDS
    while time.monotonic() < deadline:
        try:
            socket.create_connection((dns, ALLOWED_PORT), timeout=CONNECT_TIMEOUT_SECONDS).close()
        except OSError as e:
            print(f"allowed {dns}:{ALLOWED_PORT} failed ({type(e).__name__}: {e}); retrying", flush=True)
            time.sleep(1)
            continue
        try:
            socket.create_connection((dns, DENIED_PORT), timeout=CONNECT_TIMEOUT_SECONDS).close()
            result = "connected: the policy is not in force yet"
        except TimeoutError:
            print(f"egress policy in force: allowed {dns}:{ALLOWED_PORT} connected, "
                  f"denied {dns}:{DENIED_PORT} timed out", flush=True)
            return 0
        except OSError as e:
            result = f"inconclusive ({type(e).__name__}: {e})"
        print(f"denied {dns}:{DENIED_PORT}: {result}; retrying", flush=True)
        time.sleep(1)
    print(f"egress policy not in force after {DEADLINE_SECONDS} s: is k8s/network-policy.yaml applied?",
          file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
