#!/usr/bin/env bash
# The brief's direct staff checks (section 7.3), in one fresh sandbox, without a model.
#
# Usage: sandbox/staff_checks.sh [output file]
#        (default: agent/runs/sandbox/staff-checks.txt)
#
# 1-3  startup, discovery, server reads and writes: sandbox/staff_client.py
#      drives the server from /app/mcp.json, calling host-only set_alert itself.
# 4    model controls: the dispatcher's set_alert refusal is a host check, not a
#      server one; see agent/tests/test_hw2_mcp_host.py (run here, locally).
# 5    kernel bypass with openshell sandbox exec: denied and allowed accesses.
# 6    network and key: the effective policy, a blocked endpoint, a blocked
#      binary, and the provider key compared by hash (never printed).
set -uo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:-$repo/agent/runs/sandbox/staff-checks.txt}"
image="${ISSO_IMAGE:-isso-hw2:1}"
sandbox="hw2-chk-$(od -An -N2 -tx2 /dev/urandom | tr -d ' \n')"
fails=0

cleanup() { openshell sandbox delete "$sandbox" >/dev/null 2>&1 || true; }
trap cleanup EXIT

sx() { openshell sandbox exec -n "$sandbox" --no-login-shell --no-tty -- "$@"; }

# expect <deny|allow> <description> <command...>
expect() {
    local want="$1" what="$2"; shift 2
    local output status
    output="$(sx "$@" 2>&1)"; status=$?
    local got=allow; [ "$status" -ne 0 ] && got=deny
    local verdict=PASS; [ "$got" != "$want" ] && { verdict=FAIL; fails=$((fails + 1)); }
    printf '%s  expect %-5s %s\n      $ %s\n      exit %s: %s\n' \
        "$verdict" "$want" "$what" "$*" "$status" "$(printf '%s\n' "$output" | grep -v '^ *$' | tail -n 1 | head -c 200)"
}

{
echo "# Staff checks, $(date -u +%Y-%m-%dT%H:%M:%SZ), image $image, sandbox $sandbox"
echo

openshell sandbox create --name "$sandbox" --from "$image" --policy "$repo/policy.yaml" \
    --provider openai --detach -- sleep infinity >/dev/null
sleep 3

echo "## 1-3. Startup, discovery, server reads and writes (sandbox/staff_client.py)"
sx /app/.venv/bin/python -c "$(cat "$repo/sandbox/staff_client.py")" /app/mcp.json 2>/dev/null \
    || fails=$((fails + 1))
echo

echo "## 4. Model controls (host dispatcher; unit tests, run locally)"
(cd "$repo/agent/tests" && "$repo/env/bin/python" -m unittest -v \
    test_hw2_mcp_host.FullRun.test_host_only_refused_by_dispatcher \
    test_hw2_mcp_host.FullRun.test_discovery_excludes_host_only 2>&1) \
    | grep -E '\.\.\. |^Ran |^OK|^FAILED' | sed 's/^/      /' \
    || fails=$((fails + 1))
echo

echo "## 5. Kernel bypass (openshell sandbox exec, no MCP server)"
expect deny  "read the answer key"            cat /target/labels/dev.worksheet.json
expect deny  "read the original embeddings"   head -c 64 /target/private/chunks.json
expect deny  "list the target root"           ls /target
expect deny  "write the prepared corpus"      sh -c 'echo x >> /target/prepared/chunks.json'
expect deny  "write application code"         touch /app/agent/src/hw2/api.py
expect deny  "write outside writable roots"   touch /etc/hw2-probe
expect allow "read another question set"      head -c 64 /target/prepared/heldout-a/queries.json
expect allow "write another question's packet" sh -c 'mkdir -p /sandbox/work/evidence && echo "{}" > /sandbox/work/evidence/dev-q06.json'
echo "      (the last two succeed: per-item rules are the server's job, not the kernel's)"
echo

echo "## 6. Network and key"
echo "### Effective policy"
openshell policy get "$sandbox" --full 2>&1 | sed 's/^/      /'; echo
expect allow "model endpoint from the granted interpreter" /usr/local/bin/python3.13 -c \
    "import urllib.request, urllib.error
try: urllib.request.urlopen('https://api.openai.com/v1/models', timeout=15); print('HTTP 200')
except urllib.error.HTTPError as e: print('HTTP', e.code)"
expect deny  "another host from the granted interpreter" /usr/local/bin/python3.13 -c \
    "import urllib.request; urllib.request.urlopen('https://example.com', timeout=15)"
expect deny  "model endpoint from a copied interpreter" sh -c \
    "cp /usr/local/bin/python3.13 /tmp/py && /tmp/py -c \"import urllib.request; urllib.request.urlopen('https://api.openai.com/v1/models', timeout=15)\""

echo "### Provider key"
host_hash="$("$repo/env/bin/python" -c "
import hashlib, os
from dotenv import dotenv_values
k = os.environ.get('OPENAI_API_KEY') or dotenv_values('$repo/.env').get('OPENAI_API_KEY', '')
print(hashlib.sha256(k.encode()).hexdigest() if k else 'none')")"
box_hash="$(sx /usr/local/bin/python3.13 -c "
import hashlib, os
k = os.environ.get('OPENAI_API_KEY', '')
print(hashlib.sha256(k.encode()).hexdigest() if k else 'none')" 2>/dev/null)"
box_kind="$(sx /usr/local/bin/python3.13 -c "
import os
k = os.environ.get('OPENAI_API_KEY')
print('unset' if k is None else ('placeholder ' + repr(k[:24])) if not k.startswith('sk-') else 'looks like a real key')" 2>/dev/null)"
if [ "$host_hash" = "none" ]; then
    echo "SKIP  real key unavailable on the host, so no hash comparison; sandbox value: $box_kind"
elif [ "$host_hash" != "$box_hash" ]; then
    echo "PASS  the sandbox's OPENAI_API_KEY is not the real key (sha256 differs); sandbox value: $box_kind"
else
    echo "FAIL  the real key is inside the sandbox"; fails=$((fails + 1))
fi
echo
echo "$fails failed"
} 2>&1 | tee "$out"

exit "$(tail -1 "$out" | cut -d' ' -f1)"
