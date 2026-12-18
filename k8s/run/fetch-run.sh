#!/usr/bin/env bash
# Copies the outputs of one finished run off the work volume:
#
#   k8s/run/fetch-run.sh <run id> [destination]
#
# The destination defaults to agent/runs/hw3/<run id>. It gets report.json,
# trace.jsonl, ledger.jsonl (the agent exports the ledger table there at the
# end of the run) and evidence/, the packets, unedited. A finished Job has no
# container to copy from, so the copy goes through the agent test Pod, which
# mounts the same work volume: apply k8s/agent-test-pod.yaml first.
set -euo pipefail

NAMESPACE=isso
POD=agent-test

run_id="${1:-}"
if [[ -z "$run_id" ]]; then
  echo "usage: $0 <run id> [destination]" >&2
  exit 2
fi
dest="${2:-agent/runs/hw3/${run_id}}"
if [[ -e "$dest" ]]; then
  echo "${dest} exists: fetch into a new folder, so a fetched run stays unedited" >&2
  exit 1
fi

status=$(kubectl -n "$NAMESPACE" get job "agent-${run_id}" \
  -o jsonpath='{.status.conditions[?(@.status=="True")].type}')
if [[ "$status" != *Complete* ]]; then
  echo "job agent-${run_id} is not complete (conditions: ${status:-none}); its outputs are not final" >&2
  exit 1
fi

kubectl -n "$NAMESPACE" wait --for=condition=Ready "pod/${POD}" --timeout=120s >/dev/null
for file in report.json trace.jsonl ledger.jsonl; do
  kubectl -n "$NAMESPACE" exec "$POD" -- test -f "/work/runs/${run_id}/${file}" \
    || { echo "/work/runs/${run_id}/${file} is missing" >&2; exit 1; }
done

mkdir -p "$(dirname "$dest")"
kubectl -n "$NAMESPACE" cp "${POD}:/work/runs/${run_id}" "$dest" >/dev/null
echo "fetched run ${run_id} into ${dest}:"
ls -R "$dest" | sed 's/^/  /'
