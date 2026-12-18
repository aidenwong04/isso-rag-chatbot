#!/usr/bin/env bash
# Starts one run of the agent on the cluster:
#
#   HW3_RUN_ID=<run id> k8s/run/start-run.sh <dev | heldout-a | heldout-b>
#
# Writes HW3_RUN_ID into [run] id of configs/hw3/<set>.toml, stores the
# result as the ConfigMap agent-config-<run id>, and applies the Job
# agent-<run id> from k8s/run/agent-job.yaml. Run it from the repository
# root. The run ID is the checkpoint thread_id: it must be new for a new run.
# Kubernetes itself restarts a killed run; never start the same run ID twice.
set -euo pipefail

NAMESPACE=isso

query_set="${1:-}"
case "$query_set" in
  dev | heldout-a | heldout-b) ;;
  *) echo "usage: HW3_RUN_ID=<run id> $0 <dev | heldout-a | heldout-b>" >&2; exit 2 ;;
esac

run_id="${HW3_RUN_ID:-}"
# The run ID names Kubernetes objects (agent-<run id>, agent-config-<run id>)
# and is a label value, so it must be a DNS label of at most 50 characters.
if [[ ! "$run_id" =~ ^[a-z0-9]([-a-z0-9]{0,48}[a-z0-9])?$ ]]; then
  echo "HW3_RUN_ID must be set: lowercase letters, digits and '-', 1 to 50 characters," \
       "starting and ending with a letter or digit (got '${run_id}')" >&2
  exit 2
fi

job="agent-${run_id}"
configmap="agent-config-${run_id}"
if kubectl -n "$NAMESPACE" get job "$job" >/dev/null 2>&1; then
  echo "Job $job already exists: run ID $run_id is taken. Pick a new HW3_RUN_ID." >&2
  exit 1
fi
if kubectl -n "$NAMESPACE" get configmap "$configmap" >/dev/null 2>&1; then
  echo "ConfigMap $configmap already exists: run ID $run_id is taken. Pick a new HW3_RUN_ID." >&2
  exit 1
fi

config_dir="$(mktemp -d)"
trap 'rm -rf "$config_dir"' EXIT

# The config has exactly one line 'id = "set-by-start-run"', in [run].
sed "s/^id = \"set-by-start-run\"\$/id = \"${run_id}\"/" "configs/hw3/${query_set}.toml" \
  > "$config_dir/config.toml"
if ! grep -qx "id = \"${run_id}\"" "$config_dir/config.toml"; then
  echo "configs/hw3/${query_set}.toml has no line 'id = \"set-by-start-run\"' to replace" >&2
  exit 1
fi

kubectl -n "$NAMESPACE" create configmap "$configmap" --from-file=config.toml="$config_dir/config.toml"
sed -e "s/RUN_ID/${run_id}/g" -e "s/QUERY_SET/${query_set}/g" k8s/run/agent-job.yaml \
  | kubectl apply -f -

echo "Started run ${run_id} on ${query_set}. Follow it with:"
echo "  kubectl -n ${NAMESPACE} logs -f job/${job}"
