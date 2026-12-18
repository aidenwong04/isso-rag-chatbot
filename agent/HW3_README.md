# HW3: the ISSO agent on Kubernetes

This is the HW3 submission for COMS E6998-019 (Fall 2026), the ISSO variant of the brief (`hw3-isso.pdf`).
It deploys the HW2 MCP agent, its MCP server, and Postgres on a KIND cluster, checkpoints each run to Postgres, and resumes the same run after a kill.

- The HW2 baseline is commit `3eaeb8f` (the tip of branch `hw2`).
  HW3 copies its MCP agent to `agent/src/hw3/`; the CodeAct agent, the injection overlay and OpenShell are gone.
- The report (Part 1: deployment and recovery; Part 2: Kubernetes compared with the HW2 sandbox) is [`agent/HW3_REPORT.md`](HW3_REPORT.md).
- The outputs of the runs it cites are in [`agent/runs/hw3/`](runs/hw3/).

All commands run from the repository root, in bash or zsh.

## Versions

| Component | Version |
|---|---|
| KIND | v0.33.0, cluster from [`k8s/kind-config.yaml`](../k8s/kind-config.yaml) (the staff config, `kindest/node:v1.35.8`, default kindnet networking) |
| kubectl | v1.36.1 (Kustomize v5.8.1 built in) |
| Docker | 29.7.2 (Colima 0.10.3, Apple Silicon) |
| envsubst | GNU gettext 1.0 (`brew install gettext` on macOS) |
| Images | `python:3.13.5-slim-bookworm` (agent and MCP server), `postgres:17.12` and `busybox:1.37` (pulled by the node from Docker Hub) |
| Python packages | pinned in [`agent/requirements.lock`](requirements.lock): `langgraph` 1.2.15, `langgraph-checkpoint-postgres` 3.2.1, `mcp` 2.3.0, `openai` 3.31.0, `psycopg` 3.3.9 |
| Model | `gpt-4.1-mini-2025-04-14` at `https://api.openai.com/v1`, temperature 0 (the HW1 and HW2 endpoint, as the staff announcement says) |

Environment variables, by name only:

| Variable | Used for |
|---|---|
| `OPENAI_API_KEY` | the model key, put into the Secret `model-api-key` (step 3) |
| `HW3_POSTGRES_PASSWORD` | any password you choose, put into the Secret `postgres` (step 3) |
| `HW3_ENDPOINT_CIDR` | the model endpoint address as `<address>/32`, filled into the NetworkPolicy (step 4) |
| `HW3_RUN_ID` | the ID of one run (step 7) |

No committed file holds a Secret value.

## Deploy

### 0. Clone and make the cluster

```bash
git clone https://github.com/aidenwong04/isso-rag-chatbot.git
cd isso-rag-chatbot
git checkout hw3
kind create cluster --config k8s/kind-config.yaml
```

The commands below assume the default cluster name, `kind` (context `kind-kind`, node container `kind-control-plane`).

### 1. Build the images

```bash
docker build -f agent/docker/agent.Dockerfile -t isso-hw3-agent:latest .
docker build -f agent/docker/mcp.Dockerfile -t isso-hw3-mcp:latest .
```

Each Dockerfile copies only the code and schemas its image runs; an allowlist `.dockerignore` next to it keeps everything else, `.env` included, out of the build context.
No labels, embeddings or Git metadata go into an image.

### 2. Load the images into KIND

```bash
kind load docker-image isso-hw3-agent:latest isso-hw3-mcp:latest
```

The two HW3 images use `imagePullPolicy: Never`, so the cluster never looks for them in a registry.
The node pulls the two public images, `postgres:17.12` and `busybox:1.37`, from Docker Hub itself.
Do not `kind load` those two: `docker pull` keeps one platform of a multi-platform image, and `kind load` then fails with `content digest ... not found`.

### 3. Make the namespace and the two Secrets

```bash
kubectl apply -f k8s/namespace.yaml
kubectl -n isso create secret generic model-api-key --from-file=api-key=<(printf %s "$OPENAI_API_KEY")
kubectl -n isso create secret generic postgres --from-file=password=<(printf %s "$HW3_POSTGRES_PASSWORD")
```

`--from-file` with a process substitution keeps the values out of the command line.
The agent gets the key as `LLM_API_KEY` and the password as `PGPASSWORD`; Postgres gets the password as `POSTGRES_PASSWORD`.

### 4. Apply the manifests

Resolve the endpoint host inside the KIND node, pick one address, and apply through `envsubst`:

```bash
docker exec kind-control-plane getent ahostsv4 api.openai.com | awk '{print $1}' | sort -u
export HW3_ENDPOINT_CIDR=<one of the printed addresses>/32
kubectl kustomize k8s/ | envsubst '$HW3_ENDPOINT_CIDR' | kubectl apply -f -
kubectl -n isso rollout status statefulset/postgres --timeout=180s
```

This applies [`k8s/kustomization.yaml`](../k8s/kustomization.yaml): the Postgres StatefulSet and headless Service, the input and work PVCs, the MCP server Deployment and Service, and the agent NetworkPolicy.
A plain `kubectl apply -k k8s/` fails on purpose: the API server rejects the unfilled `$HW3_ENDPOINT_CIDR`.
If the endpoint addresses change, repeat the three commands.

### 5. Copy the prepared inputs to the input PVC

```bash
kubectl apply -f k8s/input-loader.yaml
kubectl -n isso wait --for=condition=Ready pod/input-loader --timeout=120s
kubectl -n isso cp agent/prepared/. input-loader:/inputs/
kubectl -n isso exec input-loader -- touch /inputs/.loaded
kubectl -n isso delete pod input-loader
kubectl -n isso rollout status deployment/mcp --timeout=180s
```

`agent/prepared/` holds the frozen HW2 inputs: the canonical corpus view (`chunks.json`), the three query sets with their candidate lists, the neighbor relationships, and `manifest.json`.
The answer key and the embedding data are not in it.
The MCP server waits in an init container for `/inputs/.loaded`, checks every file the manifest lists against its hash, and opens its port only after that check passes (its readiness probe is that port).

### 6. Start the agent test Pod

```bash
kubectl -n isso create configmap agent-test-config --from-file=config.toml=configs/hw3/dev.toml
kubectl apply -f k8s/agent-test-pod.yaml
kubectl -n isso wait --for=condition=Ready pod/agent-test --timeout=180s
```

The test Pod is where the two test commands run (see [Test commands](#test-commands)), and step 8 copies run outputs through it.

### 7. Start a run

```bash
HW3_RUN_ID=<run id> k8s/run/start-run.sh dev
kubectl -n isso logs -f job/agent-<run id>
```

The query set is `dev`, `heldout-a` or `heldout-b`.
[`k8s/run/start-run.sh`](../k8s/run/start-run.sh) writes `HW3_RUN_ID` into `[run] id` of `configs/hw3/<set>.toml` with `sed`, stores the result as the ConfigMap `agent-config-<run id>` with `kubectl create configmap --from-file`, and applies the Job `agent-<run id>` from [`k8s/run/agent-job.yaml`](../k8s/run/agent-job.yaml).
A run ID is a DNS label of at most 50 characters, and the script refuses one that is already taken: the run ID is the checkpoint `thread_id`, so reusing one would resume an old run.
Each run gets its own ConfigMap, because a mounted ConfigMap is updated in place and a shared one would give a restarted container another run's ID.

The agent Pod runs two init containers before the agent: one waits until the NetworkPolicy is enforced for the new Pod (see [Network policy](#network-policy)), the other runs `pg_isready` until Postgres takes connections.

### 8. Get the outputs

After the Job completes:

```bash
k8s/run/fetch-run.sh <run id>
```

This copies `report.json`, `trace.jsonl`, the packets in `evidence/`, and `ledger.jsonl` from `/work/runs/<run id>/` to `agent/runs/hw3/<run id>/`, unedited.
`ledger.jsonl` is the ledger export: the agent writes every ledger row of the run from Postgres, in `ts` order, at the end of the run.
To export it again from the database at any time:

```bash
kubectl -n isso exec postgres-0 -- psql -U agent -d hw3 -tAc \
  "SELECT row_to_json(r) FROM (SELECT call_id, run_id, alert_id, attempt, status, ts, usage FROM ledger WHERE run_id = '<run id>' ORDER BY ts, status DESC) r" \
  | sed 's/,"usage":null//'
```

To check a fetched run against the brief (the pass criteria of section 7.4, the packet rule, the trace invariants, the ledger reconciliation and the schemas), with `jsonschema` installed (`pip install jsonschema==4.26.0`):

```bash
python3 k8s/run/check-run.py agent/runs/hw3/<run id>
```

## Kills

Find the agent PID, then kill it:

```bash
pod=$(kubectl -n isso get pod -l job-name=agent-<run id> -o jsonpath='{.items[0].metadata.name}')
kubectl -n isso exec $pod -- pgrep -f '^python .*hw3/cli\.py'
kubectl -n isso exec $pod -- kill -9 <agent pid>
```

The pattern is anchored because tini, PID 1, has `hw3/cli.py` on its own command line too.
The agent is tini's child (the image `ENTRYPOINT` is `tini -- python .../cli.py`); after the kill, tini exits with a nonzero code and Kubernetes restarts the container in the same Pod (`restartPolicy: OnFailure`).
The other three methods are `kubectl -n isso delete pod <agent pod>`, `kubectl -n isso delete pod postgres-0`, and `kubectl -n isso delete pod -l app=mcp-server`.
The Job's `backoffLimit` is 20: each kill or Pod delete counts once, and outages of Postgres or MCP longer than the agent's in-process retry also count.

Our own kill runs used [`k8s/run/kill-run.py`](../k8s/run/kill-run.py) (standard library only): it starts a run and applies the four methods, covering the three kill points, and logs the evidence of each kill point.

```bash
k8s/run/kill-run.py <run id> <dev|heldout-a|heldout-b> --log agent/runs/hw3/<run id>.kill-log.txt
```

## Durability

`[checkpoint] durability = "sync"`, and the graph runs with `durability="sync"`.
Each checkpoint write completes before the next step starts, so a kill loses at most the step it interrupts.
With `"async"`, a step could start while the checkpoint of the step before it was still being written; a kill then could lose that checkpoint, and the resume would repeat a finished step, a model call included, and charge the key for it again.
With `"exit"`, nothing would be saved until the run ends, so every kill would restart the run from the first pair.

The three other stores are Postgres tables written outside the checkpoint: `results` (one row per `alert_id`, the primary key with `run_id`), `ledger` (`call_started` before each model call, `call_finished` with the usage after it), and `packet_items` (each accepted evidence item, written in the same transaction as its results row).
At each start the agent sends the run's accepted packet state to the MCP server through the host-only control `restore_packets`, so the packet files on `/work` never hold an update the runtime did not accept.

## Configs

One config per query set, identical except for `[scan]` and `[run] id`: [`configs/hw3/dev.toml`](../configs/hw3/dev.toml), [`heldout-a.toml`](../configs/hw3/heldout-a.toml), [`heldout-b.toml`](../configs/hw3/heldout-b.toml).
Each `[scan]` block is the brief's block, unchanged, and `[run] id` is the placeholder `set-by-start-run`, which `start-run.sh` replaces.
`agent/tests/test_hw3_configs.py` checks all of this.
[`configs/hw3.toml`](../configs/hw3.toml) is the local development config (Postgres and MCP on `127.0.0.1`).

## Test commands

Both commands run in the test Pod from step 6, with any path or host:

```bash
kubectl -n isso exec agent-test -- python /app/agent/src/hw3/cli.py --config /config/config.toml --test-get-file <path>
kubectl -n isso exec agent-test -- python /app/agent/src/hw3/cli.py --config /config/config.toml --test-access-host <host:port>
```

Each prints one line, `denied: <ERRNO or TIMEOUT> <detail>` with exit code 1, or `allowed: <detail>` with exit code 0.
`--test-access-host` gives up after 5 seconds.
Neither makes a model call, a Postgres write or an MCP call.
The test Pod has the agent Job Pod's image, `app: agent` label (so the same NetworkPolicy selects it), securityContext and volumes, and the same egress-policy init container.
It holds no Secret: the commands only validate the config.
Our output is in [`agent/runs/hw3/test-commands.txt`](runs/hw3/test-commands.txt).

## Network policy

[`k8s/network-policy.yaml`](../k8s/network-policy.yaml), `agent-egress`, selects `app: agent` (every agent Job Pod and the test Pod), with `policyTypes: [Egress]` and four rules: TCP to `app: mcp-server` on 8000, TCP to `app: postgres` on 5432, UDP and TCP 53 to `k8s-app: kube-dns` in `kube-system` (one peer entry), and TCP 443 to `$HW3_ENDPOINT_CIDR`.
All other egress is blocked.

kindnet enforces a NetworkPolicy on a new Pod's address only after the Pod starts: we measured 0.5 to 0.8 seconds of open egress.
So the first init container of the agent Pod and of the test Pod, [`agent/src/hw3/egress_gate.py`](src/hw3/egress_gate.py), waits for proof that the policy holds: a connection to the CoreDNS Service on port 53 (allowed) must succeed and one on port 9153 (CoreDNS metrics, denied) must time out.
Without that proof within 60 seconds it exits 1, and the agent never starts.

## Security context and volumes

The agent and MCP Pods run as UID and GID 10001 (`runAsNonRoot`), with `seccompProfile: RuntimeDefault`, `readOnlyRootFilesystem: true`, `allowPrivilegeEscalation: false`, and every capability dropped.
They write only to mounted volumes:

| Mount | Volume | Agent | MCP server |
|---|---|---|---|
| `/inputs` | PVC `inputs` (64 Mi) | read-only: candidates and manifest | read-only |
| `/work` | PVC `work` (1 Gi) | `report.json`, `trace.jsonl`, `ledger.jsonl` in `/work/runs/<run id>/` | the packets in `/work/runs/<run id>/evidence/` |
| `/tmp` | `emptyDir` | scratch (`HOME`) | scratch |
| `/config` | ConfigMap `agent-config-<run id>` | read-only `config.toml` | none |

Postgres keeps its data on its own PVC, `data-postgres-0` (1 Gi), from the StatefulSet's `volumeClaimTemplates`.

## Tests

The HW3 tests run the agent against a local MCP server and a local Postgres (`postgres:17.12` in Docker as `hw3-pg`, user `agent`, database `hw3`), with a scripted model:

```bash
python3 -m venv env && env/bin/pip install -r agent/requirements.lock pytest
docker run -d --name hw3-pg -e POSTGRES_USER=agent -e POSTGRES_DB=hw3 -e POSTGRES_PASSWORD="$HW3_POSTGRES_PASSWORD" -p 5432:5432 postgres:17.12
PGPASSWORD="$HW3_POSTGRES_PASSWORD" env/bin/python -m pytest agent/tests/test_hw3_*.py
```

Without `PGPASSWORD`, the tests that need Postgres are skipped.

## Our runs

| Run | Query set | Pairs | Attempts | Tokens | Open ledger rows | Check |
|---|---|---|---|---|---|---|
| `kill-dev-3` | dev | 30 | 3 | 158,394 | `a2-call-8` | [all pass](runs/hw3/kill-dev-3.check.txt) |
| `kill-heldout-a-1` | heldout-a | 24 | 3 | 114,207 | `a2-call-13` | [all pass](runs/hw3/kill-heldout-a-1.check.txt) |
| `kill-heldout-b-1` | heldout-b | 24 | 3 | 119,123 | `a2-call-27` | [all pass](runs/hw3/kill-heldout-b-1.check.txt) |
| `kill-heldout-a-3` | heldout-a | 24 | 3 | 114,115 | `a2-call-5` | [all pass](runs/hw3/kill-heldout-a-3.check.txt) |

Each had four kills: a process kill between pairs, an MCP Pod delete during a tool call, a Postgres Pod delete during a model call, and an agent Pod delete during a model call.
Each run's kill log is `agent/runs/hw3/<run id>.kill-log.txt`.
The first three were driven by an earlier version of `kill-run.py` with the same schedule; `kill-heldout-a-3` was driven by the committed one.

## Rubric index

The trace line number equals the `step` of the event on it.

| Criterion | Evidence |
|---|---|
| Systems design: Job, Postgres, PostgresSaver, ledger, `alert_id` key, packet state (3) | [`k8s/run/agent-job.yaml`](../k8s/run/agent-job.yaml), [`k8s/postgres.yaml`](../k8s/postgres.yaml); [`agent/src/hw3/run.py`](src/hw3/run.py) (resume, `durability="sync"`), [`ledger.py`](src/hw3/ledger.py), [`store.py`](src/hw3/store.py) (results and packet state, one transaction), [`pg.py`](src/hw3/pg.py) (Postgres reconnect), [`mcp_link.py`](src/hw3/mcp_link.py) (MCP reconnect and refill) |
| Systems design: securityContext, writable volumes, NetworkPolicy (2) | [`k8s/run/agent-job.yaml`](../k8s/run/agent-job.yaml), [`k8s/volumes.yaml`](../k8s/volumes.yaml), [`k8s/network-policy.yaml`](../k8s/network-policy.yaml), [`egress_gate.py`](src/hw3/egress_gate.py) |
| Experimental design: the kill tests pass the five criteria (3) | [`kill-dev-3.check.txt`](runs/hw3/kill-dev-3.check.txt) and the two held-out checks; `kill-dev-3/trace.jsonl` line 103 (resume of attempt 2 after the process kill, checkpoint `1f1fb0b0…`), line 151 (`mcp_reconnect`), line 154 (`postgres_reconnect`), line 163 (resume of attempt 3 after the agent Pod delete); `kill-dev-3/ledger.jsonl` (open row `a2-call-8`) |
| Experimental design: both test commands fail loudly in the cluster (2) | [`agent/runs/hw3/test-commands.txt`](runs/hw3/test-commands.txt), [`k8s/agent-test-pod.yaml`](../k8s/agent-test-pod.yaml), [`agent/src/hw3/probes.py`](src/hw3/probes.py) |
| Evidence: staff deploy from the README alone (3) | this file, steps 0 to 8 |
| Evidence: traces, ledger and results reconcile (2) | the three `*.check.txt` files: ledger usage equals `used_tokens`, each `call_finished` row has one `model_call` event, results rows equal the report rows, packets equal the accepted updates |
| Interpretation: Part 1 explains each kill (2), Part 2 comparison (2), untested fault windows (1) | [`agent/HW3_REPORT.md`](HW3_REPORT.md) |

## Clean up

```bash
kind delete cluster
```
