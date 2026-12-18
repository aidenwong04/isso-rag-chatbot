# HW3 Report: Deploying and Recovering the ISSO Agent on Kubernetes

The evidence for this report is available under `agent/runs/hw3/<run>/`. Trace line numbers correspond directly to the event's `step` value.

| Run | Attempts | Tokens | Finished calls | Open rows |
|---|---:|---:|---:|---|
| `kill-dev-3` | 3 | 158,394 | 85 | `a2-call-8` |
| `kill-heldout-a-1` | 3 | 114,207 | 63 | `a2-call-13` |
| `kill-heldout-b-1` | 3 | 119,123 | 65 | `a2-call-27` |
| `kill-heldout-a-3` | 3 | 114,115 | 63 | `a2-call-5` |

## Part 1: Deployment and Recovery

### 1.1 How each kill is handled

The four kill scenarios fall into two main categories. Killing the agent process or deleting its Pod terminates the agent, meaning the next attempt has to recover its state from Postgres. Deleting the MCP or Postgres Pod is different: the agent process stays alive and simply waits for the dependency to come back. In these cases, no checkpoint needs to be loaded and the current attempt can continue.

**Process kill, between pairs.**

I killed the agent process, which runs as tini's child, using `kill -9` immediately after the last `evidence_update` event in a pair.

Since the process exits with a nonzero status, tini also exits, triggering the container's `restartPolicy: OnFailure`. The container restarts within the same Pod.

Which checkpoint gets loaded depends on whether the kill happens before or after the pair's Postgres transaction commits. Each node writes its trace events first, then commits the results row and packet item together in a single transaction (`agent/src/hw3/nodes.py`, `settles`, around line 77).

This distinction shows up in the runs. In `kill-dev-3` and `kill-heldout-a-1`, the transaction had already committed before the kill. On restart, the agent loads the checkpoint taken after routing to the next pair. For example, dev at :103 loads `1f1fb0b0…` and starts `dev-q05::…::0`. No work needs to be repeated.

In `kill-heldout-b-1` and `kill-heldout-a-3`, however, the kill happens first (both show :83→84). The agent therefore resumes from the checkpoint before the settle step and only needs to execute that step again.

The only duplicated work is a single `evidence_update` event (heldout-b at :83 and :88). This is allowed by invariant 5 because the repeated event matches the existing row. Importantly, no model calls are repeated, and since no model call was in progress when the process was killed, there are no open ledger rows.

Because the Pod itself is unchanged, files in `/tmp` also survive. At startup, the host calls `restore_packets`, which rebuilds the packet files from the committed `packet_items` rows. This prevents a partially settled pair from leaving behind an inconsistent packet item.

**MCP Pod delete, during a tool call.**

When the MCP Pod is deleted, its Deployment creates a replacement Pod. The new Pod starts without the current item or any packets.

The agent does not immediately know that the server has gone down. It only discovers the failure when its next tool call fails, a few seconds after `kubectl delete`, since the old Pod terminates gracefully.

In this case, the same agent process continues running, so there is no checkpoint recovery. It reconnects to the new MCP server (`mcp_link`, one attempt, 0.1 s), restores the accepted packets using `restore_packets`, sets the current item again with `set_alert`, and replays the item's previous reads so the server knows which passages the model has already seen. It then retries the failed tool call.

The sequence is visible in `kill-dev-3`: the `read` request at :149 meets the dead server, its `tool_result` at :150 succeeds after the reconnect, and the `mcp_reconnect` event at :151 records the restored state. The other runs show the same behavior at heldout-a-1 :173, heldout-b-1 :279, and heldout-a-3 :105.

Only the failed tool call has to be repeated. The ledger remains unchanged, and no files are lost.

This scenario also helped me catch a bug, which I fixed in commit `027315f`. Previously, the reconnect event was written between `tool_request` and `tool_result`, violating invariant 6. This happened in `kill-dev-1` at step 456, which is not included as a passing run. The tracer now holds events until the current tool call has finished, preventing this ordering issue.

**Postgres Pod delete, during a model call.**

Postgres runs as a StatefulSet, so when its Pod is deleted, Kubernetes recreates `postgres-0` and reattaches the same PVC, `data-postgres-0`. The headless Service name `postgres` then resolves to the new Pod IP. As a result, the database data survives the restart.

In this scenario, the agent is still waiting for the model response when Postgres goes down. It only notices the outage when it tries to write the `call_finished` row.

The retry logic in `pg.py` attempts to reconnect every 2 seconds, for up to 120 seconds, before giving up. Once the connection is restored, it retries the write. If that write hits a unique violation, it means the original write had already committed successfully.

In `kill-dev-3`, the reconnect is recorded at :154 (3 attempts, 4.1 s), followed by the `model_call` event for `a2-call-7` at :155. The reply is recorded exactly once, and the model does not need to be called again. The other runs show the same behavior: heldout-a-1 at :181 (4 attempts, 6.1 s), heldout-b-1 at :285, and heldout-a-3 at :119.

Since the agent process survives the database outage, no checkpoint needs to be loaded and no work is repeated. There are also no open ledger rows left behind.

**Agent Pod delete, during a model call.**

This is the most expensive failure scenario because deleting the agent Pod also kills the process that was handling the model request.

The Job creates a replacement Pod with a new IP, so the egress gate has to wait for the NetworkPolicy to take effect again. Files in `/tmp` are lost, although the same `/work` PVC is reattached. The deletion also counts toward the Job's `backoffLimit`, which is why each Job shows `failed=1`.

On the third attempt, the agent loads the checkpoint saved immediately before the model node (dev :163, `1f1fb0b1…`) and calls the model again for the same pair, `dev-q05::…::7`.

The problem is that the interrupted request leaves an open ledger row. It has a `call_started` entry but no corresponding `call_finished` or `model_call` event. In other words, we know a request was started, but we cannot confirm whether the provider completed or charged for it.

The original call ID is never reused. Instead, the retry gets a new ID, so `kill-dev-3/ledger.jsonl` contains both `a2-call-8` (open) and `a3-call-1` (finished, 1,944 input tokens and 63 output tokens) for the same pair.

If the provider completed the first request before the Pod was terminated, we may have paid for the same model call twice.

The trace and packet files on `/work` survive the deletion. At startup, `restore_packets` also restores the packets to their previously accepted state.

The following table summarizes what survives each type of failure:

| Kill | Agent memory | `/tmp` | `/work` | Postgres stores |
|---|---|---|---|---|
| Process kill | Lost | Kept | Kept | Kept |
| Agent Pod delete | Lost | Lost | Kept (PVC) | Kept |
| MCP or Postgres Pod delete | Kept | Kept | Kept | Kept (PVC `data-postgres-0`) |

### 1.2 Checkpoint design

The checkpoint stores the LangGraph state needed to resume execution, including the current alert and phase, model messages, pending or settled report rows, and evidence updates. I use `AsyncPostgresSaver` through a `RetryingSaver` subclass in `pg.py`, which allows checkpoint writes to recover from Postgres restarts as well. Each run uses its run ID as the `thread_id`, and `setup()` is called every time the agent starts.

Token usage is intentionally kept out of the checkpoint. Instead, the ledger is the single source of truth for tracking model usage.

I chose `sync` durability (`run.py`, around line 118), which means a step cannot begin until the previous step's checkpoint has been persisted. With `async`, a kill could happen before the latest checkpoint is saved, causing the agent to repeat a step that had already finished, potentially including another model call. With `exit`, checkpoints would only be written when the run finishes, meaning a restart could force the agent to start again from the first pair.

The ledger tracks each model call in two separate committed phases. Its primary key is `(run_id, call_id, status)`, and call IDs follow the format `a<attempt>-call-<n>`.

Before sending a request to the provider, the agent commits a `call_started` row. This is important because it makes interrupted calls visible: if the process dies before writing `call_finished`, the ledger retains an open row rather than silently losing track of the request.

Using attempt-specific call IDs also prevents a retried request from overwriting or colliding with the original one.

The budget guard and `used_tokens` values are calculated from the `call_finished` rows in Postgres, so token usage and the budget remain consistent across restarts. Once a run finishes, the ledger is exported to `ledger.jsonl`.

For completed alert pairs, the results table uses `(run_id, alert_id)` as its key. This lets the agent recognize pairs that have already been settled and skip them when resuming, preventing duplicate results.

Accepted packet items are stored in `packet_items`, with one row per item. These rows are committed in the same transaction as the corresponding results row, so a pair is either fully settled or not settled at all.

The MCP server does not read directly from Postgres. Instead, the host sends it the current state through `restore_packets` whenever the agent starts or reconnects to MCP. The server then rebuilds its packet files from that state.

Each attempt also starts with a resume event that records the attempt number, the checkpoint that was loaded, and the next alert to process. Any `model_call` events corresponding to calls completed before a kill are recovered from the ledger (`run.py`, around line 88).

### 1.3 Fault windows the staff tests do not cover

The staff tests kill the agent at random times, which makes it unlikely that they will hit some of the narrower failure windows where recovery is more complicated.

For example, the small window between a pair's final trace event and its database commit is handled correctly, as demonstrated by two of my runs. However, I could only reproduce this case reliably by running a watcher inside the container.

Even the gap between processing two pairs is quite short. In `kill-dev-1`, the time between pairs ranges from 9 to 24 ms, with a median of 11 ms, before the next model call begins.

There are also several failure scenarios that the tests do not cover:

- An outage that lasts longer than the configured retry limits. A Postgres outage exceeding 120 seconds, or an MCP outage exceeding 60 seconds, would cause the agent to exit and the Job to restart it, consuming another attempt from `backoffLimit`.
- The agent being killed while running `restore_packets`, exporting the ledger, waiting in the egress gate, or waiting for `pg_isready`. The ledger export is written to a temporary file before being renamed, but this particular failure window is not tested.
- Two dependencies going down at the same time, which could expose interactions between the separate recovery mechanisms.

The egress gate also addresses a gap that the staff tests would not necessarily catch. A newly created Pod has a period of approximately 0.5 to 0.8 seconds during which outbound traffic is still possible before the NetworkPolicy takes effect.

Finally, some infrastructure failures are outside what I can test on a single-node KIND cluster. These include node failure, PVC loss, and exhausting the Job's `backoffLimit`. There is also no way to determine from the ledger alone whether the provider actually charged for a request that was left open.

## Part 2: Kubernetes Compared with the HW2 OpenShell Sandbox

### 2.1 File and host denial

HW2 and HW3 handle file access restrictions differently.

In HW2, the restricted files were still present in the image and were world-readable. Access was blocked by Landlock, which was applied using `hard_requirement` and returned `EACCES` when the agent tried to read them (`agent/HW2_REPORT.md`, A4).

In HW3, the restricted files are never copied into the image in the first place. The Dockerfile only copies an explicit allowlist, and no volume mounts expose the labels. As a result, attempts to access `/target/labels/dev.worksheet.json`, `/labels/...`, and `/app/.env` through `--test-get-file` return `denied: ENOENT` (`agent/runs/hw3/test-commands.txt`).

The one `EACCES` result in HW3 is for `/etc/shadow`. This is not caused by a security policy; it comes from standard Unix file permissions. The file has mode 0640 and is owned by `root:shadow`, while the Pod runs as UID 10001. The control path `/inputs/manifest.json`, on the other hand, remains accessible.

The way outbound network access is restricted also changed between the two assignments.

HW2 used a per-binary Layer 7 rule that allowed `api.openai.com:443`, specifically for `python3.13`. HW3 instead uses a Pod-wide NetworkPolicy enforced by kindnet. Since the policy drops packets rather than returning an explicit denial, blocked connections eventually time out.

The tests show this behavior for `example.com:443`, `1.1.1.1:443`, `generativelanguage.googleapis.com:443`, `kubernetes.default.svc:443`, `postgres:5433`, and the endpoint's second address, `172.66.0.243:443`. All return `denied: TIMEOUT`.

By comparison, `postgres:5432`, `mcp:8000`, and the endpoint's allowed `/32` address connect successfully.

### 2.2 What HW2 guaranteed that HW3 does not

The biggest security difference is how the API key is handled.

In HW2, the OpenShell provider kept the key outside the sandbox and added it to outgoing requests when needed. The agent itself never had access to it.

In HW3, the key is injected into the agent's environment through the Kubernetes Secret as `LLM_API_KEY`. This means any code running inside the agent process can read it. The test Pod deliberately does not receive this Secret.

Network restrictions are also less precise in HW3.

HW2 could restrict access to a specific hostname, while HW3 can only allow specific IP addresses. This matters because the endpoint's allowed `/32` address is shared with other Cloudflare-hosted sites. As a result, allowing that address may also make other sites behind it reachable.

Allowing only one of the endpoint's addresses costs no delay, because the client races the addresses (happy eyeballs): connections took 0.16 to 0.5 seconds with either address listed first. A synchronous client would instead wait out its connect timeout on the blocked address.

Another difference is the scope of the restriction. HW2 applied its egress rule to a specific binary, whereas the Kubernetes NetworkPolicy applies to every process running inside the Pod.

The timing of the restrictions is another weakness. In HW2, Landlock was already active before the agent started. In HW3, the NetworkPolicy takes around 0.5 to 0.8 seconds to apply to a newly created Pod, based on three measurements. This is why I added an egress-gate init container to prevent the agent from starting before the policy is active.

Finally, HW2 explicitly defined which file paths could be read. HW3 relies on keeping restricted files out of the image and using ordinary Unix permissions where necessary. This is simpler, but it also means that any world-readable file that does make it into the image is accessible to the agent.

### 2.3 What Kubernetes gives that HW2 did not

The biggest advantage of Kubernetes in HW3 is that the system can recover from component failures rather than relying on a single sandbox process staying alive.

Each component has its own controller responsible for bringing it back when something goes wrong. The Job handles the agent, the StatefulSet recreates Postgres using its persistent volume, and the Deployment manages the MCP server. Combined with the checkpoint and database recovery mechanisms, this allowed all four cited runs to finish despite the injected failures.

Kubernetes also gives the system a cleaner separation between components. The agent, MCP server, and Postgres each run in their own Pod with separate `securityContext` settings. The agent does not have access to the database's volume, and its container runs as a non-root user with a read-only root filesystem, no additional capabilities, and seccomp set to `RuntimeDefault`.

The NetworkPolicy adds another layer of isolation between Pods, allowing communication only through the required MCP and Postgres ports. This kind of component-level network separation was not necessary in HW2's single-sandbox setup.

Finally, the entire stack is defined through Kubernetes manifests. This makes it possible to recreate the environment from the README on a fresh cluster without manually setting up each component.

## Contribution Statement

Solo submission. AI assistance was used throughout for learning the system design, code completion help and testing. 