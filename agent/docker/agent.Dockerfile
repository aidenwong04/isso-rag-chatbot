# The HW3 agent (MCP host) image. Build from the repository root:
#
#   docker build -f agent/docker/agent.Dockerfile -t isso-hw3-agent:latest .
#
# Only the code and schemas the agent runs go in, copied path by path: the
# labels, old runs, the .env key file and everything else in the repository
# stay out because nothing copies them (agent.Dockerfile.dockerignore also
# keeps them out of the build context). The config comes from a ConfigMap,
# the prepared inputs from the input PVC at /inputs, the keys from Secrets,
# and the run output goes to the PVC at /work.
#
# tini is PID 1 and the agent its child. A kill -9 of the agent then ends
# the container with exit code 137, and Kubernetes restarts it
# (restartPolicy: OnFailure); the kernel ignores a SIGKILL sent to PID 1 from
# inside the container. tini also passes SIGTERM on to the agent.

FROM python:3.13.5-slim-bookworm

# tini runs as PID 1. procps gives kill and ps: staff kill the process with
# `kubectl exec <pod> -- kill -9 <pid>`, which needs a kill program in the
# image (a shell builtin is not enough), and ps to find the PID.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tini procps \
    && rm -rf /var/lib/apt/lists/*

# No .pyc writes (the root file system is read-only in the Pod), no output
# buffering (a kill must not lose log lines), and a writable HOME.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp

WORKDIR /app

# Dependencies first, so a code-only change reuses this layer.
COPY agent/requirements.lock agent/requirements.lock
RUN pip install --no-cache-dir -r agent/requirements.lock

# The paths keep the repository layout: cli.py finds the schemas at
# <repo>/agent/schemas, and api.py imports tools from agent/src/hw1.
COPY agent/schemas/hw3/ agent/schemas/hw3/
COPY agent/src/hw1/tools.py agent/src/hw1/workspace.py agent/src/hw1/
COPY agent/src/hw3/ agent/src/hw3/
RUN python -m compileall -q agent/src

# The mount points, owned by the run user so a new volume starts writable.
RUN mkdir -p /work /inputs /config && chown 10001:10001 /work

# Not root; the Pod's securityContext sets the same IDs.
USER 10001:10001

ENTRYPOINT ["/usr/bin/tini", "--", "python", "/app/agent/src/hw3/cli.py"]
