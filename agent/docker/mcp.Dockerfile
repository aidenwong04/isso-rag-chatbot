# The HW3 MCP server image. Build from the repository root:
#
#   docker build -f agent/docker/mcp.Dockerfile -t isso-hw3-mcp:latest .
#
# Same pattern as agent.Dockerfile: code copied path by path, so the labels,
# old runs and the .env key file stay out. The prepared inputs come from the
# input PVC at /inputs (read-only), the packets go to the volume at /work, and
# scratch files to an emptyDir at /tmp. Each new Pod verifies its inputs
# before it opens the port, so the TCP readiness probe means verified. The
# server listens on 0.0.0.0:8000, MCP at /mcp.
#
# tini is PID 1, so a SIGTERM from a Pod delete reaches the server and a
# crash ends the container.

FROM python:3.13.5-slim-bookworm

# tini runs as PID 1. procps gives kill and ps: staff kill the process with
# `kubectl exec <pod> -- kill -9 <pid>`, which needs a kill program in the
# image (a shell builtin is not enough), and ps to find the PID.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tini procps \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp

WORKDIR /app

COPY agent/requirements.lock agent/requirements.lock
RUN pip install --no-cache-dir -r agent/requirements.lock

# api.py (the Backend) imports tools from agent/src/hw1 and verify_prepared
# from prepare.py, so the layout is the agent's.
COPY agent/src/hw1/tools.py agent/src/hw1/workspace.py agent/src/hw1/
COPY agent/src/hw3/ agent/src/hw3/
RUN python -m compileall -q agent/src

RUN mkdir -p /work/runs /inputs && chown -R 10001:10001 /work

USER 10001:10001
EXPOSE 8000

ENTRYPOINT ["/usr/bin/tini", "--", "python", "/app/agent/src/hw3/mcp_server.py"]
CMD ["--prepared-dir", "/inputs", "--runs-dir", "/work/runs", "--host", "0.0.0.0", "--port", "8000"]
