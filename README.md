# ISSO RAG Chatbot

A RAG (retrieval-augmented generation) chatbot for Columbia's International Students and Scholars Office (ISSO).

Learning project focused on RAG techniques - chunking, embeddings, retrieval, and LLM integration.
If it works out, may reach out to ISSO about actual use.

live at: https://isso-rag.vercel.app/#ask

**FOR COMS E6998 HW3 (staff deploying the Kubernetes stack): start at [`agent/HW3_README.md`](agent/HW3_README.md).**

**FOR COMS E6998:** HW2 (MCP and CodeAct agents in OpenShell) is documented in [`agent/HW2_README.md`](agent/HW2_README.md).
The HW1 agent's setup, run command and configs are in [`agent/README.md`](agent/README.md).

## Structure

- `data/` - raw and processed ISSO source content, embeddings, and monitor state
- `docs/` - design and planning documents
- `src/` - RAG pipeline code (ingestion, embedding, retrieval, chat)
- `notebooks/` - exploration and experimentation
- `web/` - static front end for `/chat`, deployed to Vercel
- `agent/` - coursework agents built on the corpus; not part of the deployed API

## Pipeline

```
config.py      model ids and dimensions, shared by embed and query
one-page.py    data/raw/*.html       -> data/processed/*.json  (parse and chunk)
embed.py       data/processed/*.json -> data/embeddings/chunks.json
query.py       a question            -> retrieved chunks + an answer
monitor.py     the live site         -> drift report vs data/state/baseline.json
```

## Status

Working end to end over a 36-page corpus (595 chunks: 19 student pages, 16
scholar pages and 1 with no stated audience), embedded with
`gemini-embedding-001` at 768 dimensions, retrieved by brute-force cosine.

`monitor.py` detects when the corpus has drifted from the live site, in four
tiers: sitemap `lastmod`, then a `#main-block` hash, then novelty in the set of
Drupal `paragraph--type--*` component markers, then block-level extraction
coverage. Read-only by default; `--apply` refreshes `data/raw/` and the
baseline. Re-embedding is never automatic.

`query.py` is importable: `retrieve(query, k, audience)` and `answer(query)`
return structured results, and each result carries a log record with the
model ids, per-stage latency, token spend, the retrieved chunk ids and scores,
and a hash of the corpus. `answer()` itself logs nothing, so eval runs and CLI
use stay out of the record of real traffic.

`POST /chat` in `main.py` writes one row per answered request to the Firestore
`requests` collection, stamped with the commit that built the image. The
student's question and the answer text are included only when `LOG_QUERY_TEXT`
is on, which it is not in production. Firestore rules deny all client access;
only the backend's service account can read or write. Refused requests (bad
input, rate limited) are printed to stdout, without the message text, and land
in Cloud Logging. Locally, set `FIRESTORE_EMULATOR_HOST` to log to the
emulator (`firebase emulators:start --only firestore`).

`Dockerfile` builds the `/chat` API for Cloud Run, with `chunks.json` baked
into the image so code and corpus deploy and roll back together.

`web/` is the front end over `/chat`, live at https://isso-rag.vercel.app.

Next: an eval set built from real queries. See `docs/evaluation-plan.md`.

## Deploys

The API deploys to Cloud Run from `.github/workflows/deploy-api.yml` on every push to `main` that touches `src/`, `Dockerfile`, `requirements.txt` or `data/embeddings/chunks.json`.
Each new revision starts with no traffic, is smoke-tested at its own URL (health check, a rejected empty message, one real question), and takes traffic only if all three pass.
GitHub authenticates through Workload Identity Federation, so no service account key exists.

The front end in `web/` deploys to Vercel on every push to `main`: the Vercel project is connected to this repo with its Root Directory set to `web`.
The API only accepts browser requests from the origins in the service's `ALLOWED_ORIGINS` env var.
