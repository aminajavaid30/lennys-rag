# Docker deployment instructions for Lenny's RAG

This document shows a minimal, practical Docker setup to run the project in a containerized environment for development or deployment.

## Goals
- Build a small Docker image for the Python service.
- Provide a `docker-compose` example for local dev (with mounted `data/`).
- Document required environment variables and run commands (Linux/macOS + PowerShell).

---

## Recommended `Dockerfile`
A small, readable Dockerfile suitable for development and production (adjust `PYTHON` version as needed).

```dockerfile
# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Avoid creating .pyc files and enable unbuffered output
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install system deps (if needed) and python requirements
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY src/ ./src/
COPY data/ ./data/
COPY README.md ./

# Default entry: adjust to the actual run command in your project
# e.g. `python -m src.backend.main` or a webserver command if you have one
CMD ["python", "-m", "src.backend.main"]
```

Notes:
- If your project exposes an HTTP API, add `EXPOSE <port>` and change `CMD` to run the server.
- For smaller images, convert to a multi-stage build using `python:3.11-slim` builder and `gcr.io/distroless/python3` runtime.

---

## Example `docker-compose.yml` for local development
Mount `data/` so you can iterate on transcripts without rebuilding the image.

```yaml
version: '3.8'
services:
  rAG:
    build: .
    image: lennys-rag:latest
    env_file: .env
    volumes:
      - ./data:/app/data:rw
    ports:
      - "8000:8000" # change if your app listens on another port
    restart: unless-stopped
```

---

## Environment variables
Create an `.env` file in the repo root (do NOT commit secrets). Typical variables the project uses:

- `OPENAI_API_KEY` — OpenAI key for embeddings and LLM calls
- `SUPABASE_URL` — Supabase project URL (if using Supabase pgvector)
- `SUPABASE_SERVICE_KEY` or `SUPABASE_ANON_KEY` — Supabase key
- `EMBEDDINGS_CACHE_DIR` — Optional path inside container to persist caching
- `LLM_MODEL`, `CHUNK_SIZE`, `NUM_RETRIEVAL_RESULTS` — configurable runtime settings

Adjust the names to match the codebase config if different.

---

## Build and run (examples)

Build the image locally:

```bash
docker build -t lennys-rag:latest .
```

Run using Docker (Linux/macOS):

```bash
docker run --rm --env-file .env -v $(pwd)/data:/app/data -p 8000:8000 lennys-rag:latest
```

Run using PowerShell (Windows):

```powershell
docker run --rm --env-file .env -v ${PWD}\data:/app/data -p 8000:8000 lennys-rag:latest
```

Run with docker-compose:

```bash
docker compose up --build
```

---

## Persistent cache and data
- Mount a host directory for `EMBEDDINGS_CACHE_DIR` if you want the embedding cache to persist between runs.
- Keep `data/` mounted so you can add transcripts without rebuilding.

Example `docker-compose` volume additions:

```yaml
    volumes:
      - ./data:/app/data:rw
      - ./embeddings-cache:/app/.embeddings_cache:rw
```

---

## Notes & security
- Never commit `.env` or secrets. Use secret managers for production deployments.
- For production, consider separating services (app, database) and using managed Postgres/Supabase.
- If deploying to a cloud container service, follow their secrets and network rules.

---

## Next steps / troubleshooting
- If your application uses a specific entrypoint, replace `CMD` in the Dockerfile accordingly.
- If ports or runtime commands differ, update `docker-compose.yml` and the run commands above.
- Test container locally and verify connectivity to OpenAI and Supabase before deploying.

