# syntax=docker/dockerfile:1.7

# ---------- Stage 1: builder ----------
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./

# --no-install-project: the app runs from source (PYTHONPATH), because
# config.py finds data/ relative to its own file location.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project


# ---------- Stage 2: runtime ----------
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src \
    FASTEMBED_CACHE_PATH=/app/data/fastembed \
    ANONYMIZED_TELEMETRY=False

RUN groupadd --gid 10001 app \
 && useradd --uid 10001 --gid app --create-home --shell /usr/sbin/nologin app

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY src ./src
COPY scripts ./scripts

# Prebuilt knowledge base, copied into the data volume by the entrypoint.
COPY data/index /opt/seed/index
COPY data/chunks.jsonl /opt/seed/chunks.jsonl
RUN cd /opt/seed && sha256sum chunks.jsonl index/chroma.sqlite3 index/fingerprint.json > .stamp \
 && mkdir -p /app/data \
 && chown app:app /app/data

COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/entrypoint.sh

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/', timeout=4).status == 200 else 1)"

ENTRYPOINT ["entrypoint.sh"]
# ONE worker on purpose: round locks are in memory and SQLite is the store.
CMD ["uvicorn", "ai_interviewer.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
