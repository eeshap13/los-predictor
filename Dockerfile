# Multi-stage build. The model is trained in the builder and only the artifact
# is carried into the runtime image, so scikit-learn's build-time footprint and
# the training data never ship. The runtime layer stays small and has no
# reason to contain a training path at all.

# ---- builder -----------------------------------------------------------
FROM python:3.12-slim AS builder

WORKDIR /build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ ./src/
RUN python -m src.train

# ---- runtime -----------------------------------------------------------
FROM python:3.12-slim AS runtime

# Run as an unprivileged user. A container that serves untrusted input has no
# business running as root.
RUN useradd --create-home --shell /bin/bash --uid 10001 appuser

WORKDIR /app
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=appuser:appuser /build/artifacts/ ./artifacts/
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser static/ ./static/

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

# Honour the platform's $PORT if one is injected (Render, Fly, Cloud Run all do).
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
