# Multi-stage build. Targets:
#   trainer     trains the model into /artifacts (used by docker compose)
#   serving     runs the web app, reads the model from /artifacts (used by docker compose)
#   tester      runs the unit tests and the live smoke test (used by docker compose)
#   standalone  (default) one image with the model trained during the build

# ---------- base: Python + pinned libraries, shared by every stage ----------
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ARTIFACTS_DIR=/artifacts

WORKDIR /app

# Install libraries before copying the code, so code changes do not reinstall them.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Run as a normal user instead of root.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /artifacts \
    && chown appuser:appuser /artifacts

COPY src/ ./src/
USER appuser

# ---------- trainer ----------
FROM base AS trainer
CMD ["python", "-m", "src.train"]

# ---------- model-build: trains during the build, for the standalone image ----------
FROM trainer AS model-build
RUN python -m src.train

# ---------- tester ----------
FROM base AS tester
USER root
COPY requirements-dev.txt .
RUN pip install -r requirements-dev.txt
COPY tests/ ./tests/
USER appuser
CMD ["sh", "-c", "python -m pytest -q -p no:cacheprovider tests && python tests/smoke_test.py"]

# ---------- serving ----------
FROM base AS serving
ENV PORT=8080
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-m", "src.healthcheck"]
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT} --workers 2 --access-logfile - 'src.app:create_app()'"]

# ---------- standalone (default): serving + a model baked in ----------
FROM serving AS standalone
COPY --from=model-build --chown=appuser:appuser /artifacts /artifacts
