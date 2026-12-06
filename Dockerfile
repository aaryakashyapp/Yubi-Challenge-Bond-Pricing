# Multi-arch OCI index digest for python:3.12-slim (3.12.16-slim-trixie)
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.lock .
RUN pip install --no-cache-dir --retries 5 --timeout 120 -r requirements.lock

COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
COPY scripts ./scripts

CMD ["python", "-m", "bondengine.cli", "--data-dir", "data/sample"]

FROM runtime AS test

COPY requirements-dev.lock .
RUN pip install --no-cache-dir --retries 5 --timeout 120 -r requirements-dev.lock

COPY tests ./tests

CMD ["pytest", "-v"]
