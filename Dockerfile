FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SIREN_PATH=/app/vendor/siren/src \
    DEFECTSCOPE_RUNS=/data/runs

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY frontend ./frontend
COPY examples ./examples
COPY vendor ./vendor

RUN python3 -m pip install --no-cache-dir --upgrade pip \
    && python3 -m pip install --no-cache-dir -e . \
    && mkdir -p /data/runs

EXPOSE 8000
CMD ["sh", "-c", "uvicorn defectscope.service:app --host 0.0.0.0 --port ${PORT:-8000}"]
