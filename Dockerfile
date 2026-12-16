FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    HF_HOME=/app/.cache/huggingface \
    PY=python

WORKDIR /app

# Install the CPU-only torch wheel explicitly so the image stays small.
COPY requirements.txt ./
RUN pip install --no-cache-dir --timeout 120 --retries 5 \
    --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    && pip install --no-cache-dir --timeout 120 --retries 5 -r requirements.txt

RUN apt-get update \
    && apt-get install -y --no-install-recommends make \
    && rm -rf /var/lib/apt/lists/*

COPY . .
RUN pip install --no-cache-dir --no-deps -e .

# Smoke-test the full CPU pipeline at build/run time: `docker run --rm image make smoke`
CMD ["make", "smoke"]
