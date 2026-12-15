FROM python:3.12-slim

RUN apt-get update \
    && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY poller ./poller
COPY predictor ./predictor
COPY scripts ./scripts
COPY sql ./sql

RUN useradd -r -u 10001 appuser && chown -R appuser:appuser /app
USER appuser

CMD ["python", "-m", "poller"]
