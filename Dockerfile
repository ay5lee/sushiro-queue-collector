FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY poller ./poller
COPY predictor ./predictor
COPY scripts ./scripts
COPY sql ./sql

CMD ["python", "-m", "poller"]
