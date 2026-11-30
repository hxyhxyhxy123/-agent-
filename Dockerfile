FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./

COPY app/ ./app/
COPY static/ ./static/
COPY scripts/ ./scripts/
RUN pip install --no-cache-dir -e .
COPY data/ ./data/

EXPOSE 9900

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "9900"]
