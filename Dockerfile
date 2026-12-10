FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY config.example.yaml config.mock.yaml ./
COPY deploy ./deploy
COPY docs ./docs
COPY scripts ./scripts

RUN mkdir -p /app/data /app/models

ENTRYPOINT ["python", "-m", "pet_guard"]
CMD ["--config", "config.mock.yaml", "--mock"]
