FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml LICENSE README.md ./
COPY src ./src
COPY benchmarks ./benchmarks
COPY tests ./tests

RUN pip install --no-cache-dir -e ".[dev]"

CMD ["pytest", "-q"]
