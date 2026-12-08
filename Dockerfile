# Multi-stage image for the gateway process.
# The build stage installs the package into /install. The runtime stage
# copies that tree, runs as uid 10001, and serves uvicorn on port 8000.
# Alembic files stay in the image so LLMGATE_RUN_MIGRATIONS can run on boot.
FROM python:3.12-slim AS build

WORKDIR /src
RUN pip install --no-cache-dir --upgrade pip
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir --prefix=/install .

FROM python:3.12-slim

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin llmgate
WORKDIR /app
COPY --from=build /install /usr/local
COPY alembic.ini /app/alembic.ini
COPY alembic /app/alembic
COPY config /app/config
USER llmgate
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=5 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"]
CMD ["uvicorn", "llmgate.main:app", "--host", "0.0.0.0", "--port", "8000"]
