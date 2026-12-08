"""Uvicorn entrypoint. The app connects to Redis and Postgres on startup."""

from llmgate.api.app import create_app

app = create_app()
