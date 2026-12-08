"""Uvicorn entrypoint. The app connects to Redis and Postgres on startup.

``uvicorn llmgate.main:app`` loads this module. The connection work happens
in the FastAPI lifespan, not at import.
"""

from llmgate.api.app import create_app

app = create_app()
