"""FastAPI application factory.

Lifespan is where a real process opens Redis, Postgres, and the semantic
index, then seeds the demo key. Tests pass a ready ``AppContext`` and skip
that. GatewayError becomes the OpenAI error JSON here, not in the route.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from llmgate import __version__
from llmgate.api.middleware import RequestContextMiddleware
from llmgate.api.routes import admin_router, meta_router, openai_router
from llmgate.auth.keys import KeyService
from llmgate.config import Settings, get_settings
from llmgate.context import AppContext, build_context
from llmgate.db.migrate import upgrade_database_async
from llmgate.db.session import create_schema
from llmgate.errors import GatewayError
from llmgate.logging import configure_logging, get_logger
from llmgate.observability.tracing import setup_tracing
from llmgate.services.gateway import note_error, public_error

logger = get_logger()


def create_app(settings: Settings | None = None, context: AppContext | None = None) -> FastAPI:
    """Build the FastAPI app. Pass context in tests to skip real Redis and Postgres.

    Args:
        settings: None reads LLMGATE_* via get_settings.
        context: Prebuilt AppContext. Lifespan will not open new connections.

    Returns:
        FastAPI app with request-id middleware and the three routers.

    Raises:
        ValueError from Settings if production is configured with the demo token.
    """
    resolved = settings or get_settings()
    configure_logging(resolved.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        created = False
        if getattr(app.state, "ctx", None) is None:
            if resolved.run_migrations:
                await upgrade_database_async()
            app.state.ctx = await build_context(resolved)
            created = True
            if not resolved.run_migrations and resolved.database_url.startswith("sqlite"):
                await create_schema(app.state.ctx.engine)
            await app.state.ctx.gateway.semantic_cache.setup()
            if resolved.demo_key:
                await _seed_demo(app.state.ctx.keys, resolved.demo_key)
        else:
            await app.state.ctx.gateway.semantic_cache.setup()
        for note in resolved.insecure_defaults():
            logger.warning("insecure default", detail=note)
        try:
            yield
        finally:
            if created:
                await app.state.ctx.aclose()

    app = FastAPI(title="LLMGate", version=__version__, lifespan=lifespan)
    app.state.settings = resolved
    app.state.ctx = context
    app.add_middleware(RequestContextMiddleware)
    setup_tracing(app, resolved)
    app.include_router(meta_router)
    app.include_router(openai_router)
    app.include_router(admin_router)

    @app.exception_handler(GatewayError)
    async def on_gateway_error(request: Request, exc: GatewayError) -> JSONResponse:
        ctx: AppContext | None = getattr(request.app.state, "ctx", None)
        if ctx is not None:
            note_error(ctx.metrics, model="unknown", status_code=exc.status_code)
            for name, state in ctx.gateway.router.breakers.snapshot().items():
                ctx.metrics.circuit.labels(provider=name).set(1 if state == "open" else 0)
        response = public_error(exc)
        request_id = getattr(request.state, "request_id", "")
        if isinstance(request_id, str) and request_id:
            response.headers["X-Request-Id"] = request_id
        return response

    return app


async def _seed_demo(keys: KeyService, raw_key: str) -> None:
    from llmgate.auth.keys import hash_api_key

    existing = await keys._by_hash(hash_api_key(raw_key))
    if existing is not None:
        return
    await keys.create(
        name="demo",
        rpm_limit=1_000_000,
        tpm_limit=100_000_000,
        budget_usd=None,
        models=[],
        raw_key=raw_key,
    )
