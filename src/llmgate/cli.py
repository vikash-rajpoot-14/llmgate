"""Administration commands for virtual keys and usage.

Talks to the same Postgres tables as ``/admin``. It does not go through
the HTTP pipeline, so it does not bill tokens or call a provider.
"""

from __future__ import annotations

import asyncio
from decimal import Decimal

import typer
from sqlalchemy.ext.asyncio import AsyncEngine

from llmgate.auth.keys import KeyInfo, KeyService
from llmgate.auth.usage import UsageService, UsageSummary
from llmgate.config import get_settings
from llmgate.db.migrate import upgrade_database_async
from llmgate.db.session import create_schema, make_engine, make_session_factory

app = typer.Typer(no_args_is_help=True, help="Administer LLMGate keys and usage.")
keys_app = typer.Typer(no_args_is_help=True, help="Create, list, and revoke virtual API keys.")
app.add_typer(keys_app, name="keys")


@keys_app.command("create")
def create_key(
    name: str = typer.Option(..., "--name", help="Human-readable name."),
    rpm: int = typer.Option(60, "--rpm", help="Requests per minute."),
    tpm: int = typer.Option(100_000, "--tpm", help="Tokens per minute."),
    budget: float | None = typer.Option(None, "--budget", help="USD budget for the current 30-day window."),
    models: str = typer.Option("", "--models", help="Comma-separated model allowlist. Empty allows all."),
) -> None:
    """Create a key. The secret is printed once."""
    info, raw = asyncio.run(_create(name=name, rpm=rpm, tpm=tpm, budget=budget, models=_split(models)))
    typer.echo(f"id: {info.id}")
    typer.echo(f"prefix: {info.prefix}")
    typer.echo(f"api_key: {raw}")


@keys_app.command("list")
def list_keys() -> None:
    """List keys. Secrets are not stored and are not shown."""
    rows = asyncio.run(_list())
    if not rows:
        typer.echo("no keys")
        return
    for info in rows:
        budget = "unlimited" if info.budget_usd is None else str(info.budget_usd)
        models = ",".join(info.models) if info.models else "*"
        state = "active" if info.is_active else "revoked"
        typer.echo(
            f"{info.id}  {info.prefix}  {info.name}  rpm={info.rpm_limit}  "
            f"tpm={info.tpm_limit}  spent={info.spent_usd}  budget={budget}  "
            f"models={models}  {state}"
        )


@keys_app.command("revoke")
def revoke_key(key_id: str) -> None:
    """Revoke a key by id."""
    revoked = asyncio.run(_revoke(key_id))
    if not revoked:
        typer.echo("key not found or already revoked")
        raise typer.Exit(code=1)
    typer.echo(f"revoked: {key_id}")


@app.command("usage")
def usage(
    key_id: str | None = typer.Option(None, "--key-id"),
    hours: int = typer.Option(24, "--hours"),
) -> None:
    """Show summed usage from Postgres."""
    summary = asyncio.run(_usage(key_id, hours))
    typer.echo(f"requests: {summary.requests}")
    typer.echo(f"prompt_tokens: {summary.prompt_tokens}")
    typer.echo(f"completion_tokens: {summary.completion_tokens}")
    typer.echo(f"cost_usd: {summary.cost_usd}")
    for row in summary.by_model:
        typer.echo(f"model: {row.model} requests={row.requests} tokens={row.total_tokens} cost={row.cost_usd}")


async def _resources() -> tuple[AsyncEngine, KeyService, UsageService]:
    settings = get_settings()
    engine = make_engine(settings.database_url)
    if settings.database_url.startswith("sqlite"):
        await create_schema(engine)
    else:
        await upgrade_database_async()
    factory = make_session_factory(engine)
    return engine, KeyService(factory), UsageService(factory)


async def _create(
    *,
    name: str,
    rpm: int,
    tpm: int,
    budget: float | None,
    models: list[str],
) -> tuple[KeyInfo, str]:
    engine, keys, _usage_service = await _resources()
    try:
        amount = None if budget is None else Decimal(str(budget))
        return await keys.create(
            name=name,
            rpm_limit=rpm,
            tpm_limit=tpm,
            budget_usd=amount,
            models=models,
        )
    finally:
        await engine.dispose()


async def _list() -> list[KeyInfo]:
    engine, keys, _usage_service = await _resources()
    try:
        return await keys.list_keys()
    finally:
        await engine.dispose()


async def _revoke(key_id: str) -> bool:
    engine, keys, _usage_service = await _resources()
    try:
        return await keys.revoke(key_id)
    finally:
        await engine.dispose()


async def _usage(key_id: str | None, hours: int) -> UsageSummary:
    engine, _keys, usage_service = await _resources()
    try:
        return await usage_service.summary(key_id=key_id, hours=hours)
    finally:
        await engine.dispose()


def _split(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]
