from __future__ import annotations

from decimal import Decimal

import httpx
import pytest
import respx
from fastapi import FastAPI
from tests.fakes import FakeRedis
from typer.testing import CliRunner

from llmgate.auth.rate_limit import RateLimiter
from llmgate.cli import app
from llmgate.config import Settings, reset_settings_cache
from llmgate.db.migrate import find_alembic_ini, upgrade_database
from llmgate.errors import RateLimitError
from llmgate.observability.langfuse import LangfuseClient
from llmgate.observability.tracing import setup_tracing


def test_production_settings_reject_defaults() -> None:
    with pytest.raises(ValueError):
        Settings(environment="production", admin_token="change-me")
    with pytest.raises(ValueError):
        Settings(environment="production", admin_token="real-token", auth_enabled=False)
    with pytest.raises(ValueError):
        Settings(environment="production", admin_token="real-token", demo_key="lg_x")
    with pytest.raises(ValueError):
        Settings(injection_policy="maybe")


def test_cli_key_lifecycle(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    database = tmp_path / "gate.db"
    monkeypatch.setenv("LLMGATE_DATABASE_URL", f"sqlite+aiosqlite:///{database}")
    reset_settings_cache()
    runner = CliRunner()
    try:
        created = runner.invoke(app, ["keys", "create", "--name", "dev", "--rpm", "9", "--tpm", "90"])
        assert created.exit_code == 0, created.stdout
        assert "api_key:" in created.stdout
        key_id = next(line.split(":", 1)[1].strip() for line in created.stdout.splitlines() if line.startswith("id:"))
        listed = runner.invoke(app, ["keys", "list"])
        assert listed.exit_code == 0
        assert "dev" in listed.stdout
        usage = runner.invoke(app, ["usage", "--hours", "6"])
        assert usage.exit_code == 0
        assert "requests: 0" in usage.stdout
        revoked = runner.invoke(app, ["keys", "revoke", key_id])
        assert revoked.exit_code == 0
        missing = runner.invoke(app, ["keys", "revoke", key_id])
        assert missing.exit_code == 1
    finally:
        reset_settings_cache()


def test_migrations_entrypoint(monkeypatch: pytest.MonkeyPatch) -> None:
    assert find_alembic_ini().name == "alembic.ini"
    monkeypatch.setattr("llmgate.db.migrate.command.upgrade", lambda config, revision: None)
    upgrade_database()


def test_tracing_disabled_and_enabled() -> None:
    traced = FastAPI()
    setup_tracing(traced, Settings(environment="test", admin_token="x", otel_enabled=False))
    setup_tracing(traced, Settings(environment="test", admin_token="x", otel_enabled=True, otel_endpoint=""))


@pytest.mark.asyncio
async def test_rate_limiter_and_langfuse(monkeypatch: pytest.MonkeyPatch) -> None:
    del monkeypatch
    redis = FakeRedis()
    clock = {"now": 1_000.0}
    limiter = RateLimiter(redis, prefix="t", clock=lambda: clock["now"])
    await limiter.consume("key", rpm_limit=1, tpm_limit=10, token_cost=4)
    with pytest.raises(RateLimitError):
        await limiter.consume("key", rpm_limit=1, tpm_limit=10, token_cost=1)
    clock["now"] += 61
    await limiter.consume("key", rpm_limit=1, tpm_limit=10, token_cost=1)
    await limiter.charge_tokens("key", tpm_limit=10, token_cost=3)

    settings = Settings(
        environment="test",
        admin_token="x",
        langfuse_enabled=True,
        langfuse_public_key="pk",
        langfuse_secret_key="sk",
        langfuse_host="https://langfuse.test",
    )
    async with httpx.AsyncClient() as client:
        sink = LangfuseClient(settings, client)
        with respx.mock:
            route = respx.post("https://langfuse.test/api/public/ingestion").mock(
                return_value=httpx.Response(200, json={"ok": True})
            )
            await sink.record(
                request_id="abc",
                model="gpt-4o-mini",
                provider="openai",
                prompt_tokens=1,
                completion_tokens=1,
                cost_usd=Decimal("0.1"),
                cache_status="miss",
                key_prefix="lg_demo",
            )
            assert route.called
        disabled = LangfuseClient(Settings(environment="test", admin_token="x"), client)
        await disabled.record(
            request_id="abc",
            model="m",
            provider="p",
            prompt_tokens=0,
            completion_tokens=0,
            cost_usd=Decimal("0"),
            cache_status="off",
            key_prefix=None,
        )
