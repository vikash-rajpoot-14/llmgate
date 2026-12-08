"""Best-effort Langfuse ingestion. Prompt text is not sent."""

from __future__ import annotations

import base64
import hashlib
import uuid
from datetime import UTC, datetime
from decimal import Decimal

import httpx

from llmgate.config import Settings
from llmgate.logging import get_logger

logger = get_logger()


class LangfuseClient:
    def __init__(self, settings: Settings, client: httpx.AsyncClient) -> None:
        self.enabled = bool(settings.langfuse_enabled and settings.langfuse_public_key and settings.langfuse_secret_key)
        token = f"{settings.langfuse_public_key}:{settings.langfuse_secret_key}".encode()
        self._auth = base64.b64encode(token).decode("ascii")
        self._url = settings.langfuse_host.rstrip("/") + "/api/public/ingestion"
        self._client = client

    async def record(
        self,
        *,
        request_id: str,
        model: str,
        provider: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: Decimal,
        cache_status: str,
        key_prefix: str | None,
    ) -> None:
        if not self.enabled:
            return
        now = datetime.now(UTC).isoformat()
        trace_id = hashlib.sha256(request_id.encode("utf-8")).hexdigest()[:32]
        batch = {
            "batch": [
                {
                    "id": str(uuid.uuid4()),
                    "type": "trace-create",
                    "timestamp": now,
                    "body": {
                        "id": trace_id,
                        "name": "chat.completion",
                        "userId": key_prefix,
                        "metadata": {"provider": provider, "cache": cache_status},
                    },
                },
                {
                    "id": str(uuid.uuid4()),
                    "type": "generation-create",
                    "timestamp": now,
                    "body": {
                        "id": str(uuid.uuid4()),
                        "traceId": trace_id,
                        "name": model,
                        "model": model,
                        "usage": {
                            "promptTokens": prompt_tokens,
                            "completionTokens": completion_tokens,
                            "totalTokens": prompt_tokens + completion_tokens,
                        },
                        "metadata": {"cost_usd": str(cost_usd), "cache": cache_status},
                    },
                },
            ]
        }
        try:
            response = await self._client.post(
                self._url,
                json=batch,
                headers={"Authorization": f"Basic {self._auth}"},
                timeout=2.0,
            )
            response.raise_for_status()
        except Exception as exc:
            logger.warning("langfuse export failed", error=str(exc))
