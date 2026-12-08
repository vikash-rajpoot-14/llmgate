"""OpenAI-compatible request bodies the gateway accepts.

``GatewayService`` validates with these models first. Extra fields are
allowed so the OpenAI adapter can forward tools and future parameters.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    """One OpenAI message. Extra fields are kept so tool_call_id and names survive validation."""

    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, Any]] | None = None


class ChatCompletionRequest(BaseModel):
    """Fields the gateway validates before the pipeline. Unknown OpenAI fields are allowed and forwarded."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = None
    top_p: float | None = None
    n: int | None = None
    stream: bool = False
    stop: str | list[str] | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    seed: int | None = None
    user: str | None = None


class EmbeddingRequest(BaseModel):
    """Embeddings body. input may be a string or a list of strings or token ids."""

    model_config = ConfigDict(extra="allow")

    model: str
    input: str | list[Any]
    encoding_format: str | None = None
    dimensions: int | None = None
    user: str | None = None
