"""Embedding functions used by the semantic cache.

The default embedder is a deterministic feature hash. It is not a neural
model. Point ``LLMGATE_EMBEDDING_PROVIDER`` at ``openai`` or ``gemini`` when
you want provider vectors, and set ``LLMGATE_SEMANTIC_CACHE_DIM`` to that
model's dimension.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from llmgate.providers.base import BaseProvider

_TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    """Anything that maps text to a fixed-length vector for the semantic cache."""

    dim: int

    async def embed(self, text: str) -> list[float]:
        """Embed one prompt.

        Args:
            text: Joined message text.

        Returns:
            Float vector of length dim.

        Raises:
            ValueError from ProviderEmbedder when the upstream dimension does not match.
        """
        ...


class LocalEmbedder:
    """Deterministic feature hash. Similar sentences land near each other.

    This is not a neural embedding model. It is the default so semantic cache works with no API key.
    """

    def __init__(self, dim: int = 128) -> None:
        if dim < 8:
            raise ValueError("embedding dimension must be at least 8")
        self.dim = dim

    async def embed(self, text: str) -> list[float]:
        """Async wrapper around embed_sync.

        Args:
            text: Prompt text.

        Returns:
            L2-normalized vector.

        Raises:
            Nothing.
        """
        return self.embed_sync(text)

    def embed_sync(self, text: str) -> list[float]:
        """Hash unigrams and bigrams into dim buckets with random signs, then L2-normalize.

        Args:
            text: Prompt text. Case is folded.

        Returns:
            A zero vector when the text has no alphanumeric tokens, otherwise a unit vector.

        Raises:
            Nothing.
        """
        vector = [0.0] * self.dim
        tokens = _TOKEN.findall(text.lower())
        if not tokens:
            return vector
        grams = list(tokens)
        grams.extend(f"{left}_{right}" for left, right in zip(tokens, tokens[1:], strict=False))
        for token in grams:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            number = int.from_bytes(digest, "little")
            index = number % self.dim
            sign = 1.0 if (number >> 8) & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class ProviderEmbedder:
    """Call a provider embeddings API for semantic-cache vectors.

    The vector length must equal semantic_cache_dim or the cache refuses the value.
    """

    def __init__(self, provider: BaseProvider, model: str, dim: int) -> None:
        self.provider = provider
        self.model = model
        self.dim = dim

    async def embed(self, text: str) -> list[float]:
        """Embed text with the configured provider, not via the public gateway route.

        Args:
            text: Prompt text.

        Returns:
            The first embedding from the provider payload.

        Raises:
            ValueError when the payload has no vector or the dimension mismatches.
        """
        result = await self.provider.embeddings(
            {"model": self.model, "input": text},
            upstream_model=self.model,
            public_model=self.model,
        )
        data = result.payload.get("data")
        if not isinstance(data, list) or not data or not isinstance(data[0], dict):
            raise ValueError("embedding provider returned no vectors")
        vector = data[0].get("embedding")
        if not isinstance(vector, list):
            raise ValueError("embedding provider returned no vectors")
        floats = [float(item) for item in vector if isinstance(item, int | float)]
        if len(floats) != self.dim:
            raise ValueError(f"embedding dimension {len(floats)} does not match semantic_cache_dim {self.dim}")
        return floats
