"""Static list-price table.

These are operator-maintained estimates, not invoices pulled from providers.
Override them with ``LLMGATE_PRICING_JSON``. Amounts are USD per 1M tokens.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1,000,000 tokens. prompt_per_million and completion_per_million are separate."""

    prompt_per_million: Decimal
    completion_per_million: Decimal


# Illustrative public list prices circa 2025. They go stale. Override in config.
_DEFAULTS: dict[str, tuple[str, str]] = {
    "gpt-4o": ("2.50", "10.00"),
    "gpt-4o-mini": ("0.15", "0.60"),
    "claude-3-5-sonnet-latest": ("3.00", "15.00"),
    "claude-3-5-haiku-latest": ("0.80", "4.00"),
    "gemini-2.0-flash": ("0.10", "0.40"),
    "text-embedding-3-small": ("0.02", "0"),
    "text-embedding-004": ("0.02", "0"),
    "mock-chat": ("0", "0"),
}
_FALLBACK = ModelPrice(Decimal("1"), Decimal("2"))


def load_prices(raw_json: str = "") -> dict[str, ModelPrice]:
    """Start from the built-in table and overlay LLMGATE_PRICING_JSON.

    Args:
        raw_json: Object of {model: {prompt, completion}}. Empty keeps the defaults.

    Returns:
        Model name to ModelPrice. Unknown models later use the $1/$2 fallback inside usage_cost.

    Raises:
        ValueError when the JSON is not an object.
    """
    table = {name: ModelPrice(Decimal(prompt), Decimal(completion)) for name, (prompt, completion) in _DEFAULTS.items()}
    if not raw_json.strip():
        return table
    parsed = json.loads(raw_json)
    if not isinstance(parsed, dict):
        raise ValueError("LLMGATE_PRICING_JSON must be an object")
    for name, value in parsed.items():
        if not isinstance(name, str) or not isinstance(value, dict):
            raise ValueError("each price entry needs prompt and completion fields")
        prompt = value.get("prompt", value.get("prompt_per_million", "0"))
        completion = value.get("completion", value.get("completion_per_million", "0"))
        table[name] = ModelPrice(Decimal(str(prompt)), Decimal(str(completion)))
    return table


def usage_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    table: dict[str, ModelPrice],
) -> Decimal:
    """USD for one call from the static table.

    Unknown models use $1 / $2 per million tokens so a new model name still
    produces a number. Cache hits should pass zeros or skip this; the gateway
    passes a computed cost only for provider calls and stores 0 on a hit.

    Args:
        model: Public model name.
        prompt_tokens: Provider usage, or the character estimate when it omitted usage.
        completion_tokens: Same, for the assistant side.
        table: Result of ``load_prices``.

    Returns:
        Quantized to 8 decimal places so it fits ``Numeric(16, 8)``.

    Raises:
        Nothing.
    """
    price = table.get(model, _FALLBACK)
    prompt = Decimal(prompt_tokens) * price.prompt_per_million
    completion = Decimal(completion_tokens) * price.completion_per_million
    total = (prompt + completion) / Decimal(1_000_000)
    return total.quantize(Decimal("0.00000001"))
