"""Minimal SSE reader shared by the three provider adapters.

Providers disagree on event names. They agree on blank-line-separated
blocks and ``data:`` lines. This iterator yields the joined data payload
and leaves the JSON mapping to each adapter.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx


async def iter_sse_data(response: httpx.Response) -> AsyncIterator[str]:
    """Yield each SSE ``data:`` payload, joined if a event spans several lines."""
    buffer = ""
    async for piece in response.aiter_text():
        buffer += piece
        while "\n\n" in buffer:
            raw, buffer = buffer.split("\n\n", 1)
            data = _data_payload(raw)
            if data is not None:
                yield data
    leftover = buffer.strip()
    if leftover:
        data = _data_payload(leftover)
        if data is not None:
            yield data


def _data_payload(raw: str) -> str | None:
    lines: list[str] = []
    for line in raw.split("\n"):
        if line.startswith("data:"):
            lines.append(line[5:].lstrip())
    if not lines:
        return None
    return "\n".join(lines)
