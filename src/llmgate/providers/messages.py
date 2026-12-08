"""Turn OpenAI chat messages into provider-specific transcripts.

Used by Anthropic and Gemini before the HTTP call. System messages are
pulled out. Consecutive same-role turns are merged because those APIs
require alternating roles.
"""

from __future__ import annotations

from typing import Any

from llmgate.normalize import content_to_text


def split_system(messages: Any) -> tuple[str, list[dict[str, str]]]:
    """Pull system messages out of an OpenAI messages array.

    Args:
        messages: Raw list. Non-lists become empty.

    Returns:
        Tuple of joined system text and the remaining user/assistant turns. Tool roles become user text.

    Raises:
        Nothing.
    """
    system_parts: list[str] = []
    dialog: list[dict[str, str]] = []
    if not isinstance(messages, list):
        return "", []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", "user"))
        text = content_to_text(message.get("content"))
        if role == "system":
            system_parts.append(text)
            continue
        mapped = "assistant" if role == "assistant" else "user"
        if role == "tool":
            text = f"[tool result] {text}"
        dialog.append({"role": mapped, "content": text})
    return "\n".join(part for part in system_parts if part), dialog


def merge_roles(messages: list[dict[str, str]], *, first_role: str) -> list[dict[str, str]]:
    """Collapse consecutive same-role turns. Anthropic and Gemini require alternating roles.

    Args:
        messages: Already role-mapped turns.
        first_role: user for both Anthropic and Gemini.

    Returns:
        Turns whose first role is first_role. An empty dialog becomes a single placeholder turn.

    Raises:
        Nothing.
    """
    merged: list[dict[str, str]] = []
    for message in messages:
        if merged and merged[-1]["role"] == message["role"]:
            merged[-1]["content"] = merged[-1]["content"] + "\n" + message["content"]
        else:
            merged.append({"role": message["role"], "content": message["content"]})
    if not merged:
        return [{"role": first_role, "content": "(empty)"}]
    if merged[0]["role"] != first_role:
        merged.insert(0, {"role": first_role, "content": "(continued)"})
    return merged
