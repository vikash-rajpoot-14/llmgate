"""Turn OpenAI chat messages into provider-specific transcripts."""

from __future__ import annotations

from typing import Any

from llmgate.normalize import content_to_text


def split_system(messages: Any) -> tuple[str, list[dict[str, str]]]:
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
