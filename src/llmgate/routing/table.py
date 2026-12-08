"""Which provider serves a public model name, and in what order.

``GET /v1/models`` lists the names. ``Router.resolve`` walks the targets
for a chat or embeddings call. Unknown names use the default provider.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llmgate.config import Settings

DEFAULT_ROUTES: dict[str, Any] = {
    "models": {
        "gpt-4o": {"targets": [{"provider": "openai", "model": "gpt-4o"}]},
        "gpt-4o-mini": {
            "targets": [
                {"provider": "openai", "model": "gpt-4o-mini"},
                {"provider": "anthropic", "model": "claude-3-5-haiku-latest"},
            ]
        },
        "claude-3-5-haiku-latest": {
            "targets": [
                {"provider": "anthropic", "model": "claude-3-5-haiku-latest"},
                {"provider": "openai", "model": "gpt-4o-mini"},
            ]
        },
        "claude-3-5-sonnet-latest": {"targets": [{"provider": "anthropic", "model": "claude-3-5-sonnet-latest"}]},
        "gemini-2.0-flash": {
            "targets": [
                {"provider": "gemini", "model": "gemini-2.0-flash"},
                {"provider": "openai", "model": "gpt-4o-mini"},
            ]
        },
        "mock-chat": {"targets": [{"provider": "openai", "model": "mock-chat"}]},
        "text-embedding-3-small": {"targets": [{"provider": "openai", "model": "text-embedding-3-small"}]},
        "text-embedding-004": {"targets": [{"provider": "gemini", "model": "text-embedding-004"}]},
    }
}


@dataclass(frozen=True)
class Target:
    """One hop in a fallback chain: which adapter, and the upstream model id."""

    provider: str
    model: str


@dataclass(frozen=True)
class RouteTable:
    """Public model name to an ordered tuple of targets.

    Names missing from the table use default_provider and the same model id.
    """

    models: dict[str, tuple[Target, ...]]
    default_provider: str

    def resolve(self, model: str) -> tuple[Target, ...]:
        """Return the chain for model, or a single default hop.

        Args:
            model: Public model name from the client.

        Returns:
            At least one Target.

        Raises:
            Nothing.
        """
        found = self.models.get(model)
        if found:
            return found
        return (Target(self.default_provider, model),)

    def public_models(self) -> list[str]:
        """Sorted names that appear in the table. GET /v1/models uses this.

        Returns:
            List of model ids.

        Raises:
            Nothing.
        """
        return sorted(self.models)


def load_route_table(settings: Settings) -> RouteTable:
    """Load routes from LLMGATE_ROUTES_JSON, then a file, then the built-in DEFAULT_ROUTES.

    Args:
        settings: routes_json, routes_path, and default_provider.

    Returns:
        RouteTable.

    Raises:
        ValueError when the JSON is not an object. json.JSONDecodeError on broken JSON.
    """
    payload: Any = DEFAULT_ROUTES
    if settings.routes_json.strip():
        payload = json.loads(settings.routes_json)
    else:
        path = _routes_file(settings)
        if path is not None:
            payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("route configuration must be a JSON object")
    models_raw = payload.get("models", {})
    if not isinstance(models_raw, dict):
        raise ValueError("route configuration models must be an object")
    models: dict[str, tuple[Target, ...]] = {}
    for name, spec in models_raw.items():
        if not isinstance(name, str) or not isinstance(spec, dict):
            continue
        targets = _targets(spec.get("targets"))
        if targets:
            models[name] = tuple(targets)
    return RouteTable(models=models, default_provider=settings.default_provider)


def _targets(raw: Any) -> list[Target]:
    if not isinstance(raw, list):
        return []
    targets: list[Target] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        provider = item.get("provider")
        model = item.get("model")
        if isinstance(provider, str) and isinstance(model, str):
            targets.append(Target(provider, model))
    return targets


def _routes_file(settings: Settings) -> Path | None:
    candidates: list[Path] = []
    if settings.routes_path:
        candidates.append(Path(settings.routes_path))
    candidates.append(Path.cwd() / "config" / "routes.json")
    candidates.append(Path(__file__).resolve().parents[3] / "config" / "routes.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None
