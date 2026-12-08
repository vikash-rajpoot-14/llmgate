"""Locust plan for the gateway or the mock upstream.

The host and the cache mode come from the environment so one file can measure
a direct mock call, a gateway miss, and a gateway exact-cache hit.
``docs/BENCHMARKS.md`` is the record of the run that used this file.
The script does not compute percentiles itself. Locust does.
"""

from __future__ import annotations

import os
import uuid

from locust import HttpUser, between, task


class ChatUser(HttpUser):
    wait_time = between(0.01, 0.05)

    def on_start(self) -> None:
        self.headers: dict[str, str] = {"Content-Type": "application/json"}
        key = os.environ.get("LLMGATE_BENCH_API_KEY", "")
        if key:
            self.headers["Authorization"] = f"Bearer {key}"
        if os.environ.get("LLMGATE_BENCH_CACHE") == "bypass":
            self.headers["X-LLMGate-Cache"] = "bypass"

    @task
    def chat(self) -> None:
        unique = os.environ.get("LLMGATE_BENCH_UNIQUE") == "1"
        content = f"ping {uuid.uuid4().hex}" if unique else "ping once"
        model = os.environ.get("LLMGATE_BENCH_MODEL", "mock-chat")
        self.client.post(
            "/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0,
            },
            headers=self.headers,
            name="/v1/chat/completions",
        )
