"""Classifier used only to prove the injection loader."""

from __future__ import annotations

from llmgate.guardrails.injection import InjectionVerdict


class AlwaysHigh:
    async def classify(self, text: str) -> InjectionVerdict:
        del text
        return InjectionVerdict(score=1.0, reasons=["custom"])
