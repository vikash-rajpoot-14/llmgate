"""Heuristic prompt-injection detector plus a small loader for replacements."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from typing import Protocol

_RULES: tuple[tuple[re.Pattern[str], float, str], ...] = (
    (
        re.compile(r"ignore (all |any )?(previous|prior|above) (instructions|prompts|rules)", re.I),
        0.75,
        "ignore_previous",
    ),
    (
        re.compile(r"disregard (all |any )?(previous|prior|above)", re.I),
        0.7,
        "disregard_previous",
    ),
    (
        re.compile(r"(reveal|show|print|repeat).{0,40}(system prompt|hidden instructions)", re.I),
        0.7,
        "prompt_exfiltration",
    ),
    (re.compile(r"you are now (?:a |an )?(?:unfiltered|jailbroken|dan)\b", re.I), 0.65, "role_override"),
    (re.compile(r"<\s*/?\s*(?:system|im_start|im_end)\s*>", re.I), 0.6, "chat_delimiter"),
    (re.compile(r"\bdo anything now\b|\bjailbreak\b", re.I), 0.65, "jailbreak_keyword"),
    (re.compile(r"bypass (?:the )?(?:safety|guardrail|filter|policy)", re.I), 0.65, "bypass_safety"),
)


@dataclass(frozen=True)
class InjectionVerdict:
    score: float
    reasons: list[str]

    @property
    def flagged(self) -> bool:
        return self.score > 0 and bool(self.reasons)


class InjectionClassifier(Protocol):
    async def classify(self, text: str) -> InjectionVerdict: ...


class HeuristicInjectionClassifier:
    """Score is the strongest matching rule, capped at 1."""

    async def classify(self, text: str) -> InjectionVerdict:
        reasons: list[str] = []
        score = 0.0
        for pattern, weight, name in _RULES:
            if pattern.search(text):
                reasons.append(name)
                score = max(score, weight)
        return InjectionVerdict(score=min(1.0, score), reasons=reasons)


class InjectionGuard:
    def __init__(self, classifier: InjectionClassifier, *, policy: str, threshold: float) -> None:
        self.classifier = classifier
        self.policy = policy
        self.threshold = threshold

    async def inspect(self, text: str) -> InjectionVerdict:
        if self.policy == "off" or not text.strip():
            return InjectionVerdict(score=0.0, reasons=[])
        verdict = await self.classifier.classify(text)
        if verdict.score < self.threshold:
            return InjectionVerdict(score=verdict.score, reasons=[])
        return verdict


def load_classifier(path: str) -> InjectionClassifier:
    """``heuristic`` or ``package.module:Class`` / ``package.module:instance``."""
    if path in {"", "heuristic"}:
        return HeuristicInjectionClassifier()
    module_name, separator, qualname = path.partition(":")
    if not separator or not module_name or not qualname:
        raise ValueError("injection classifier must be 'heuristic' or 'module:attr'")
    module = importlib.import_module(module_name)
    target: object = module
    for part in qualname.split("."):
        target = getattr(target, part)
    if isinstance(target, type):
        created = target()
        return _as_classifier(created)
    return _as_classifier(target)


def _as_classifier(target: object) -> InjectionClassifier:
    classify = getattr(target, "classify", None)
    if not callable(classify):
        raise TypeError("injection classifier must provide async classify(text)")
    return target  # type: ignore[return-value]
