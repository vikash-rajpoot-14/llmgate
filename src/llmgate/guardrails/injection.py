"""Heuristic prompt-injection detector plus a loader for a replacement.

``GatewayService.chat`` calls ``InjectionGuard.inspect`` on the original
message text, before PII placeholders. Policy ``block`` raises.
``flag`` lets the call through and sets ``X-LLMGate-Injection: flagged``.
``off`` skips the classifier. This is a phrase list, not a model.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from typing import Protocol

# Each rule is (regex, weight, name). The score of a prompt is the
# highest matching weight, not the sum, so one strong phrase is enough
# and a pile of weak overlaps cannot runaway-score past 1.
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
    """Classifier output. score is 0..1. reasons lists the rule names that matched.

    The guard clears reasons when the score is under the threshold so callers can trust 'reasons means flagged'.
    """

    score: float
    reasons: list[str]

    @property
    def flagged(self) -> bool:
        """True when there is a positive score and at least one reason.

        Returns:
            bool.

        Raises:
            Nothing.
        """
        return self.score > 0 and bool(self.reasons)


class InjectionClassifier(Protocol):
    """Plug-in point. Implement classify and set LLMGATE_INJECTION_CLASSIFIER to module:Class."""

    async def classify(self, text: str) -> InjectionVerdict:
        """Score one prompt.

        Args:
            text: Original message text.

        Returns:
            InjectionVerdict.

        Raises:
            Nothing.
        """
        ...


class HeuristicInjectionClassifier:
    """Score is the strongest matching rule, capped at 1."""

    async def classify(self, text: str) -> InjectionVerdict:
        """Score text as the max weight of matching rules.

        Args:
            text: Original message text.

        Returns:
            Verdict with reasons for every rule that hit. Score is the strongest weight.

        Raises:
            Nothing.
        """
        reasons: list[str] = []
        score = 0.0
        for pattern, weight, name in _RULES:
            if pattern.search(text):
                reasons.append(name)
                score = max(score, weight)
        return InjectionVerdict(score=min(1.0, score), reasons=reasons)


class InjectionGuard:
    """Apply policy on top of whatever classifier is configured.

    A score under ``threshold`` is treated as clean even if the classifier
    returned reasons. The default threshold is 0.6, which is one strong rule.
    """

    def __init__(self, classifier: InjectionClassifier, *, policy: str, threshold: float) -> None:
        self.classifier = classifier
        self.policy = policy
        self.threshold = threshold

    async def inspect(self, text: str) -> InjectionVerdict:
        """Return a verdict the gateway can block or flag on.

        Args:
            text: Concatenated role-tagged messages, original wording.

        Returns:
            Empty reasons when the policy is off, the text is blank, or the
            score is under the threshold.

        Raises:
            Nothing from this method. The gateway raises if policy is block.
        """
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
