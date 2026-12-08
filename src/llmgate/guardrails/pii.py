"""Regex redaction for common PII, with an optional restore map.

``GatewayService.chat`` redacts a copy of the messages before the provider
call and keeps the placeholder map. If ``pii_restore_in_response`` is on,
placeholders the model echoed are swapped back in the answer only.
The cache fingerprint uses the original text, so two different emails do
not share an entry just because both became ``[EMAIL_1]``.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Order in PiiRedactor._patterns is priority when two patterns overlap.
# A card-shaped run of digits is checked with Luhn before it is redacted,
# and a 12-digit Aadhaar candidate must pass Verhoeff. Bare digit strings
# that fail those checks are left alone.
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
# 13-19 digits, spaces or dashes allowed. Luhn rejects random long numbers.
_CARD = re.compile(r"\b(?:\d[ \-]*){13,19}\b")
# 12 digits, optional groups of four. Verhoeff is what makes it an Aadhaar candidate.
_AADHAAR = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
# Indian PAN: five letters, four digits, one letter.
_PAN = re.compile(r"\b[A-Za-z]{5}[0-9]{4}[A-Za-z]\b")
# Grouped phones, E.164, +91 mobiles, and 0-prefixed Indian mobiles.
# A bare 10-digit number is not matched, to avoid eating order ids.
_PHONE = re.compile(
    r"(?:\+\d{1,3}[\s\-]?)?(?:\(?\d{2,4}\)?[\s\-])\d{3,4}[\s\-]\d{3,4}\b"
    r"|\+\d{10,15}\b"
    r"|\+91[\s\-]?[6-9]\d{9}\b"
    r"|\b0[6-9]\d{9}\b"
)
_IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b")

# Verhoeff tables used by Aadhaar.
_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def verhoeff_ok(number: str) -> bool:
    """True when ``number`` passes the Verhoeff checksum used by Aadhaar.

    Args:
        number: Digits only. The caller strips spaces.

    Returns:
        True if the checksum digit matches. False means "not an Aadhaar".

    Raises:
        ValueError: A non-digit slipped through.
    """
    checksum = 0
    for index, char in enumerate(reversed(number)):
        checksum = _D[checksum][_P[index % 8][int(char)]]
    return checksum == 0


def luhn_ok(number: str) -> bool:
    """True when the digits pass Luhn and the length looks like a card.

    Doubles every second digit from the right and subtracts 9 when that
    product is over 9. A valid test number is ``4242424242424242``.

    Args:
        number: May contain spaces or dashes; only digits are scored.

    Returns:
        False for lengths outside 13-19 or a bad checksum.

    Raises:
        Nothing.
    """
    digits = [int(char) for char in number if char.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _digits(value: str) -> str:
    return "".join(char for char in value if char.isdigit())


def _card_ok(value: str) -> bool:
    return luhn_ok(_digits(value))


def _aadhaar_ok(value: str) -> bool:
    digits = _digits(value)
    return len(digits) == 12 and verhoeff_ok(digits)


@dataclass(frozen=True)
class _Pattern:
    kind: str
    regex: re.Pattern[str]
    priority: int
    accept: Callable[[str], bool]


@dataclass(frozen=True)
class _Hit:
    start: int
    end: int
    kind: str
    value: str
    priority: int


class PiiRedactor:
    """Replace matched spans with ``[KIND_n]`` and remember the originals.

    Lower ``priority`` wins when two matches start at the same index.
    A later match that overlaps an earlier one is dropped.
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._patterns = (
            _Pattern("EMAIL", _EMAIL, 1, lambda _value: True),
            _Pattern("CARD", _CARD, 2, _card_ok),
            _Pattern("AADHAAR", _AADHAAR, 3, _aadhaar_ok),
            _Pattern("SSN", _SSN, 4, lambda _value: True),
            _Pattern("PAN", _PAN, 5, lambda _value: True),
            _Pattern("PHONE", _PHONE, 6, lambda _value: True),
            _Pattern("IP", _IPV4, 7, lambda _value: True),
        )

    def redact(self, text: str, mapping: dict[str, str], counters: dict[str, int]) -> str:
        """Replace matches in one string and record placeholder to original.

        Args:
            text: One content string.
            mapping: Mutated. Placeholder to original value.
            counters: Mutated. Per-kind counter so placeholders stay unique.

        Returns:
            Text with [KIND_n] tokens, or the input when redaction is off.

        Raises:
            Nothing.
        """
        if not self.enabled or not text:
            return text
        hits = self._hits(text)
        if not hits:
            return text
        pieces: list[str] = []
        cursor = 0
        for hit in hits:
            pieces.append(text[cursor : hit.start])
            counters[hit.kind] = counters.get(hit.kind, 0) + 1
            token = f"[{hit.kind}_{counters[hit.kind]}]"
            mapping[token] = hit.value
            pieces.append(token)
            cursor = hit.end
        pieces.append(text[cursor:])
        return "".join(pieces)

    def redact_messages(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
        """Deep-copy messages and redact string content and text parts.

        Args:
            messages: Original messages. Not mutated.

        Returns:
            Tuple of the copy and the placeholder map.

        Raises:
            Nothing.
        """
        cloned: list[dict[str, Any]] = copy.deepcopy(messages)
        mapping: dict[str, str] = {}
        counters: dict[str, int] = {}
        if not self.enabled:
            return cloned, mapping
        for message in cloned:
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = self.redact(content, mapping, counters)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        part["text"] = self.redact(part["text"], mapping, counters)
        return cloned, mapping

    def redact_text(self, text: str) -> tuple[str, dict[str, str]]:
        """Redact one string, as embeddings do.

        Args:
            text: Input text.

        Returns:
            Tuple of redacted text and the placeholder map.

        Raises:
            Nothing.
        """
        mapping: dict[str, str] = {}
        return self.redact(text, mapping, {}), mapping

    def _hits(self, text: str) -> list[_Hit]:
        found: list[_Hit] = []
        for pattern in self._patterns:
            for match in pattern.regex.finditer(text):
                value = match.group(0)
                if not pattern.accept(value):
                    continue
                found.append(
                    _Hit(
                        start=match.start(),
                        end=match.end(),
                        kind=pattern.kind,
                        value=value,
                        priority=pattern.priority,
                    )
                )
        found.sort(key=lambda hit: (hit.start, hit.priority, -(hit.end - hit.start)))
        chosen: list[_Hit] = []
        cursor = 0
        for hit in found:
            if hit.start < cursor:
                continue
            chosen.append(hit)
            cursor = hit.end
        return chosen


def restore_text(text: str, mapping: dict[str, str]) -> str:
    """Swap placeholders back to the original values.

    Args:
        text: Model output.
        mapping: From redact.

    Returns:
        Text with originals restored. Unknown placeholders stay.

    Raises:
        Nothing.
    """
    restored = text
    for placeholder, original in mapping.items():
        restored = restored.replace(placeholder, original)
    return restored


def restore_payload(payload: dict[str, Any], mapping: dict[str, str]) -> dict[str, Any]:
    """Restore PII inside choices[].message.content.

    Args:
        payload: OpenAI chat object.
        mapping: From redact. Empty mapping returns the same object.

    Returns:
        A deep copy when there is something to restore.

    Raises:
        Nothing.
    """
    if not mapping:
        return payload
    cloned: dict[str, Any] = copy.deepcopy(payload)
    choices = cloned.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                message["content"] = restore_text(message["content"], mapping)
    return cloned
