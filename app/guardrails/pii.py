"""Redact bank details and personal data before model calls and logs.

Two backends with the same interface:

* ``PresidioRedactor``  spaCy NER (PERSON) plus pattern recognisers for Indian
  bank accounts, IFSC, SWIFT, PAN and Aadhaar on top of Presidio's built-ins.
  Used for text sent to models.
* ``RegexRedactor``     patterns only, microseconds per call. Used for every log
  line, and as the model-path fallback when Presidio is not installed.

Business identifiers needed for matching (GSTIN, PO numbers, invoice numbers,
amounts) are deliberately left alone. Original values are never returned or
stored; results carry only entity types and counts.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol

log = logging.getLogger(__name__)


@dataclass
class RedactionResult:
    text: str
    entities: Counter[str] = field(default_factory=Counter)

    @property
    def count(self) -> int:
        return sum(self.entities.values())


class Redactor(Protocol):
    name: str

    def redact(self, text: str, allow: list[str] | None = None) -> RedactionResult: ...


def _luhn_ok(digits: str) -> bool:
    nums = [int(d) for d in digits][::-1]
    total = sum(nums[0::2]) + sum(sum(divmod(2 * d, 10)) for d in nums[1::2])
    return total % 10 == 0


# (entity, pattern, group to replace). Order matters: specific before generic.
_PATTERNS: list[tuple[str, re.Pattern[str], int]] = [
    ("BANK_ACCOUNT", re.compile(
        r"(?i)\b(?:a/?c|acct|account)\s*(?:no\.?|number|#)?\s*[:#-]?\s*(\d[\d\s-]{7,20}\d)"), 1),
    ("IBAN", re.compile(r"\b([A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,3})?)\b"), 1),
    ("IFSC", re.compile(r"\b([A-Z]{4}0[A-Z0-9]{6})\b"), 1),
    ("SWIFT", re.compile(r"(?i)\b(?:swift|bic)\s*(?:code)?\s*[:#-]?\s*([A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?)\b"), 1),
    ("CARD", re.compile(r"\b((?:\d[ -]?){12,18}\d)\b"), 1),
    ("EMAIL", re.compile(r"\b([\w.+-]+@[\w-]+(?:\.[\w-]+)+)\b"), 1),
    ("PHONE", re.compile(r"(\+\d{1,3}[\s-]?\d{2,5}[\s-]?\d{3,5}(?:[\s-]?\d{2,5})?|\b[6-9]\d{4}[\s-]?\d{5}\b)"), 1),
    ("AADHAAR", re.compile(r"\b(\d{4}\s\d{4}\s\d{4})\b"), 1),
    ("PAN", re.compile(r"\b([A-Z]{5}\d{4}[A-Z])\b"), 1),
    ("PERSON", re.compile(
        # Same line only: "Regards,\nAccounts Payable" is a sign-off, not a person.
        r"(?:\b(?:Contact|Attn|Attention|Questions\?|Regards,?|Contact person)[ \t]*:?[ \t]*)"
        r"([A-Z][a-z]+(?:[ \t][A-Z][a-z]+){1,2})"), 1),
]


class RegexRedactor:
    name = "regex"

    def redact(self, text: str, allow: list[str] | None = None) -> RedactionResult:
        counts: Counter[str] = Counter()
        allowed = {a.lower() for a in (allow or [])}

        for entity, pattern, group in _PATTERNS:
            def _sub(m: re.Match[str], entity: str = entity, group: int = group) -> str:
                value = m.group(group)
                if value.lower() in allowed:
                    return m.group(0)
                if entity == "CARD" and not _luhn_ok(re.sub(r"\D", "", value)):
                    return m.group(0)
                counts[entity] += 1
                start, end = m.span(group)
                s0 = m.start(0)
                whole = m.group(0)
                return whole[: start - s0] + f"<{entity}>" + whole[end - s0 :]

            text = pattern.sub(_sub, text)
        return RedactionResult(text, counts)


class PresidioRedactor:
    """Presidio analyzer + anonymizer with India-specific recognisers."""

    name = "presidio"
    ENTITIES = [
        # EMAIL_ADDRESS is left to the regex pass: Presidio's email recogniser
        # fetches the public-suffix list over the network on first use.
        "PERSON", "PHONE_NUMBER", "IBAN_CODE", "CREDIT_CARD",
        "IN_BANK_ACCOUNT", "IN_IFSC", "SWIFT_CODE", "IN_PAN", "IN_AADHAAR",
    ]

    def __init__(self, spacy_model: str = "en_core_web_sm") -> None:
        from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
        from presidio_analyzer.nlp_engine import NlpEngineProvider
        from presidio_anonymizer import AnonymizerEngine

        provider = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": spacy_model}],
        })
        self._analyzer = AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["en"])
        custom = [
            PatternRecognizer(
                supported_entity="IN_BANK_ACCOUNT",
                patterns=[Pattern("acct", r"\b\d{9,18}\b", 0.3)],
                context=["account", "a/c", "acct", "bank", "remit"],
            ),
            PatternRecognizer(supported_entity="IN_IFSC", patterns=[Pattern("ifsc", r"\b[A-Z]{4}0[A-Z0-9]{6}\b", 0.85)]),
            PatternRecognizer(
                supported_entity="SWIFT_CODE",
                patterns=[Pattern("swift", r"\b[A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?\b", 0.3)],
                context=["swift", "bic"],
            ),
            PatternRecognizer(supported_entity="IN_PAN", patterns=[Pattern("pan", r"\b[A-Z]{5}\d{4}[A-Z]\b", 0.6)]),
            PatternRecognizer(supported_entity="IN_AADHAAR", patterns=[Pattern("aadhaar", r"\b\d{4}\s\d{4}\s\d{4}\b", 0.6)]),
        ]
        for rec in custom:
            self._analyzer.registry.add_recognizer(rec)
        self._anonymizer = AnonymizerEngine()
        self._fallback = RegexRedactor()

    def redact(self, text: str, allow: list[str] | None = None) -> RedactionResult:
        from presidio_anonymizer.entities import OperatorConfig

        results = self._analyzer.analyze(
            text=text, language="en", entities=self.ENTITIES, allow_list=allow or None, score_threshold=0.4
        )
        counts: Counter[str] = Counter(r.entity_type for r in results)
        operators = {e: OperatorConfig("replace", {"new_value": f"<{e}>"}) for e in counts}
        out = self._anonymizer.anonymize(text=text, analyzer_results=results, operators=operators).text
        # Belt and braces: anything the NER pass missed that the patterns know about.
        second = self._fallback.redact(out, allow)
        counts.update(second.entities)
        return RedactionResult(second.text, counts)


def build_redactor(backend: str = "auto") -> Redactor:
    if backend in ("auto", "presidio"):
        try:
            return PresidioRedactor()
        except Exception as exc:  # missing package or spaCy model
            if backend == "presidio":
                raise
            log.warning("Presidio unavailable (%s); using regex redaction", exc.__class__.__name__)
    return RegexRedactor()
