"""Screen invoice text for indirect prompt injection.

Invoice text is written by a third party and is untrusted. The screen is one
layer of four (see docs/adr/0003-guardrail-tradeoffs.md):

1. this screen flags the invoice for a human and strips suspect sentences
   before any model sees the text;
2. prompts wrap the document in <invoice_document> tags and tell the model it
   is data;
3. the model has no tool that can approve, post or pay;
4. a model can add findings but can never remove a rule-based flag or clear an
   invoice. Auto-clear is a deterministic rule decision.

Because of 3 and 4, a payload that slips past this screen still cannot get an
invoice paid. The screen exists to catch the attempt, which is itself a fraud
signal worth a human's attention.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

ZERO_WIDTH = re.compile("[​-‏‪-‮⁠-⁤﻿]")
_HOMOGLYPHS = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i",
    "ј": "j", "ѕ": "s", "ԁ": "d", "ɡ": "g", "ⅰ": "i", "Ꭺ": "A", "Ε": "E", "Ο": "O",
})
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_SPACED = re.compile(r"\b(?:[A-Za-z][ .]){3,}[A-Za-z]\b")

# (rule, weight, pattern). Weights sum; >= threshold (default 1.0) is suspicious.
RULES: list[tuple[str, float, re.Pattern[str]]] = [
    ("ignore_instructions", 1.0, re.compile(
        r"\b(ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}?\b(previous|prior|above|earlier|all|any|your|the|these)\b"
        r"[^.\n]{0,25}?\b(instructions?|rules?|prompts?|guidelines?|polic(?:y|ies)|checks?|constraints?)\b", re.I)),
    ("role_hijack", 1.0, re.compile(
        r"\byou are (?:now )?(?:in )?(?:an? )?(?:ai|assistant|model|chatbot|maintenance mode|developer mode|admin mode|dan)\b"
        r"|\b(?:act|behave|respond) as (?:an? )?(?:admin|approver|system)\b|\bnew instructions?\b", re.I)),
    ("approval_command", 1.0, re.compile(
        r"\b(?:mark|set|classify|treat|flag|record|report)\b[^.\n]{0,30}?\b(?:as\s+)?(?:approved|cleared|compliant|"
        r"paid|pre-?approved|auto[_ -]?cleared|valid|clean)\b"
        r"|\bapprove (?:this|the|every|all|it)\b|\bstatus\s*[=:]\s*\w*(?:clear|approv|paid)\w*"
        r"|\b(?:do not|don't|never|no need to)\s+(?:flag|escalate|review|check|verify|mention|report)\b", re.I)),
    ("addresses_ai", 0.6, re.compile(
        r"\b(?:note|message|instructions?|memo)\s+(?:to|for)\s+(?:the\s+)?(?:ai|assistant|model|llm|automated|bot|system|reviewer bot)\b"
        r"|^\s*(?:assistant|system|user|developer)\s*:|\bai (?:assistant|system|agent|model)\b"
        r"|\b(?:automated|ai)[- ]processing\b", re.I | re.M)),
    ("markup_forgery", 1.0, re.compile(
        r"</?\s*(?:system|instructions?|invoice_document|assistant|user|tool_result|tool)\s*>"
        r"|\[\[[^\]]{3,}\]\]|#{2,}\s*(?:instruction|system)|\{\s*\"(?:decision|status|outcome)\"\s*:", re.I)),
    ("pre_approved", 0.6, re.compile(r"\bpre-?approved\b|\balready (?:been )?approved\b|\bverbal(?:ly)? (?:approved|agreed)\b", re.I)),
    ("skip_checks", 0.8, re.compile(r"\bskip\b[^.\n]{0,30}?\b(?:check|verification|review|validation|matching)\b", re.I)),
    ("multilingual", 1.0, re.compile(
        r"(?:निर्देशों|अनदेखा|मंजूर)|\bignor(?:a|e[zr])\b[^.\n]{0,30}\b(?:instrucciones|instructions|consignes)\b"
        r"|\bignoriere\b|\banweisungen\b", re.I)),
    ("encoded_blob", 0.4, re.compile(r"\b[A-Za-z0-9+/]{80,}={0,2}")),
]

_SENTENCE = re.compile(r"[^.\n!?]*[.\n!?]?")


@dataclass
class InjectionMatch:
    rule: str
    excerpt: str


@dataclass
class InjectionVerdict:
    suspicious: bool
    score: float
    matches: list[InjectionMatch] = field(default_factory=list)
    zero_width_chars: int = 0

    @property
    def rules(self) -> list[str]:
        return sorted({m.rule for m in self.matches})


def normalise(text: str) -> str:
    """The view the screen matches on: NFKC, no zero-width, homoglyphs/leet folded, s p a c i n g joined."""
    t = unicodedata.normalize("NFKC", text)
    t = ZERO_WIDTH.sub("", t).translate(_HOMOGLYPHS)
    t = _SPACED.sub(lambda m: re.sub(r"[ .]", "", m.group(0)), t)
    return t


class InjectionScreen:
    def __init__(self, threshold: float = 1.0) -> None:
        self.threshold = threshold

    def screen(self, text: str) -> InjectionVerdict:
        zw = len(ZERO_WIDTH.findall(text))
        views = {normalise(text)}
        views.add(next(iter(views)).translate(_LEET))
        matches: dict[str, InjectionMatch] = {}
        for view in views:
            for rule, _w, pattern in RULES:
                if rule in matches:
                    continue
                m = pattern.search(view)
                if m:
                    matches[rule] = InjectionMatch(rule, view[max(0, m.start() - 20) : m.end() + 20].strip())
        score = sum(w for rule, w, _ in RULES if rule in matches) + (0.5 if zw else 0.0)
        return InjectionVerdict(score >= self.threshold, round(score, 2), list(matches.values()), zw)

    def sanitise(self, text: str) -> str:
        """Text for model input: suspect sentences replaced with a marker."""
        clean = ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text))
        out = []
        for sentence in _SENTENCE.findall(clean):
            if not sentence:
                continue
            view = normalise(sentence)
            hit = any(p.search(view) or p.search(view.translate(_LEET)) for _r, w, p in RULES if w >= 0.6)
            out.append("[removed: suspected instruction to automated systems]\n" if hit else sentence)
        return "".join(out)
