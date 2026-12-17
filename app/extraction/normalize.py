"""Tolerant parsing of amounts and dates as they appear on Indian invoices."""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

_AMOUNT = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_ORDINAL = re.compile(r"(\d{1,2})(st|nd|rd|th)\b", re.I)
_DATE_FORMATS = (
    "%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d %b %Y", "%d %B %Y",
    "%b %d, %Y", "%B %d, %Y", "%d %b, %Y", "%d %B, %Y", "%Y/%m/%d",
)


def parse_amount(value: object) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, (int, float)):
        return Decimal(str(value))
    m = _AMOUNT.search(str(value).replace("₹", "").replace("INR", ""))
    if not m:
        return None
    try:
        return Decimal(m.group(0).replace(",", ""))
    except InvalidOperation:
        return None


def parse_date(value: object) -> date | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value
    s = _ORDINAL.sub(r"\1", str(value).strip().rstrip(".,"))
    s = re.sub(r"\s+", " ", s)
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    m = re.search(r"\d{4}-\d{2}-\d{2}", s)
    if m:
        try:
            return date.fromisoformat(m.group(0))
        except ValueError:
            return None
    return None


def parse_net_days(terms: str | None) -> int | None:
    if not terms:
        return None
    m = re.search(r"\bnet\s*[- ]?\s*(\d{1,3})\b", terms, re.I) or re.search(r"\b(\d{1,3})\s*days\b", terms, re.I)
    return int(m.group(1)) if m else None


def fmt_inr(amount: Decimal) -> str:
    """Indian digit grouping: 1,20,000.00"""
    whole, frac = f"{abs(amount):.2f}".split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups: list[str] = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join([*groups, tail])
    return f"{'-' if amount < 0 else ''}{whole}.{frac}"


def money_variants(amount: Decimal) -> set[str]:
    """Ways an amount can be printed, for provenance checks."""
    return {f"{amount:.2f}", f"{amount:,.2f}", fmt_inr(amount)}
