"""Request-side guardrails: PII / secret masking applied before anything leaves the gateway or hits a cache."""
from __future__ import annotations

import re
from collections import Counter

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("SECRET", re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{20,}|gsk_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{30,})\b")),
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("CARD", re.compile(r"(?<!\d)(?:\d[ \-]?){13,19}(?!\d)")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?91[\-\s]?)?[6-9]\d{9}(?!\d)")),
    ("AADHAAR", re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)")),
]


def _luhn_ok(digits: str) -> bool:
    nums = [int(c) for c in digits if c.isdigit()]
    if not 13 <= len(nums) <= 19:
        return False
    total = 0
    for i, n in enumerate(reversed(nums)):
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def mask_text(text: str) -> tuple[str, Counter]:
    counts: Counter = Counter()
    for label, pat in _PATTERNS:
        def repl(m: re.Match[str], label: str = label) -> str:
            if label == "CARD" and not _luhn_ok(m.group(0)):
                return m.group(0)
            counts[label] += 1
            return f"[{label}]"

        text = pat.sub(repl, text)
    return text, counts


def mask_messages(messages: list[dict]) -> tuple[list[dict], Counter]:
    total: Counter = Counter()
    out: list[dict] = []
    for m in messages:
        m = dict(m)
        c = m.get("content")
        if isinstance(c, str):
            m["content"], cnt = mask_text(c)
            total.update(cnt)
        elif isinstance(c, list):
            parts = []
            for p in c:
                if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str):
                    p = dict(p)
                    p["text"], cnt = mask_text(p["text"])
                    total.update(cnt)
                parts.append(p)
            m["content"] = parts
        out.append(m)
    return out, total
