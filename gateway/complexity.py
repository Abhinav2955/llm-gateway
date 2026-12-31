"""Cheap deterministic request-complexity classifier for `adaptive` routing: no model call, microseconds.
Complex = long prompt, long conversation, tools/structured output, code, several questions, or reasoning/design keywords.
It is a heuristic: it will misclassify some prompts. The cascade validator is the safety net for 'simple' ones."""
from __future__ import annotations

import re

DEFAULT_KEYWORDS = [
    r"step[ -]by[ -]step", r"prove\b", r"proof\b", r"derive\b", r"analy", r"compare and contrast", r"trade-?offs?\b",
    r"architecture\b", r"design an?\b", r"implement", r"refactor", r"debug", r"algorithm", r"optimi", r"essay\b",
    r"in[ -]depth", r"in detail", r"comprehensive", r"puzzle\b", r"riddle\b", r"reason through", r"explain why",
    r"pros and cons", r"evaluate\b", r"critique\b",
    # character-level string work: small models are unreliable at it (low reasoning effort makes it worse), and the
    # answers look confident, so the cascade validator cannot catch them
    r"revers(?:e|ing) (?:the |this |that |a |an )?(?:string|word|text|sentence|letters?)", r"backwards?\b", r"spell\b", r"anagram",
    r"palindrome", r"how many (?:times|letters?|characters?|vowels?|consonants?|words?)",
    r"count (?:the )?(?:number of )?(?:letters?|characters?|vowels?|consonants?|words?|occurrences?)",
    r"letter ['\"]?\w['\"]? (?:appears?|occurs?)", r"write (?:a|an|the) [\w\- ]{0,20}(?:function|program|script|class|query)",
]
_CODE = re.compile(r"```|\bdef \w+\(|\bclass \w+|#include|\bfunction\s*\(|=>\s*\{")


def classify(req: dict, max_chars: int = 500, keywords: list[str] | None = None) -> tuple[str, list[str]]:
    msgs = req.get("messages") or []
    user_text = "\n".join(m["content"] for m in msgs if m.get("role") == "user" and isinstance(m.get("content"), str))
    reasons: list[str] = []
    if len(user_text) > max_chars:
        reasons.append("long_prompt")
    if len(msgs) > 6:
        reasons.append("long_conversation")
    if "tools" in req or "functions" in req or (req.get("response_format") or {}).get("type") == "json_schema":
        reasons.append("structured_output")
    if _CODE.search(user_text):
        reasons.append("code")
    if user_text.count("?") >= 3:
        reasons.append("multi_question")
    m = re.search(r"\b(?:" + "|".join(keywords or DEFAULT_KEYWORDS) + ")", user_text.lower())
    if m:
        reasons.append(f"keyword:{m.group(0)}")
    return ("complex" if reasons else "simple"), reasons
