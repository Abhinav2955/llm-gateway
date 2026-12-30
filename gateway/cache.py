"""Two-layer response cache.

Layer 1 (exact): sha256 of the canonical request. Zero false positives. Lives in the KV store (memory/Redis).
Layer 2 (semantic): embedding nearest-neighbour inside a *partition* (tenant + route + system prompt + sampling
params), served only if cosine >= threshold AND a cheap lexical guard agrees (numbers, negations and proper nouns
must match). The guard is what stops "capital of France" from being answered with "capital of Germany".
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Any

import numpy as np

# --------------------------------------------------------------------------- lexical guard
_NEG = {
    "not", "no", "never", "without", "cannot", "cant", "dont", "doesnt", "didnt", "isnt", "arent", "wasnt",
    "werent", "wont", "couldnt", "shouldnt", "wouldnt", "havent", "hasnt", "none", "nothing", "neither", "nor",
    "nunca", "sin", "jamais", "pas", "sans", "nicht", "kein", "keine", "nie", "ohne",  # es / fr / de
    "nahi", "nahin", "bina",  # Hinglish
}
_WORD = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
_NUM = re.compile(r"\d+(?:[.,]\d+)*")


_NUMWORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
del _NUMWORDS["one"]  # "one" is mostly a pronoun ("which one is better"); treating it as a number over-blocks paraphrases
_NUMWORDS.update({"thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80",
                  "ninety": "90", "hundred": "100", "thousand": "1000"})


def _numbers(text: str) -> set[str]:
    """Digits and spelled-out numbers normalised to one form: 'three' == '3', but 'five' != 'ten'."""
    text = re.sub(r"\d", lambda m: str(int(m.group())), text)  # Arabic-Indic / Devanagari digits -> ASCII
    nums = {n.replace(",", "") for n in _NUM.findall(text)}
    nums |= {_NUMWORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in _NUMWORDS}
    return nums


def _words(text: str) -> list[str]:
    return [re.sub(r"'s$", "", w) for w in _WORD.findall(text)]


def _proper(words: list[str]) -> set[str]:
    out = set()
    for i, w in enumerate(words):
        if len(w) > 1 and w[0].isalpha() and ((w[0].isupper() and i > 0) or (w.isupper() and len(w) > 1)):
            out.add(w.lower())
    return out


_ANTONYMS = [
    ("largest", "smallest"), ("biggest", "smallest"), ("highest", "lowest"), ("tallest", "shortest"), ("best", "worst"),
    ("most", "least"), ("more", "less"), ("increase", "decrease"), ("enable", "disable"), ("install", "uninstall"),
    ("add", "remove"), ("open", "close"), ("start", "stop"), ("include", "exclude"), ("allow", "deny"), ("before", "after"),
    ("first", "last"), ("min", "max"), ("minimum", "maximum"), ("up", "down"), ("import", "export"), ("encrypt", "decrypt"),
    ("lose", "gain"), ("buy", "sell"), ("rent", "buy"), ("boiling", "freezing"), ("hot", "cold"), ("safe", "unsafe"),
    ("true", "false"), ("win", "lose"), ("create", "delete"), ("push", "pull"), ("login", "logout"), ("sign", "unsign"),
    ("symptoms", "treatments"), ("causes", "effects"), ("pros", "cons"), ("advantages", "disadvantages"),
    ("benefits", "risks"), ("upgrade", "downgrade"), ("compress", "decompress"), ("lock", "unlock"), ("reverse", "sort"),
    ("stack", "queue"), ("sum", "product"), ("mean", "median"), ("inflation", "deflation"),
]
_ANTI = {(x, y) for x, y in _ANTONYMS} | {(y, x) for x, y in _ANTONYMS}
_PREFIXES = ("un", "dis", "non", "in", "de", "anti")


def _intent_flip(la: set[str], lb: set[str]) -> bool:
    """True if one prompt contains a word and the other its antonym / prefixed opposite (enable/disable, install/uninstall)."""
    for x in la - lb:
        for y in lb - la:
            if (x, y) in _ANTI:
                return True
            for pre in _PREFIXES:
                if (y == pre + x or x == pre + y) and len(x) > 3 and len(y) > 3:
                    return True
    return False


def lexical_guard(a: str, b: str) -> bool:
    """True if the two prompts agree on numbers, negation, named entities and (known) antonym intent."""
    if _numbers(a) != _numbers(b):
        return False
    wa, wb = _words(a), _words(b)
    na = {w.lower().replace("'", "") for w in wa} & _NEG
    nb = {w.lower().replace("'", "") for w in wb} & _NEG
    if na != nb:
        return False
    la, lb = {w.lower() for w in wa}, {w.lower() for w in wb}
    if _intent_flip(la, lb):
        return False
    return all(p in lb for p in _proper(wa)) and all(p in la for p in _proper(wb))


# --------------------------------------------------------------------------- keys
def _h(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


_SAMPLING = ("temperature", "top_p", "max_tokens", "max_completion_tokens", "stop", "response_format", "seed", "tools", "tool_choice", "reasoning_effort")


def exact_key(tenant: str, route: str, req: dict) -> str:
    return "ec:" + _h({"t": tenant, "r": route, "m": req.get("messages"), **{k: req.get(k) for k in _SAMPLING}})


def _system_text(req: dict) -> str:
    return "\n".join(str(m.get("content")) for m in req.get("messages", []) if m.get("role") in ("system", "developer"))


def semantic_partition(tenant: str, route: str, req: dict) -> str:
    t = req.get("temperature")
    return _h({
        "t": tenant, "r": route, "sys": _system_text(req), "temp": None if t is None else round(float(t), 1),
        "top_p": req.get("top_p"), "re": req.get("reasoning_effort"), "rf": req.get("response_format"), "stop": req.get("stop"),
    })


def semantic_text(req: dict, max_user_turns: int) -> str | None:
    """Text to embed, or None if this request must not use the semantic layer (multi-turn, tools, multimodal)."""
    if req.get("tools"):
        return None
    msgs = [m for m in req.get("messages", []) if m.get("role") not in ("system", "developer")]
    if not msgs or any(m.get("role") != "user" or not isinstance(m.get("content"), str) for m in msgs):
        return None
    if len(msgs) > max_user_turns:
        return None
    text = "\n".join(m["content"].strip() for m in msgs)
    return text if _latin_ratio(text) >= 0.9 else None  # the embedder is English/Latin-script: no semantic matching otherwise


def _latin_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 1.0
    return sum(1 for c in letters if unicodedata.name(c, "").startswith("LATIN")) / len(letters)


def _content_ok(m: dict) -> bool:
    c = m.get("content")
    if isinstance(c, str):
        return True
    if c is None:
        return bool(m.get("tool_calls"))
    if not isinstance(c, list):
        return False
    for part in c:
        if not isinstance(part, dict):
            return False
        if part.get("type") == "text":
            continue
        # data: URIs are immutable; remote image URLs can change under the same address, so they are not cached
        if part.get("type") == "image_url" and str((part.get("image_url") or {}).get("url", "")).startswith("data:"):
            continue
        return False
    return True


def is_cacheable(req: dict, max_temperature: float, when_unset: bool) -> bool:
    if req.get("n") not in (None, 1) or "functions" in req:
        return False
    t = req.get("temperature")
    if t is None:
        if not when_unset:
            return False
    elif float(t) > max_temperature:
        return False
    return all(_content_ok(m) for m in req.get("messages", []))


# --------------------------------------------------------------------------- exact layer
class ExactCache:
    def __init__(self, store, ttl_s: int):
        self.store, self.ttl = store, ttl_s

    async def get(self, key: str) -> dict | None:
        return await self.store.get(key)

    async def put(self, key: str, entry: dict) -> None:
        await self.store.set(key, entry, ttl=self.ttl)


# --------------------------------------------------------------------------- semantic layer
@dataclass
class SemanticResult:
    entry: dict | None
    similarity: float | None  # best similarity seen in the partition (hit or near-miss)
    guard_rejected: bool
    embedding: np.ndarray


class _Part:
    def __init__(self, dim: int):
        self.dim = dim
        self.mat = np.zeros((64, dim), dtype=np.float32)
        self.n = 0
        self.meta: list[dict] = []
        self.created = np.zeros(64, dtype=np.float64)

    def add(self, emb: np.ndarray, meta: dict) -> None:
        if self.n == self.mat.shape[0]:
            self.mat = np.vstack([self.mat, np.zeros_like(self.mat)])
            self.created = np.concatenate([self.created, np.zeros_like(self.created)])
        self.mat[self.n] = emb
        self.created[self.n] = meta["created"]
        self.meta.append(meta)
        self.n += 1

    def remove(self, i: int) -> None:
        last = self.n - 1
        if i != last:
            self.mat[i] = self.mat[last]
            self.created[i] = self.created[last]
            self.meta[i] = self.meta[last]
        self.meta.pop()
        self.n -= 1


class SemanticCache:
    def __init__(self, embedder, threshold: float, ttl_s: int, max_entries: int, use_guard: bool = True):
        self.embedder, self.threshold, self.ttl, self.max_entries, self.use_guard = embedder, threshold, ttl_s, max_entries, use_guard
        self._parts: dict[str, _Part] = {}
        self._total = 0

    def __len__(self) -> int:
        return self._total

    async def lookup(self, partition: str, text: str) -> SemanticResult:
        emb = await self.embedder.embed(text)
        part = self._parts.get(partition)
        if part is None or part.n == 0:
            return SemanticResult(None, None, False, emb)
        sims = part.mat[: part.n] @ emb
        order = np.argsort(-sims)[:5]
        now = time.time()
        best = float(sims[order[0]])
        guard_rejected = False
        expired: list[int] = []
        found: dict | None = None
        for idx in order:
            i = int(idx)
            s = float(sims[i])
            if s < self.threshold:
                break
            meta = part.meta[i]
            if meta["expires"] <= now:
                expired.append(i)
                continue
            if self.use_guard and not lexical_guard(text, meta["text"]):
                guard_rejected = True
                continue
            found = meta["entry"]
            break
        for i in sorted(expired, reverse=True):
            part.remove(i)
            self._total -= 1
        return SemanticResult(found, best, guard_rejected and found is None, emb)

    def clear(self) -> int:
        n = self._total
        self._parts.clear()
        self._total = 0
        return n

    async def add(self, partition: str, emb: np.ndarray, text: str, entry: dict,
                  created: float | None = None, expires: float | None = None) -> None:
        part = self._parts.setdefault(partition, _Part(emb.shape[0]))
        created = time.time() if created is None else created
        part.add(emb, {"text": text, "entry": entry, "created": created,
                       "expires": created + self.ttl if expires is None else expires})
        self._total += 1
        while self._total > self.max_entries:  # evict globally-oldest entry inside the fullest partition
            biggest = max(self._parts.values(), key=lambda p: p.n)
            biggest.remove(int(np.argmin(biggest.created[: biggest.n])))
            self._total -= 1
