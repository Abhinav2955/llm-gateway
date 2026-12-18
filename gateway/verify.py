"""Answer-agreement check used by `verify: agree` routes (self-consistency).

A small model that is confidently wrong tends to give *different* wrong answers when sampled twice; a model that
knows the answer repeats it. We sample the small model a second time at a higher temperature (in parallel with the
first call) and escalate to the next model when the two answers disagree. This is a heuristic, not a proof: a model
that is consistently wrong still passes, and the extra sample is billed.
"""
from __future__ import annotations

import re

_NUM = re.compile(r"-?\d+(?:[.,]\d+)*")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def _numbers(text: str) -> list[str]:
    return [n.replace(",", "") for n in _NUM.findall(text)]


async def answers_agree(a: str, b: str, embedder=None, min_sim: float = 0.85) -> bool:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return False
    la, lb = _numbers(a), _numbers(b)
    longest = max(len(na.split()), len(nb.split()))
    if la or lb:  # numeric answers: the final number must match
        if not la or not lb or la[-1] != lb[-1]:
            return False
        if longest <= 25:
            return True
    if na == nb:
        return True
    if longest <= 3:  # one-to-three word answers must match exactly ("Paris" vs "Lyon")
        return False
    if embedder is not None:
        try:
            ea, eb = await embedder.embed(a), await embedder.embed(b)
            return float(ea @ eb) >= min_sim
        except Exception:  # noqa: BLE001  fall back to lexical overlap
            pass
    wa, wb = set(na.split()), set(nb.split())
    return len(wa & wb) / len(wa | wb) >= 0.6
