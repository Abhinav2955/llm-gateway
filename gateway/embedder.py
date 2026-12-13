"""Embedders for the semantic cache. `hash` is dependency-free (lexical, for tests/CI/fallback);
`fastembed` is a real ONNX sentence-embedding model (CPU, no torch)."""
from __future__ import annotations

import asyncio
import logging
import re
import zlib

import numpy as np


class HashEmbedder:
    """Signed feature-hashing over word unigrams/bigrams and char trigrams. Deterministic, ~µs per call.
    Captures lexical overlap, NOT true paraphrase semantics -- use fastembed in production."""

    name = "hash"
    dim = 512

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        words = re.findall(r"[a-z0-9]+", text.lower())
        feats: list[tuple[str, float]] = [(w, 1.0) for w in words]
        feats += [(f"{a}_{b}", 0.6) for a, b in zip(words, words[1:], strict=False)]
        for w in words:
            p = f"#{w}#"
            feats += [(p[i : i + 3], 0.25) for i in range(len(p) - 2)]
        for f, wt in feats:
            h = zlib.crc32(f.encode())
            v[h % self.dim] += wt if (h >> 16) & 1 else -wt
        n = np.linalg.norm(v)
        return v / n if n else v

    async def embed(self, text: str) -> np.ndarray:
        return self._vec(text)


class FastEmbedEmbedder:
    name = "fastembed"

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding  # optional dependency

        self._m = TextEmbedding(model_name=model_name)
        self.dim = len(next(iter(self._m.embed(["warmup"]))))

    def _embed_sync(self, text: str) -> np.ndarray:
        v = np.asarray(next(iter(self._m.embed([text]))), dtype=np.float32)
        n = np.linalg.norm(v)
        return v / n if n else v

    async def embed(self, text: str) -> np.ndarray:
        return await asyncio.to_thread(self._embed_sync, text)


def make_embedder(kind: str, model_name: str):
    if kind == "fastembed":
        try:
            return FastEmbedEmbedder(model_name)
        except Exception as e:  # noqa: BLE001  missing wheel / model download failure / OOM-safe degrade
            logging.getLogger("gateway.embedder").warning("fastembed unavailable (%s); falling back to hash embedder", e)
    return HashEmbedder()
