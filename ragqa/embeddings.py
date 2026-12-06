"""Embedding models.

`SentenceTransformerEmbedder` gives the best quality. `HashingEmbedder` needs no
downloads and is used in tests and as an offline fallback.
"""
from __future__ import annotations

import hashlib
import re
from itertools import pairwise
from typing import Protocol

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Feature-hashed bag of unigrams + bigrams, L2-normalised."""

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _bucket(self, token: str) -> tuple[int, float]:
        h = int(hashlib.md5(token.encode()).hexdigest(), 16)
        return h % self.dim, 1.0 if (h >> 64) % 2 == 0 else -1.0

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            toks = tokenize(text)
            feats = toks + [f"{a}_{b}" for a, b in pairwise(toks)]
            for tok in feats:
                idx, sign = self._bucket(tok)
                out[i, idx] += sign
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = get_dim()

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


def get_embedder(name: str = "auto") -> Embedder:
    if name == "hashing":
        return HashingEmbedder()
    try:
        return SentenceTransformerEmbedder() if name == "auto" else SentenceTransformerEmbedder(name)
    except Exception:  # sentence-transformers not installed or model unavailable
        if name != "auto":
            raise
        return HashingEmbedder()
