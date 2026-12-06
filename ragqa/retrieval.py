"""Hybrid retrieval: dense vector search + BM25, fused with Reciprocal Rank Fusion."""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunking import Chunk
from .embeddings import Embedder, tokenize


class VectorIndex:
    """Exact cosine-similarity search over normalised embeddings."""

    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.matrix = np.zeros((0, embedder.dim), dtype=np.float32)

    def add(self, texts: list[str]) -> None:
        self.matrix = np.vstack([self.matrix, self.embedder.embed(texts)])

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        if len(self.matrix) == 0:
            return []
        q = self.embedder.embed([query])[0]
        scores = self.matrix @ q
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]


class BM25Index:
    """Okapi BM25, implemented directly so the maths is visible."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs: list[Counter] = []
        self.doc_lens: list[int] = []
        self.df: Counter = Counter()

    def add(self, texts: list[str]) -> None:
        for text in texts:
            toks = tokenize(text)
            tf = Counter(toks)
            self.docs.append(tf)
            self.doc_lens.append(len(toks))
            self.df.update(tf.keys())

    def _idf(self, term: str) -> float:
        n = len(self.docs)
        df = self.df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        if not self.docs:
            return []
        avgdl = sum(self.doc_lens) / len(self.doc_lens)
        q_terms = tokenize(query)
        scores = []
        for i, tf in enumerate(self.docs):
            s = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * self.doc_lens[i] / avgdl)
                    s += self._idf(term) * f * (self.k1 + 1) / denom
            scores.append(s)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(i, scores[i]) for i in order if scores[i] > 0]


def reciprocal_rank_fusion(result_lists: list[list[tuple[int, float]]], k: int = 60) -> list[tuple[int, float]]:
    """RRF: score(d) = sum over lists of 1 / (k + rank(d))."""
    fused: dict[int, float] = {}
    for results in result_lists:
        for rank, (doc_id, _) in enumerate(results):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(fused.items(), key=lambda x: -x[1])


class HybridRetriever:
    def __init__(self, embedder: Embedder, mode: str = "hybrid"):
        if mode not in {"dense", "bm25", "hybrid"}:
            raise ValueError(f"unknown mode {mode}")
        self.mode = mode
        self.chunks: list[Chunk] = []
        self.vector = VectorIndex(embedder)
        self.bm25 = BM25Index()

    def add(self, chunks: list[Chunk]) -> None:
        texts = [c.text for c in chunks]
        self.chunks.extend(chunks)
        self.vector.add(texts)
        self.bm25.add(texts)

    def search(self, query: str, k: int = 5, candidates: int = 20) -> list[tuple[Chunk, float]]:
        if self.mode == "dense":
            results = self.vector.search(query, k)
        elif self.mode == "bm25":
            results = self.bm25.search(query, k)
        else:
            results = reciprocal_rank_fusion(
                [self.vector.search(query, candidates), self.bm25.search(query, candidates)]
            )[:k]
        return [(self.chunks[i], score) for i, score in results]

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vector.matrix)
        (directory / "chunks.json").write_text(json.dumps([asdict(c) for c in self.chunks]))

    @classmethod
    def load(cls, directory: str | Path, embedder: Embedder, mode: str = "hybrid") -> HybridRetriever:
        directory = Path(directory)
        r = cls(embedder, mode)
        r.chunks = [Chunk(**c) for c in json.loads((directory / "chunks.json").read_text())]
        r.vector.matrix = np.load(directory / "vectors.npy")
        r.bm25.add([c.text for c in r.chunks])
        return r
