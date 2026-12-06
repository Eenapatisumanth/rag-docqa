"""Second-stage rerankers applied to the top retrieved chunks."""
from __future__ import annotations

from itertools import pairwise

from .chunking import Chunk
from .embeddings import tokenize


class OverlapReranker:
    """Cheap reranker: fraction of query terms covered, with a bonus for adjacent bigrams."""

    def score(self, query: str, text: str) -> float:
        q = tokenize(query)
        if not q:
            return 0.0
        t = tokenize(text)
        t_set = set(t)
        unigram = sum(1 for w in set(q) if w in t_set) / len(set(q))
        q_bi = set(pairwise(q))
        t_bi = set(pairwise(t))
        bigram = len(q_bi & t_bi) / len(q_bi) if q_bi else 0.0
        return unigram + 0.5 * bigram

    def rerank(self, query: str, hits: list[tuple[Chunk, float]], top_k: int) -> list[tuple[Chunk, float]]:
        scored = [(c, self.score(query, c.text)) for c, _ in hits]
        return sorted(scored, key=lambda x: -x[1])[:top_k]


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, hits: list[tuple[Chunk, float]], top_k: int) -> list[tuple[Chunk, float]]:
        if not hits:
            return []
        scores = self.model.predict([(query, c.text) for c, _ in hits])
        scored = list(zip([c for c, _ in hits], map(float, scores), strict=True))
        return sorted(scored, key=lambda x: -x[1])[:top_k]
