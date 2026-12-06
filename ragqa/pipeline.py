"""End-to-end RAG pipeline: retrieve -> rerank -> generate."""
from __future__ import annotations

from dataclasses import dataclass

from .chunking import Chunk, chunk_directory, chunk_text
from .embeddings import Embedder, get_embedder
from .generation import ExtractiveGenerator, LLMGenerator, get_generator
from .rerank import get_reranker
from .retrieval import HybridRetriever


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[dict]


class RAGPipeline:
    def __init__(self, embedder: Embedder | None = None, mode: str = "hybrid",
                 reranker="auto", generator: ExtractiveGenerator | LLMGenerator | None = None,
                 retrieve_k: int = 10, final_k: int = 3):
        self.retriever = HybridRetriever(embedder or get_embedder(), mode=mode)
        # "auto": cross-encoder if installed, else no reranking; None disables it
        self.reranker = get_reranker(reranker) if isinstance(reranker, str) else reranker
        self.generator = generator or get_generator()
        self.retrieve_k, self.final_k = retrieve_k, final_k

    def ingest_text(self, text: str, source: str, **chunk_kwargs) -> int:
        chunks = chunk_text(text, source, **chunk_kwargs)
        self.retriever.add(chunks)
        return len(chunks)

    def ingest_directory(self, directory: str, **chunk_kwargs) -> int:
        chunks = chunk_directory(directory, **chunk_kwargs)
        self.retriever.add(chunks)
        return len(chunks)

    def retrieve(self, question: str) -> list[tuple[Chunk, float]]:
        hits = self.retriever.search(question, k=self.retrieve_k)
        if self.reranker:
            hits = self.reranker.rerank(question, hits, self.final_k)
        return hits[: self.final_k]

    def ask(self, question: str) -> Answer:
        hits = self.retrieve(question)
        chunks = [c for c, _ in hits]
        return Answer(
            question=question,
            answer=self.generator.generate(question, chunks),
            sources=[{"id": c.id, "source": c.source, "score": round(s, 4), "text": c.text} for c, s in hits],
        )
