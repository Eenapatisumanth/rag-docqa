"""Answer generation.

`LLMGenerator` calls any OpenAI-compatible chat endpoint (OpenAI, Groq, Ollama,
vLLM...). `ExtractiveGenerator` needs no LLM: it returns the most relevant
sentences from the retrieved context, which keeps the project runnable offline.
"""
from __future__ import annotations

import os

import httpx

from .chunking import Chunk, split_sentences
from .rerank import OverlapReranker

PROMPT = """You are a helpful assistant. Answer the question using ONLY the context below.
Cite sources in square brackets like [1]. If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}
Answer:"""


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    context = "\n\n".join(f"[{i + 1}] ({c.source}) {c.text}" for i, c in enumerate(chunks))
    return PROMPT.format(context=context, question=question)


class ExtractiveGenerator:
    def __init__(self, max_sentences: int = 2):
        self.max_sentences = max_sentences
        self.scorer = OverlapReranker()

    def generate(self, question: str, chunks: list[Chunk]) -> str:
        candidates = []
        for i, chunk in enumerate(chunks):
            for sent in split_sentences(chunk.text):
                candidates.append((self.scorer.score(question, sent), sent, i + 1))
        candidates.sort(key=lambda x: -x[0])
        best = [c for c in candidates[: self.max_sentences] if c[0] > 0]
        if not best:
            return "I don't know."
        return " ".join(f"{sent} [{ref}]" for _, sent, ref in best)


class LLMGenerator:
    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str | None = None):
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL", "llama3.1")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "not-needed")

    def generate(self, question: str, chunks: list[Chunk]) -> str:
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [{"role": "user", "content": build_prompt(question, chunks)}],
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


def get_generator() -> ExtractiveGenerator | LLMGenerator:
    return LLMGenerator() if os.getenv("LLM_BASE_URL") else ExtractiveGenerator()
