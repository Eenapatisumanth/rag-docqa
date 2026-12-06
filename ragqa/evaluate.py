"""Retrieval evaluation: Hit@k and MRR on a labelled question set.

Each line of the eval file is JSON: {"question": ..., "answer_contains": ...}.
A retrieved chunk is counted relevant if it contains `answer_contains`
(case-insensitive). Run `python -m ragqa.evaluate` to compare retrieval modes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .embeddings import get_embedder
from .generation import ExtractiveGenerator
from .pipeline import RAGPipeline
from .rerank import OverlapReranker


def evaluate(pipeline: RAGPipeline, examples: list[dict], k: int) -> dict:
    hits, rr = 0, 0.0
    for ex in examples:
        results = pipeline.retriever.search(ex["question"], k=pipeline.retrieve_k)
        if pipeline.reranker:
            results = pipeline.reranker.rerank(ex["question"], results, k)
        needle = ex["answer_contains"].lower()
        for rank, (chunk, _) in enumerate(results[:k]):
            if needle in chunk.text.lower():
                hits += 1
                rr += 1 / (rank + 1)
                break
    n = len(examples)
    return {f"hit@{k}": round(hits / n, 3), "mrr": round(rr / n, 3), "n": n}


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", default=str(root / "data/sample_docs"))
    parser.add_argument("--eval", default=str(root / "eval/questions.jsonl"))
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--embedder", default="auto")
    args = parser.parse_args()

    examples = [json.loads(line) for line in Path(args.eval).read_text().splitlines() if line.strip()]
    embedder = get_embedder(args.embedder)
    print(f"Embedder: {type(embedder).__name__} | {len(examples)} questions | k={args.k}\n")
    print(f"{'config':<22}{'hit@k':>8}{'mrr':>8}")
    for mode in ["bm25", "dense", "hybrid"]:
        for rerank in [False, True]:
            # The smoke test keeps the cheap overlap reranker so its README table stays reproducible.
            p = RAGPipeline(embedder=embedder, mode=mode, generator=ExtractiveGenerator(),
                            reranker=OverlapReranker() if rerank else None)
            p.ingest_directory(args.docs, chunk_size=300, overlap=60)
            m = evaluate(p, examples, args.k)
            name = f"{mode}{' + rerank' if rerank else ''}"
            print(f"{name:<22}{m[f'hit@{args.k}']:>8}{m['mrr']:>8}")


if __name__ == "__main__":
    main()
