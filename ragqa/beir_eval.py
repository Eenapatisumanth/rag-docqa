"""Benchmark the retrieval pipeline on a BEIR dataset (default: SciFact).

SciFact has 5,183 scientific abstracts and 300 test claims with expert
relevance labels. Each document is indexed whole (title + abstract), as in the
BEIR paper, and every configuration runs through the same retriever and
reranker classes the app uses.

Metrics follow BEIR: nDCG@10 (main metric), Recall@100 and MRR@10.

    pip install -r requirements.txt -r requirements-ml.txt
    python -m ragqa.beir_eval                      # downloads SciFact (~3 MB)
    python -m ragqa.beir_eval --no-cross-encoder   # skip the slow rerank rows
    python -m ragqa.beir_eval --data-dir path/to/scifact   # already downloaded
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import time
import urllib.request
import zipfile
from pathlib import Path

from .chunking import Chunk
from .embeddings import get_embedder
from .rerank import CrossEncoderReranker, OverlapReranker
from .retrieval import HybridRetriever

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
CACHE = Path.home() / ".cache" / "ragqa-beir"


# ---------------------------------------------------------------- data loading

def _download(name: str) -> Path:
    """Fetch a BEIR dataset into the cache: official zip first, Hugging Face as fallback."""
    target = CACHE / name
    if (target / "corpus.jsonl").exists():
        return target
    target.mkdir(parents=True, exist_ok=True)
    try:
        print(f"Downloading {name} from the BEIR server ...")
        with urllib.request.urlopen(BEIR_URL.format(name=name), timeout=120) as resp:
            archive = zipfile.ZipFile(io.BytesIO(resp.read()))
        for member in ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv"):
            (target / member).parent.mkdir(parents=True, exist_ok=True)
            (target / member).write_bytes(archive.read(f"{name}/{member}"))
    except Exception as exc:  # server down or blocked: use the Hugging Face mirror
        print(f"BEIR server failed ({exc}); trying Hugging Face ...")
        _download_hf(name, target)
    return target


def _download_hf(name: str, target: Path) -> None:
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit("Hugging Face fallback needs: pip install huggingface_hub pyarrow") from exc

    def rows(repo: str, filename: str) -> list[dict]:
        path = hf_hub_download(repo, filename, repo_type="dataset")
        return pq.read_table(path).to_pylist()

    for kind in ("corpus", "queries"):
        with open(target / f"{kind}.jsonl", "w") as f:
            for row in rows(f"BeIR/{name}", f"{kind}/{kind}-00000-of-00001.parquet"):
                f.write(json.dumps(row) + "\n")
    qrels = hf_hub_download(f"BeIR/{name}-qrels", "test.tsv", repo_type="dataset")
    (target / "qrels").mkdir(exist_ok=True)
    (target / "qrels/test.tsv").write_text(Path(qrels).read_text())


def load_beir(data_dir: Path) -> tuple[list[Chunk], dict[str, str], dict[str, dict[str, int]]]:
    """Return (documents, test queries, qrels) from a BEIR-format folder."""
    docs = []
    for line in (data_dir / "corpus.jsonl").read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            text = f"{d.get('title', '')}. {d['text']}".strip(". ")
            docs.append(Chunk(id=str(d["_id"]), text=text, source=str(d["_id"])))

    qrels: dict[str, dict[str, int]] = {}
    with open(data_dir / "qrels" / "test.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])

    queries = {}
    for line in (data_dir / "queries.jsonl").read_text().splitlines():
        if line.strip():
            q = json.loads(line)
            if str(q["_id"]) in qrels:  # keep only test queries
                queries[str(q["_id"])] = q["text"]
    return docs, queries, qrels


# ---------------------------------------------------------------- metrics

def ndcg_at_k(ranked: list[str], rels: dict[str, int], k: int = 10) -> float:
    dcg = sum(rels.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rels.values(), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall_at_k(ranked: list[str], rels: dict[str, int], k: int = 100) -> float:
    return len(set(ranked[:k]) & set(rels)) / len(rels) if rels else 0.0


def mrr_at_k(ranked: list[str], rels: dict[str, int], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k]):
        if d in rels:
            return 1.0 / (i + 1)
    return 0.0


def score_run(run: dict[str, list[str]], qrels: dict[str, dict[str, int]]) -> dict[str, float]:
    n = len(run)
    return {
        "ndcg@10": sum(ndcg_at_k(run[q], qrels[q]) for q in run) / n,
        "recall@100": sum(recall_at_k(run[q], qrels[q]) for q in run) / n,
        "mrr@10": sum(mrr_at_k(run[q], qrels[q]) for q in run) / n,
    }


# ---------------------------------------------------------------- experiment

def run_benchmark(docs, queries, qrels, embedder, cross_encoder: bool, depth: int = 100) -> list[tuple[str, dict]]:
    retrievers = {}
    for mode in ("bm25", "dense", "hybrid"):
        r = HybridRetriever(embedder, mode=mode)
        if mode == "hybrid":  # reuse the indexes already built instead of re-embedding
            r.chunks, r.vector, r.bm25 = retrievers["bm25"].chunks, retrievers["dense"].vector, retrievers["bm25"].bm25
        else:
            t = time.time()
            r.add(docs)
            print(f"  indexed {len(docs)} docs for {mode} in {time.time() - t:.0f}s")
        retrievers[mode] = r

    first_stage = {}
    for mode, r in retrievers.items():
        first_stage[mode] = {qid: r.search(text, k=depth, candidates=depth) for qid, text in queries.items()}

    def ids(hits):
        return [c.id for c, _ in hits]

    rows = [
        ("BM25", {q: ids(h) for q, h in first_stage["bm25"].items()}),
        ("Dense", {q: ids(h) for q, h in first_stage["dense"].items()}),
        ("Hybrid (RRF)", {q: ids(h) for q, h in first_stage["hybrid"].items()}),
    ]

    rerankers = [("overlap rerank", OverlapReranker())]
    if cross_encoder:
        rerankers.append(("cross-encoder rerank", CrossEncoderReranker()))
    for name, reranker in rerankers:
        for mode in ("bm25", "hybrid"):
            t = time.time()
            run = {}
            for qid, hits in first_stage[mode].items():
                top = reranker.rerank(queries[qid], hits, depth)
                reranked = ids(top)
                run[qid] = reranked + [d for d in ids(hits) if d not in set(reranked)]
            label = "BM25" if mode == "bm25" else "Hybrid"
            print(f"  {label} + {name}: {time.time() - t:.0f}s")
            rows.append((f"{label} + {name}", run))

    return [(name, score_run(run, qrels)) for name, run in rows]


def format_table(results: list[tuple[str, dict]], dataset: str, n_docs: int, n_queries: int, embedder: str) -> str:
    lines = [
        f"BEIR {dataset}: {n_docs:,} documents, {n_queries} test queries, embedder `{embedder}`, rerank depth 100",
        "",
        "| Config | nDCG@10 | Recall@100 | MRR@10 |",
        "|---|---|---|---|",
    ]
    for name, m in results:
        lines.append(f"| {name} | {m['ndcg@10']:.3f} | {m['recall@100']:.3f} | {m['mrr@10']:.3f} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument("--data-dir", help="BEIR-format folder (corpus.jsonl, queries.jsonl, qrels/test.tsv)")
    parser.add_argument("--embedder", default="sentence-transformers/all-MiniLM-L6-v2",
                        help='model name, or "hashing" for the offline embedder')
    parser.add_argument("--no-cross-encoder", action="store_true")
    parser.add_argument("--out", help="also write the Markdown table to this file")
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else _download(args.dataset)
    docs, queries, qrels = load_beir(data_dir)
    print(f"{args.dataset}: {len(docs)} docs, {len(queries)} test queries")

    embedder = get_embedder(args.embedder)
    embedder_name = args.embedder if args.embedder != "hashing" else "HashingEmbedder (offline)"
    results = run_benchmark(docs, queries, qrels, embedder, cross_encoder=not args.no_cross_encoder)

    table = format_table(results, args.dataset, len(docs), len(queries), embedder_name)
    print("\n" + table)
    if args.out:
        Path(args.out).write_text(table + "\n")


if __name__ == "__main__":
    main()
