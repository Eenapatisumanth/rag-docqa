# RAG Document Q&A

A retrieval-augmented generation (RAG) system that answers questions about your own documents and cites the passages it used. I implemented the retrieval components (chunking, BM25, vector search, rank fusion, reranking and evaluation) myself instead of hiding them behind a framework, so each step can be inspected and measured.

```
documents ─► chunker ─► embeddings ─► vector index ┐
                    └──────────────► BM25 index ───┤
question ─────────────────────────────────────────►├─ RRF fusion ─► reranker ─► top-k ─► LLM / extractive answer + citations
```

## Features

- **Sentence-aware chunking** with configurable size and overlap
- **Hybrid retrieval**: dense cosine search plus BM25 (implemented from scratch), merged with Reciprocal Rank Fusion
- **Reranking**: a cross-encoder (`ms-marco-MiniLM`) when `sentence-transformers` is installed, otherwise none. A simple lexical-overlap reranker is kept as a baseline, but it is not a default: it hurt ranking quality on SciFact (see below)
- **Pluggable generation**: any OpenAI-compatible endpoint (OpenAI, Groq, Ollama, vLLM), or a no-LLM extractive mode
- **Evaluation harness**: a quick Hit@k/MRR smoke test, plus a BEIR SciFact benchmark (nDCG@10, Recall@100, MRR@10) for each retrieval configuration
- **FastAPI service** with a minimal web UI, file upload, Docker and CI

## Results

### Smoke test: bundled toy set

15 questions over 3 short documents (`python -m ragqa.evaluate --embedder hashing`, k=3):

| Config | Hit@3 | MRR |
|---|---|---|
| **BM25 only** | **1.000** | **0.867** |
| Hybrid + overlap rerank | 1.000 | 0.822 |
| Hybrid (RRF) | 0.933 | 0.756 |
| Dense + overlap rerank | 0.867 | 0.711 |
| Dense only | 0.667 | 0.511 |

On this set **plain BM25 is the best configuration**. The questions reuse the documents' exact wording, which is the case BM25 is built for, and the offline hashing embedder is a weak dense model. Fusion and the overlap reranker lift the weak dense retriever (MRR 0.511 → 0.822 with hybrid + overlap rerank), but they do not beat BM25 here. With 15 questions, one question moves MRR by up to 0.067, so this table checks that the pipeline works; it cannot rank the configurations. For that, see the benchmark below.

### Benchmark: BEIR SciFact

`python -m ragqa.beir_eval` runs every configuration on [BEIR SciFact](https://github.com/beir-cellar/beir) (5,183 scientific abstracts, 300 test claims with expert relevance labels), using the same retriever and reranker classes as the app, and reports the standard BEIR metrics: nDCG@10, Recall@100 and MRR@10.

Embedder `all-MiniLM-L6-v2`, cross-encoder `ms-marco-MiniLM-L-6-v2`, rerank depth 100, run on a MacBook Air:

| Config | nDCG@10 | Recall@100 | MRR@10 |
|---|---|---|---|
| BM25 | 0.664 | 0.886 | 0.634 |
| Dense | 0.648 | 0.928 | 0.606 |
| Hybrid (RRF) | 0.681 | 0.955 | 0.641 |
| BM25 + overlap rerank | 0.532 | 0.886 | 0.503 |
| Hybrid + overlap rerank | 0.541 | 0.955 | 0.510 |
| BM25 + cross-encoder rerank | 0.673 | 0.886 | 0.646 |
| **Hybrid + cross-encoder rerank** | **0.685** | **0.955** | **0.654** |

What this shows:

- **The from-scratch BM25 is correct.** Its nDCG@10 of 0.664 matches the published BEIR BM25 baseline for SciFact (0.665, Thakur et al., 2021).
- **Hybrid retrieval's main gain is recall, not top-10 ranking.** Recall@100 rises from 0.886 (BM25) and 0.928 (dense) to 0.955, because the two retrievers find different relevant documents. nDCG@10 improves only modestly (0.664 → 0.681). For RAG this matters most: a passage that is never retrieved can never be cited.
- **The overlap reranker makes results worse** (hybrid nDCG@10 0.681 → 0.541). It looked helpful on the toy set only because those questions copy the documents' wording. This is why it is no longer the default.
- **The cross-encoder helps a little, at a real cost.** It adds about 0.004–0.009 nDCG@10 and costs about 0.6 s per query at depth 100 on a MacBook Air. It was trained on web search queries (MS MARCO), not scientific claims, which likely limits its gain here.
- **Caveat:** these are single runs on 300 queries, with no significance testing. Differences of about 0.01 between the top configurations may be noise; the gaps in recall and from the overlap reranker are much larger.

## Quickstart

```bash
git clone https://github.com/Eenapatisumanth/rag-docqa.git
cd rag-docqa

pip install -r requirements.txt            # core
pip install -r requirements-ml.txt         # optional: real embeddings, cross-encoder, PDFs
uvicorn ragqa.api:app --reload             # open http://localhost:8000
```

Use a real LLM (for example Ollama running locally):

```bash
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=llama3.1
```

API:

```bash
curl -X POST localhost:8000/ingest/text -H 'Content-Type: application/json' \
     -d '{"text": "Your document text...", "source": "notes.md"}'
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
     -d '{"question": "What is LoRA?"}'
```

Docker: `docker build -t rag-docqa . && docker run -p 8000:8000 rag-docqa`

## Project structure

| File | What it does |
|---|---|
| `ragqa/chunking.py` | Loads documents and splits them into overlapping, sentence-aligned chunks |
| `ragqa/embeddings.py` | Sentence-Transformers embedder, plus a hashing embedder for offline use |
| `ragqa/retrieval.py` | Vector index, BM25, Reciprocal Rank Fusion, save and load |
| `ragqa/rerank.py` | Overlap and cross-encoder rerankers |
| `ragqa/generation.py` | Prompt template with citations, LLM client, extractive fallback |
| `ragqa/evaluate.py` | Hit@k and MRR smoke test on the bundled set |
| `ragqa/beir_eval.py` | BEIR SciFact benchmark: nDCG@10, Recall@100, MRR@10 |
| `ragqa/api.py` | FastAPI app and web UI |

## Design decisions

- **Why hybrid?** Dense embeddings miss exact tokens such as error codes and names, and BM25 misses paraphrases. RRF needs no score normalisation between the two, so it is simple and robust.
- **Why rerank only the top candidates?** A cross-encoder is accurate but slow, so it runs on about 10 candidates instead of the whole corpus.
- **Why an extractive fallback?** It lets the whole pipeline, tests and CI run without an API key or GPU.

## Next steps

- Swap the in-memory index for FAISS or pgvector to handle large corpora
- Add generation-side metrics such as faithfulness and answer relevance
- Add per-query significance tests (paired bootstrap) to the BEIR benchmark
- Add query rewriting and multi-hop retrieval
