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
- **Reranking**: a lexical-overlap reranker by default, or a cross-encoder (`ms-marco-MiniLM`) when `sentence-transformers` is installed
- **Pluggable generation**: any OpenAI-compatible endpoint (OpenAI, Groq, Ollama, vLLM), or a no-LLM extractive mode
- **Evaluation harness** that reports Hit@k and MRR for each retrieval configuration
- **FastAPI service** with a minimal web UI, file upload, Docker and CI

## Results

Retrieval on the bundled 15-question eval set (`python -m ragqa.evaluate --embedder hashing`, k=3):

| Config | Hit@3 | MRR |
|---|---|---|
| Dense only | 0.667 | 0.511 |
| Dense + rerank | 0.867 | 0.711 |
| Hybrid (RRF) | 0.933 | 0.756 |
| **Hybrid + rerank** | **1.000** | **0.822** |
| BM25 only | 1.000 | 0.867 |

These numbers come from the offline hashing embedder. Hybrid search lifts weak dense retrieval, and reranking adds more on top. BM25 is strong here because the questions share vocabulary with the source text. With a real embedding model (`--embedder auto`), dense retrieval handles paraphrased questions that BM25 misses. The eval set is small, so treat these numbers as a sanity check rather than a benchmark.

## Quickstart

```bash
git clone https://github.com/Eenapatisumanth/rag-docqa.git
cd rag-docqa/rag-docqa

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
| `ragqa/evaluate.py` | Hit@k and MRR evaluation |
| `ragqa/api.py` | FastAPI app and web UI |

## Design decisions

- **Why hybrid?** Dense embeddings miss exact tokens such as error codes and names, and BM25 misses paraphrases. RRF needs no score normalisation between the two, so it is simple and robust.
- **Why rerank only the top candidates?** A cross-encoder is accurate but slow, so it runs on about 10 candidates instead of the whole corpus.
- **Why an extractive fallback?** It lets the whole pipeline, tests and CI run without an API key or GPU.

## Next steps

- Swap the in-memory index for FAISS or pgvector to handle large corpora
- Add generation-side metrics such as faithfulness and answer relevance
- Add query rewriting and multi-hop retrieval
