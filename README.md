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
- **Evaluation harness**: a quick Hit@k/MRR smoke test, plus a BEIR SciFact benchmark (nDCG@10, Recall@100, MRR@10) for each retrieval configuration
- **FastAPI service** with a minimal web UI, file upload, Docker and CI

## Results

### Smoke test: bundled toy set

15 questions over 3 short documents (`python -m ragqa.evaluate --embedder hashing`, k=3):

| Config | Hit@3 | MRR |
|---|---|---|
| **BM25 only** | **1.000** | **0.867** |
| Hybrid + rerank | 1.000 | 0.822 |
| Hybrid (RRF) | 0.933 | 0.756 |
| Dense + rerank | 0.867 | 0.711 |
| Dense only | 0.667 | 0.511 |

On this set **plain BM25 is the best configuration**. The questions reuse the documents' exact wording, which is the case BM25 is built for, and the offline hashing embedder is a weak dense model. Fusion and reranking do what they are meant to do for the weak retriever (dense MRR 0.511 → 0.822 with hybrid + rerank), but they do not beat BM25 here. With 15 questions, one question moves MRR by up to 0.067, so this table checks that the pipeline works; it cannot rank the configurations. For that, see the benchmark below.

### Benchmark: BEIR SciFact

`python -m ragqa.beir_eval` runs every configuration on [BEIR SciFact](https://github.com/beir-cellar/beir) (5,183 scientific abstracts, 300 test claims with expert relevance labels), using the same retriever and reranker classes as the app, and reports the standard BEIR metrics: nDCG@10, Recall@100 and MRR@10.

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
- Add query rewriting and multi-hop retrieval
