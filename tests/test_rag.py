from pathlib import Path

from fastapi.testclient import TestClient

from ragqa.chunking import chunk_text
from ragqa.embeddings import HashingEmbedder
from ragqa.evaluate import evaluate
from ragqa.generation import ExtractiveGenerator, build_prompt
from ragqa.pipeline import RAGPipeline
from ragqa.retrieval import BM25Index, HybridRetriever, reciprocal_rank_fusion

ROOT = Path(__file__).resolve().parent.parent


def make_pipeline(mode="hybrid"):
    p = RAGPipeline(embedder=HashingEmbedder(), mode=mode, generator=ExtractiveGenerator())
    p.ingest_directory(str(ROOT / "data/sample_docs"), chunk_size=300, overlap=60)
    return p


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(50))
    chunks = chunk_text(text, "doc", chunk_size=120, overlap=40)
    assert len(chunks) > 5
    assert all(len(c.text) <= 120 for c in chunks)
    last_sentence = chunks[0].text.split(". ")[-1]
    assert last_sentence.rstrip(".") in chunks[1].text


def test_bm25_prefers_matching_doc():
    idx = BM25Index()
    idx.add(["cats purr and sleep", "dogs bark loudly", "the stock market fell"])
    assert idx.search("why do dogs bark", 1)[0][0] == 1


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[(1, 0.9), (2, 0.8)], [(2, 5.0), (3, 4.0)]])
    assert fused[0][0] == 2


def test_hybrid_beats_or_matches_single_retrievers():
    import json
    examples = [json.loads(line) for line in (ROOT / "eval/questions.jsonl").read_text().splitlines()]
    scores = {}
    for mode in ["dense", "bm25", "hybrid"]:
        p = make_pipeline(mode)
        scores[mode] = evaluate(p, examples, k=3)["hit@3"]
    assert scores["hybrid"] >= 0.8
    assert scores["hybrid"] >= min(scores["dense"], scores["bm25"])


def test_save_and_load_roundtrip(tmp_path):
    p = make_pipeline()
    p.retriever.save(tmp_path)
    loaded = HybridRetriever.load(tmp_path, HashingEmbedder())
    q = "What is LoRA?"
    assert [c.id for c, _ in loaded.search(q)] == [c.id for c, _ in p.retriever.search(q)]


def test_answer_cites_sources():
    ans = make_pipeline().ask("What does LoRA stand for?")
    assert "Low-Rank Adaptation" in ans.answer
    assert "[" in ans.answer and ans.sources


def test_prompt_contains_numbered_context():
    p = make_pipeline()
    chunks = [c for c, _ in p.retrieve("What is RoPE?")]
    prompt = build_prompt("What is RoPE?", chunks)
    assert "[1]" in prompt and "What is RoPE?" in prompt


def test_api_flow(monkeypatch):
    monkeypatch.setenv("LOAD_SAMPLE_DOCS", "0")
    from ragqa import api
    api.pipeline = RAGPipeline(embedder=HashingEmbedder(), generator=ExtractiveGenerator())
    client = TestClient(api.app)
    assert client.post("/ask", json={"question": "anything?"}).status_code == 409
    doc = {"text": "Paris is the capital of France. Berlin is in Germany.", "source": "geo"}
    r = client.post("/ingest/text", json=doc)
    assert r.json()["chunks_added"] == 1
    r = client.post("/ask", json={"question": "What is the capital of France?"})
    assert r.status_code == 200 and "Paris" in r.json()["answer"]
