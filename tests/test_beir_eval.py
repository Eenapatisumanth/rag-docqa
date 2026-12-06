import json
import math

from ragqa.beir_eval import load_beir, mrr_at_k, ndcg_at_k, recall_at_k, run_benchmark
from ragqa.embeddings import HashingEmbedder


def test_metrics_on_hand_computed_cases():
    rels = {"a": 1, "b": 1}
    assert ndcg_at_k(["a", "b", "c"], rels) == 1.0
    # relevant docs at ranks 2 and 3 instead of 1 and 2
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert math.isclose(ndcg_at_k(["c", "a", "b"], rels), expected)
    assert recall_at_k(["a", "x", "y"], rels) == 0.5
    assert mrr_at_k(["x", "y", "b"], rels) == 1 / 3
    assert mrr_at_k(["x"] * 20, rels) == 0.0


def _write_toy_beir(root):
    corpus = [
        {"_id": "d1", "title": "Aspirin", "text": "Aspirin reduces the risk of heart attack."},
        {"_id": "d2", "title": "Vitamin C", "text": "Vitamin C does not prevent the common cold."},
        {"_id": "d3", "title": "Sleep", "text": "Short sleep is linked to weight gain in adults."},
    ]
    queries = [
        {"_id": "q1", "text": "Does aspirin lower heart attack risk?"},
        {"_id": "q2", "text": "Can vitamin C prevent colds?"},
        {"_id": "q3", "text": "an unlabelled training query"},
    ]
    (root / "corpus.jsonl").write_text("\n".join(json.dumps(d) for d in corpus))
    (root / "queries.jsonl").write_text("\n".join(json.dumps(q) for q in queries))
    (root / "qrels").mkdir()
    (root / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td1\t1\nq2\td2\t1\n")


def test_benchmark_runs_end_to_end_offline(tmp_path):
    _write_toy_beir(tmp_path)
    docs, queries, qrels = load_beir(tmp_path)
    assert len(docs) == 3 and set(queries) == {"q1", "q2"}  # q3 has no test labels

    results = dict(run_benchmark(docs, queries, qrels, HashingEmbedder(), cross_encoder=False))
    assert set(results) == {"BM25", "Dense", "Hybrid (RRF)", "BM25 + overlap rerank", "Hybrid + overlap rerank"}
    assert results["BM25"]["ndcg@10"] == 1.0  # both queries share exact words with their document
    for metrics in results.values():
        assert all(0.0 <= v <= 1.0 for v in metrics.values())


def test_reranker_selection():
    from ragqa.rerank import OverlapReranker, get_reranker

    assert isinstance(get_reranker("overlap"), OverlapReranker)
    assert get_reranker("none") is None
