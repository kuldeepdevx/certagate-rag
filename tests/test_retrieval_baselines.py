import numpy as np
from baselines.retrieval_baselines import (
    BM25RAGBaseline,
    NaiveDenseRAGBaseline,
    StaticHybridRAGBaseline,
)
from src.generation.llm_generator import LLMGenerator
from src.retrieval.adaptive_hybrid import AdaptiveHybridRetriever


def _fake_embed_fn(texts):
    vecs = []
    for t in texts:
        tl = t.lower()
        if "alpha" in tl or "paris" in tl:
            vecs.append([1.0, 0.0, 0.0, 0.0])
        else:
            vecs.append([0.0, 1.0, 0.0, 0.0])
    return np.asarray(vecs, dtype=np.float32)


def _fake_rerank_fn(query, texts):
    return [1.0 if "paris" in t.lower() else 0.2 for t in texts]


def _build_shared_retriever() -> AdaptiveHybridRetriever:
    ret = AdaptiveHybridRetriever(
        embed_fn=_fake_embed_fn,
        rerank_fn=_fake_rerank_fn,
    )
    ret.index([
        {"doc_id": "d1", "title": "France", "text": "Paris is the capital of France."},
        {"doc_id": "d2", "title": "Japan", "text": "Tokyo is the capital of Japan."},
    ])
    return ret


def test_three_retrieval_baselines_share_index():
    ret = _build_shared_retriever()
    gen = LLMGenerator(generate_fn=lambda _: "Paris is the capital [Local #1].")

    bm25 = BM25RAGBaseline(retriever=ret, generator=gen).run("What is the capital of France?")
    dense = NaiveDenseRAGBaseline(retriever=ret, generator=gen).run("What is the capital of France?")
    hybrid = StaticHybridRAGBaseline(retriever=ret, generator=gen).run("What is the capital of France?")

    assert bm25["baseline"] == "bm25_rag"
    assert bm25["retrieval"]["alpha"] == 1.0
    assert bm25["retrieval"]["reranker_used"] is False

    assert dense["baseline"] == "naive_dense_rag"
    assert dense["retrieval"]["alpha"] == 0.0
    assert dense["retrieval"]["reranker_used"] is False

    assert hybrid["baseline"] == "static_hybrid_rerank"
    assert hybrid["retrieval"]["alpha"] == 0.5
    assert hybrid["retrieval"]["reranker_used"] is True
    assert hybrid["metrics"]["total_tokens"] > 0
    assert "Paris" in hybrid["answer"]


def test_retrieve_only_skips_generation():
    ret = _build_shared_retriever()
    gen = LLMGenerator(generate_fn=lambda _: "Should not be called")

    out = StaticHybridRAGBaseline(retriever=ret, generator=gen).run(
        "capital of France", retrieve_only=True
    )
    assert out["answer"] == ""
    assert out["metrics"]["total_tokens"] == 0
    assert len(out["evidence"]) == 2