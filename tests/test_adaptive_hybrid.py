import numpy as np
from src.generation.llm_generator import _clean_generated_text, build_rag_prompt
from src.retrieval.adaptive_hybrid import AdaptiveHybridRetriever, _tokenize


def _mock_embed(texts):
    # Deterministic 4-D embeddings separating finance/apple vs weather/other
    vecs = []
    for t in texts:
        tl = t.lower()
        vecs.append([
            1.0 if "apple" in tl or "aapl" in tl else 0.1,
            1.0 if "revenue" in tl or "10-k" in tl else 0.1,
            1.0 if "weather" in tl or "rain" in tl else 0.1,
            0.2,
        ])
    return np.asarray(vecs, dtype=np.float32)


def _mock_rerank(query, texts):
    # Reverse preference to prove reranker runs when triggered
    return [float(i) for i in range(len(texts))]


def test_adaptive_alpha_entity_vs_conceptual():
    retriever = AdaptiveHybridRetriever(embed_fn=_mock_embed, rerank_fn=_mock_rerank)
    passages = [
        {"doc_id": "d1", "title": "AAPL 10-K", "text": "Apple revenue Q3-2025 rose 12 percent."},
        {"doc_id": "d2", "title": "Rain", "text": "Weather forecasts show heavy rain today."},
        {"doc_id": "d3", "title": "Finance", "text": "Companies save money during downturns."},
    ]
    retriever.index(passages)

    res_entity = retriever.retrieve("Check AAPL 10-K Q3-2025", top_k=2)
    res_concept = retriever.retrieve("why do companies save money", top_k=2)

    assert res_entity["lambda_q"] > res_concept["lambda_q"]
    assert res_entity["alpha"] > res_concept["alpha"]
    assert res_entity["results"][0]["doc_id"] == "d1"


def test_conditional_reranker_gate():
    # High threshold forces reranker when margin is below 0.99
    retriever_trigger = AdaptiveHybridRetriever(
        rerank_margin_threshold=0.99,
        embed_fn=_mock_embed,
        rerank_fn=_mock_rerank,
    )
    # Very small threshold skips reranker when top1 clearly beats top2
    retriever_skip = AdaptiveHybridRetriever(
        rerank_margin_threshold=0.01,
        embed_fn=_mock_embed,
        rerank_fn=_mock_rerank,
    )

    passages = [
        {"doc_id": "d1", "title": "AAPL", "text": "Apple AAPL revenue report."},
        {"doc_id": "d2", "title": "Weather", "text": "Rainy weather forecast."},
    ]
    retriever_trigger.index(passages)
    retriever_skip.index(passages)

    out_trigger = retriever_trigger.retrieve("Apple AAPL revenue", top_k=2)
    out_skip = retriever_skip.retrieve("Apple AAPL revenue", top_k=2)

    assert out_trigger["reranker_used"] is True
    assert out_skip["reranker_used"] is False


def test_empty_corpus_safe():
    retriever = AdaptiveHybridRetriever(embed_fn=_mock_embed, rerank_fn=_mock_rerank)
    retriever.index([])
    out = retriever.retrieve("test query")
    assert out["results"] == []
    assert out["reranker_used"] is False


def test_tokenizer_think_strip_and_prompt_budget():
    assert _tokenize("France.") == ["france"]
    ret = AdaptiveHybridRetriever(
        embed_fn=lambda texts: np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32),
        rerank_fn=lambda q, t: [0.5 for _ in t],
    )
    ret.index([{"doc_id": "1", "title": None, "text": "Capital of France."}])
    lam = ret.compute_lexical_specificity("What is the capital of France?")
    assert lam < 0.5

    assert _clean_generated_text("<think>unfinished chain") == ""
    assert _clean_generated_text("reasoning</think>Paris") == "Paris"
    long_ev = [{"title": None, "text": "x" * 2000} for _ in range(10)]
    prompt = build_rag_prompt("Who leads X?", long_ev, max_total_chars=1500)
    assert "Question: Who leads X?\nCitation Rule:" in prompt
    assert prompt.endswith("\n\nAnswer:")
    assert len(prompt) < 2000


def test_single_doc_minmax_norm_and_single_letter_specificity():
    ret = AdaptiveHybridRetriever(
        embed_fn=lambda texts: np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32),
        rerank_fn=lambda q, t: [0.9 for _ in t],
    )
    ret.index([{"doc_id": "only", "title": "Apple", "text": "Apple revenue report."}])
    out = ret.retrieve("Apple revenue", top_k=5)
    assert len(out["results"]) == 1
    assert out["results"][0]["bm25_score"] == 1.0
    assert out["results"][0]["dense_score"] == 1.0
    assert out["results"][0]["hybrid_score"] == 1.0

    # Zero lexical overlap on N=1 must stay 0.0 for bm25_score (not inflated by _minmax_norm)
    out_no_lex = ret.retrieve("quantum physics", top_k=5)
    assert out_no_lex["results"][0]["bm25_score"] == 0.0

    # Zero lexical overlap + negative/orthogonal dense similarity must clamp to 0.0
    ret_orth = AdaptiveHybridRetriever(
        embed_fn=lambda texts: np.asarray(
            [[1.0, 0.0] if "apple" in t.lower() else [-1.0, 0.0] for t in texts],
            dtype=np.float32,
        ),
        rerank_fn=lambda q, t: [0.1 for _ in t],
    )
    ret_orth.index([{"doc_id": "only", "title": "Apple", "text": "Apple revenue report."}])
    out_orth = ret_orth.retrieve("quantum physics", top_k=5)
    assert out_orth["results"][0]["bm25_score"] == 0.0
    assert out_orth["results"][0]["dense_score"] == 0.0
    assert out_orth["results"][0]["hybrid_score"] == 0.0

    # Single-letter 'I' and 'A' must not inflate lexical specificity
    lam_plain = ret.compute_lexical_specificity("I saw a small cat")
    lam_code = ret.compute_lexical_specificity("Check AAPL 10-K Q3-2025")
    assert lam_plain < 0.35
    assert lam_code > lam_plain
