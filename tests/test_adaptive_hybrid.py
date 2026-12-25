import numpy as np
import pytest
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


def test_weighted_rrf_outlier_robustness_and_zero_bm25_guard():
    # Doc d_dense ranks #1 on dense and #2 on BM25; d_noisy ranks #1 on BM25 (keyword stuffing)
    # but last (#5) on dense. Weighted RRF must keep d_dense at #1 and give zero-BM25 docs 0.0
    # BM25 RRF contribution. N=5 ensures BM25Okapi IDF("concept") = log(3.5/2.5) > 0.
    def _embed(texts):
        vecs = []
        for t in texts:
            tl = t.lower()
            if "semantic target" in tl or "concept query" in tl:
                vecs.append([1.0, 0.0])
            elif "mid doc" in tl:
                vecs.append([0.8, 0.6])
            elif "filler one" in tl:
                vecs.append([0.3, 0.95])
            elif "filler two" in tl:
                vecs.append([0.2, 0.98])
            else:
                vecs.append([0.0, 1.0])
        return np.asarray(vecs, dtype=np.float32)

    ret = AdaptiveHybridRetriever(
        fusion_mode="rrf",
        rrf_k=60,
        alpha_slope=1.5,
        alpha_bias=-1.2,
        rerank_margin_threshold=0.15,
        disagree_alpha_min=0.40,
        embed_fn=_embed,
        rerank_fn=lambda q, t: [0.5 for _ in t],
    )
    passages = [
        {"doc_id": "d_dense", "title": "Dense", "text": "Semantic target concept explanation."},
        {"doc_id": "d_mid", "title": "Mid", "text": "Mid doc overview."},
        {"doc_id": "d_zero1", "title": "Zero1", "text": "Completely unrelated filler one."},
        {"doc_id": "d_zero2", "title": "Zero2", "text": "Completely unrelated filler two."},
        {"doc_id": "d_noisy", "title": "Noisy", "text": "concept concept concept concept concept concept noise"},
    ]
    ret.index(passages)

    out_rrf = ret.retrieve("concept query", top_k=5, top_n_candidates=5, alpha_override=0.5, force_rerank=False)
    by_id = {p["doc_id"]: p for p in out_rrf["results"]}
    assert out_rrf["results"][0]["doc_id"] == "d_dense"
    assert abs(by_id["d_dense"]["rrf_score"] - (0.5 / 62.0 + 0.5 / 61.0)) < 1e-6
    assert abs(by_id["d_noisy"]["rrf_score"] - (0.5 / 61.0 + 0.5 / 65.0)) < 1e-6
    assert abs(by_id["d_zero1"]["rrf_score"] - (0.5 / 63.0)) < 1e-6
    assert by_id["d_zero1"]["bm25_score"] == 0.0

    # Alpha bounds sanity for alpha_slope=1.5, alpha_bias=-1.2: [0.231, 0.574]
    lam_low = ret.compute_lexical_specificity("why do birds fly")
    lam_high = ret.compute_lexical_specificity("AAPL Q3-2025 10-K SEC")
    out_low = ret.retrieve("why do birds fly", top_k=2, force_rerank=False)
    out_high = ret.retrieve("AAPL Q3-2025 10-K SEC", top_k=2, force_rerank=False)
    assert lam_low < lam_high
    assert 0.23 <= out_low["alpha"] <= 0.58
    assert 0.23 <= out_high["alpha"] <= 0.58


def test_continuous_margin_gate_and_disagree_alpha_min():
    # N=3: "query" only in d_bm25 -> IDF > 0. d_bm25 has orthogonal embedding [0, 1] so at
    # alpha=0.30 continuous margin is 0.70 - 0.30 = 0.40 >= 0.15, isolating rule (b).
    def _embed(texts):
        vecs = []
        for t in texts:
            tl = t.lower()
            if "dense winner" in tl or tl == "query":
                vecs.append([1.0, 0.0])
            else:
                vecs.append([0.0, 1.0])
        return np.asarray(vecs, dtype=np.float32)

    ret = AdaptiveHybridRetriever(
        fusion_mode="rrf",
        rrf_k=60,
        alpha_slope=1.5,
        alpha_bias=-1.2,
        rerank_margin_threshold=0.15,
        disagree_alpha_min=0.40,
        embed_fn=_embed,
        rerank_fn=lambda q, t: [0.5 for _ in t],
    )
    passages = [
        {"doc_id": "d_dense", "title": "Dense", "text": "Dense winner topic."},
        {"doc_id": "d_bm25", "title": "BM25", "text": "query query query query bm25"},
        {"doc_id": "d_other", "title": "Other", "text": "Unrelated filler."},
    ]
    ret.index(passages)

    # Low alpha (0.30 < 0.40) with wide continuous margin (0.40 >= 0.15) suppresses disagreement rerank
    out_skip = ret.retrieve("query", top_k=3, alpha_override=0.30)
    assert out_skip["margin"] >= 0.15
    assert out_skip["reranker_used"] is False

    # High alpha (0.45 >= 0.40) with margin=0.10 >= 0.05 proves rule (b) alone triggers rerank
    ret_disagree = AdaptiveHybridRetriever(
        fusion_mode="rrf",
        rerank_margin_threshold=0.05,
        disagree_alpha_min=0.40,
        embed_fn=_embed,
        rerank_fn=lambda q, t: [0.5 for _ in t],
    )
    ret_disagree.index(passages)
    out_disagree = ret_disagree.retrieve("query", top_k=3, alpha_override=0.45)
    assert out_disagree["margin"] >= 0.05
    assert out_disagree["reranker_used"] is True

    # Narrow continuous margin (0.40 < 0.95) triggers rerank even when alpha < 0.40
    ret_narrow = AdaptiveHybridRetriever(
        fusion_mode="rrf",
        rerank_margin_threshold=0.95,
        disagree_alpha_min=0.40,
        embed_fn=_embed,
        rerank_fn=lambda q, t: [0.5 for _ in t],
    )
    ret_narrow.index(passages)
    out_narrow = ret_narrow.retrieve("query", top_k=3, alpha_override=0.30)
    assert out_narrow["reranker_used"] is True

    # Pure single-retriever overrides bypass RRF and return exact single-retriever ordering
    out_bm25 = ret.retrieve("query", top_k=3, alpha_override=1.0, force_rerank=False)
    out_dense = ret.retrieve("query", top_k=3, alpha_override=0.0, force_rerank=False)
    assert out_bm25["results"][0]["doc_id"] == "d_bm25"
    assert "rrf_score" not in out_bm25["results"][0]
    assert out_dense["results"][0]["doc_id"] == "d_dense"
    assert "rrf_score" not in out_dense["results"][0]

    # Tied BM25 top-1 broken by dense must NOT falsely trigger retriever_disagree
    def _tie_embed(texts):
        vecs = []
        for t in texts:
            tl = t.lower()
            if "second" in tl or tl == "alpha":
                vecs.append([1.0, 0.0])
            else:
                vecs.append([0.0, 1.0])
        return np.asarray(vecs, dtype=np.float32)

    ret_tie = AdaptiveHybridRetriever(
        fusion_mode="rrf",
        rerank_margin_threshold=0.05,
        disagree_alpha_min=0.40,
        embed_fn=_tie_embed,
        rerank_fn=lambda q, t: [0.5 for _ in t],
    )
    # N=5 ensures BM25Okapi IDF("alpha") = log(3.5/2.5) > 0, so t1 and t2 genuinely tie at positive BM25 max
    ret_tie.index([
        {"doc_id": "t1", "title": "First", "text": "alpha item"},
        {"doc_id": "t2", "title": "Second", "text": "alpha item"},
        {"doc_id": "t3", "title": "Other", "text": "unrelated filler"},
        {"doc_id": "t4", "title": "FillerA", "text": "unrelated filler"},
        {"doc_id": "t5", "title": "FillerB", "text": "unrelated filler"},
    ])
    out_tie = ret_tie.retrieve("alpha", top_k=3, alpha_override=0.45)
    assert out_tie["margin"] >= 0.05
    assert out_tie["reranker_used"] is False

    # Constructor validates rrf_k (rejects float) and disagree_alpha_min
    with pytest.raises(ValueError):
        AdaptiveHybridRetriever(rrf_k=60.5, embed_fn=_embed, rerank_fn=lambda q, t: [0.5 for _ in t])
    with pytest.raises(ValueError):
        AdaptiveHybridRetriever(disagree_alpha_min=1.5, embed_fn=_embed, rerank_fn=lambda q, t: [0.5 for _ in t])
