import numpy as np
from baselines.crag_like import CRAGLikeBaseline
from baselines.d2r_runner import D2RStyleBaseline
from baselines.react_agent import ReActRAGBaseline, _parse_react_action
from src.generation.llm_generator import LLMGenerator
from src.retrieval.adaptive_hybrid import AdaptiveHybridRetriever
from src.verification.nli_utils import SharedNLIScorer


def _fake_embed_fn(texts):
    vecs = []
    for t in texts:
        tl = t.lower()
        if "paris" in tl:
            vecs.append([1.0, 0.0, 0.0, 0.0])
        elif "vitamin" in tl:
            vecs.append([0.0, 1.0, 0.0, 0.0])
        else:
            vecs.append([0.0, 0.0, 1.0, 0.0])
    return np.asarray(vecs, dtype=np.float32)


def _fake_rerank_fn(query, texts):
    return [0.95 if "800 iu" in t.lower() else 0.40 for t in texts]


def _fake_nli_fn(pairs):
    out = []
    for premise, hyp in pairs:
        p = premise.lower()
        h = hyp.lower()
        if "paris" in p and "paris" in h:
            out.append({"entailment": 0.90, "contradiction": 0.02, "neutral": 0.08})
        elif "partial" in p and "vitamin" in h:
            out.append({"entailment": 0.40, "contradiction": 0.05, "neutral": 0.55})
        else:
            out.append({"entailment": 0.10, "contradiction": 0.05, "neutral": 0.85})
    return out


def _build_retriever() -> AdaptiveHybridRetriever:
    ret = AdaptiveHybridRetriever(embed_fn=_fake_embed_fn, rerank_fn=_fake_rerank_fn)
    ret.index([
        {"doc_id": "d1", "title": "Paris", "text": "Paris is the capital of France."},
        {"doc_id": "d2", "title": "Partial Note", "text": "Partial Vitamin D archive from 2020."},
    ])
    return ret


def test_crag_three_way_routing():
    ret = _build_retriever()
    nli = SharedNLIScorer(nli_fn=_fake_nli_fn)
    gen = LLMGenerator(generate_fn=lambda _: "Answer based on retrieved evidence.")
    crag = CRAGLikeBaseline(retriever=ret, nli_scorer=nli, generator=gen)

    # 1. Correct (eq >= 0.55) -> no web call
    c_out = crag.run("Is Paris the capital of France?")
    assert c_out["crag_action"] == "correct"
    assert c_out["web_called"] is False
    assert c_out["web_attempted"] is False

    # 2. Ambiguous (0.25 <= eq < 0.55) -> combines local + web
    web_override = [{"domain": "nih.gov", "text": "800 IU daily Vitamin D updated guideline."}]
    a_out = crag.run("What is Vitamin D guideline?", web_items_override=web_override)
    assert a_out["crag_action"] == "ambiguous"
    assert a_out["web_called"] is True
    assert len(a_out["evidence"]) >= 2

    # 3. Incorrect (eq < 0.25) -> discards local, uses web
    i_out = crag.run("Unknown quantum chemistry question?", web_items_override=web_override)
    assert i_out["crag_action"] == "incorrect"
    assert i_out["web_called"] is True
    assert len(i_out["evidence"]) == 1


def test_react_multi_step_and_citation_brackets():
    ret = _build_retriever()
    calls = {"n": 0}

    def _scripted_agent(prompt: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return "Thought: Check local archive first.\nAction: LOCAL_SEARCH[Vitamin D]"
        if calls["n"] == 2:
            return "Thought: Local archive is partial, search web.\nAction: WEB_SEARCH[latest Vitamin D]"
        return "Thought: Got answer.\nAction: FINISH[800 IU daily [Web: nih.gov, 2026].]"

    gen = LLMGenerator(generate_fn=_scripted_agent)
    agent = ReActRAGBaseline(retriever=ret, generator=gen, max_steps=4)

    out = agent.run(
        "What is the latest Vitamin D guideline?",
        web_items_override=[{"domain": "nih.gov", "text": "800 IU daily Vitamin D."}],
    )
    assert out["steps_taken"] == 3
    assert out["web_called"] is True
    assert out["answer"] == "800 IU daily [Web: nih.gov, 2026]."
    assert out["metrics"]["total_tokens"] > 0


def test_baselines_no_double_sigmoid_and_react_parser():
    ret = AdaptiveHybridRetriever(
        embed_fn=lambda texts: np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32),
        rerank_fn=lambda q, t: [0.20 for _ in t],
    )
    ret.index([{"doc_id": "1", "title": "D", "text": "Alpha beta"}])
    nli = SharedNLIScorer(nli_fn=lambda pairs: [{"entailment": 0.9, "contradiction": 0.02, "neutral": 0.08} for _ in pairs])
    gen = LLMGenerator(generate_fn=lambda _: "Answer")

    crag = CRAGLikeBaseline(ret, nli, gen, upper_threshold=0.45, lower_threshold=0.25, relevance_fn=ret._score_rerank)
    out = crag.run("Query?", web_items_override=[])
    assert out["crag_action"] == "incorrect"
    assert out["web_called"] is False
    assert out["web_attempted"] is True

    d2r = D2RStyleBaseline(ret, nli, gen, eq_threshold=0.45, er_threshold=0.30, relevance_fn=ret._score_rerank)
    assert d2r._compute_eq("Q", [{"title": "T", "text": "X"}]) == 0.20

    assert _parse_react_action("Action: LOCAL_SEARCH[foo]\nThought: next\nAction: FINISH[bar]") == ("LOCAL_SEARCH", "foo")
    assert _parse_react_action("Action: FINISH[800 IU [Web: nih.gov, 2026].]") == ("FINISH", "800 IU [Web: nih.gov, 2026].")
    assert _parse_react_action("Action: FINISH[Bob].\nExtra comment [Web: x, 2026].") == ("FINISH", "Bob")

    react = ReActRAGBaseline(ret, LLMGenerator(generate_fn=lambda _: "Action: WEB_SEARCH[x]"), max_steps=1)
    r_out = react.run("Q?", web_items_override=[])
    assert r_out["web_called"] is False
    assert r_out["web_attempted"] is True

    # Snippet-only web_items_override normalization
    seen_prompts = []
    crag_snip = CRAGLikeBaseline(
        ret,
        nli,
        LLMGenerator(generate_fn=lambda p: seen_prompts.append(p) or "Snippet answer"),
        upper_threshold=0.45,
        lower_threshold=0.25,
        relevance_fn=ret._score_rerank,
    )
    crag_snip.run("Query?", web_items_override=[{"domain": "nih.gov", "snippet": "800 IU snippet body"}])
    assert "800 IU snippet body" in seen_prompts[0]