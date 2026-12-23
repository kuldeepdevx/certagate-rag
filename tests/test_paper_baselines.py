import numpy as np
from baselines.conflict_local import ConflictLocalBaseline
from baselines.d2r_runner import D2RStyleBaseline
from src.generation.llm_generator import LLMGenerator
from src.retrieval.adaptive_hybrid import AdaptiveHybridRetriever
from src.verification.nli_utils import SharedNLIScorer


def _fake_embed_fn(texts):
    vecs = []
    for t in texts:
        tl = t.lower()
        if "drug x" in tl:
            vecs.append([1.0, 0.0, 0.0, 0.0])
        elif "mars" in tl or "rover" in tl:
            vecs.append([0.0, 1.0, 0.0, 0.0])
        else:
            vecs.append([0.0, 0.0, 1.0, 0.0])
    return np.asarray(vecs, dtype=np.float32)


def _fake_rerank_fn(query, texts):
    return [0.90 if "drug x" in t.lower() or "mars" in t.lower() else 0.30 for t in texts]


def _fake_nli_fn(pairs):
    out = []
    for premise, hyp in pairs:
        p = premise.lower()
        h = hyp.lower()
        if "drug x raises pressure" in p and "drug x lowers pressure" in h:
            out.append({"entailment": 0.02, "contradiction": 0.91, "neutral": 0.07})
        elif "drug x lowers pressure" in p and "drug x raises pressure" in h:
            out.append({"entailment": 0.02, "contradiction": 0.91, "neutral": 0.07})
        elif "mars rover landed in 2021" in p and "mars rover" in h:
            out.append({"entailment": 0.92, "contradiction": 0.02, "neutral": 0.06})
        elif "mars" in p and "landed" in h:
            out.append({"entailment": 0.92, "contradiction": 0.02, "neutral": 0.06})
        else:
            out.append({"entailment": 0.12, "contradiction": 0.04, "neutral": 0.84})
    return out


def _build_retriever() -> AdaptiveHybridRetriever:
    ret = AdaptiveHybridRetriever(embed_fn=_fake_embed_fn, rerank_fn=_fake_rerank_fn)
    ret.index([
        {"doc_id": "m1", "title": "Mars", "text": "Mars rover landed in 2021 cleanly."},
        {"doc_id": "d1", "title": "Study A", "text": "Drug X raises pressure in patients."},
        {"doc_id": "d2", "title": "Study B", "text": "Drug X lowers pressure in patients."},
    ])
    return ret


def test_d2r_diagnosis_ok_and_ie_and_ug():
    ret = _build_retriever()
    nli = SharedNLIScorer(nli_fn=_fake_nli_fn)

    # OK path
    gen_ok = LLMGenerator(generate_fn=lambda _: "The Mars rover landed safely.")
    d2r_ok = D2RStyleBaseline(retriever=ret, nli_scorer=nli, generator=gen_ok)
    out_ok = d2r_ok.run("When did the Mars rover land?")
    assert out_ok["diagnosis"] == "OK"
    assert out_ok["repair_attempted"] is False
    assert out_ok["web_called"] is False

    # UG path (eq ok, er low on first draft, repaired on 2nd draft)
    ug_prompts = []

    def _ug_gen(prompt: str) -> str:
        ug_prompts.append(prompt)
        if len(ug_prompts) == 1:
            return "Jupiter has many moons."
        return "The Mars rover landed safely."

    d2r_ug = D2RStyleBaseline(retriever=ret, nli_scorer=nli, generator=LLMGenerator(generate_fn=_ug_gen))
    out_ug = d2r_ug.run("When did the Mars rover land?")
    assert out_ug["diagnosis"] == "UG"
    assert out_ug["repair_attempted"] is True
    assert out_ug["er"] == 1.0
    assert len(ug_prompts) == 2
    assert "Previous draft contained unsupported claims" in ug_prompts[1]
    assert ug_prompts[1].endswith("\n\nAnswer:")
    assert "\n\nAnswer:\n\nPrevious draft" not in ug_prompts[1]

    # IE path (eq < 0.55) -> local rewrite repair
    d2r_ie = D2RStyleBaseline(retriever=ret, nli_scorer=nli, generator=gen_ok)
    out_ie = d2r_ie.run("What is deep ocean trench biology?")
    assert out_ie["diagnosis"] == "IE"
    assert out_ie["repair_attempted"] is True
    assert out_ie["web_called"] is False


def test_conflict_local_baseline_detects_contradiction():
    ret = _build_retriever()
    nli = SharedNLIScorer(nli_fn=_fake_nli_fn)
    seen_prompts = []

    def _capture_gen(prompt: str) -> str:
        seen_prompts.append(prompt)
        return "Reconciled local summary [Local #1]."

    c_base = ConflictLocalBaseline(
        retriever=ret,
        nli_scorer=nli,
        generator=LLMGenerator(generate_fn=_capture_gen),
        conflict_threshold=0.70,
    )
    out = c_base.run("What effect does Drug X have?")
    assert out["conflict_detected"] is True
    assert out["c_loc"] > 0.70
    assert out["web_called"] is False
    assert out["web_attempted"] is False
    assert "Note: Passages #" in seen_prompts[0]
    assert seen_prompts[0].endswith("\n\nAnswer:")


def test_d2r_temporal_short_answer_and_conflict_none_title_safety():
    ret = AdaptiveHybridRetriever(
        embed_fn=lambda texts: np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32),
        rerank_fn=lambda q, t: [0.90 for _ in t],
    )
    ret.index([
        {"doc_id": "1", "title": None, "text": "Mars rover landed in 2021."},
        {"doc_id": "2", "title": None, "text": "Mars rover landed in 2021 cleanly."},
    ])
    nli = SharedNLIScorer(nli_fn=_fake_nli_fn)
    d2r = D2RStyleBaseline(
        retriever=ret,
        nli_scorer=nli,
        generator=LLMGenerator(generate_fn=lambda _: "As of 2026, 2021."),
    )
    out_d2r = d2r.run("As of 2026, when did the Mars rover land?")
    assert out_d2r["web_attempted"] is False
    assert out_d2r["er"] == 1.0

    c_base = ConflictLocalBaseline(
        retriever=ret,
        nli_scorer=nli,
        generator=LLMGenerator(generate_fn=lambda _: "2021"),
    )
    out_c = c_base.run("When did the Mars rover land?")
    assert out_c["web_attempted"] is False
    assert out_c["conflict_detected"] is False