import numpy as np
from src.gates.dual_gate import DualSufficiencyGate
from src.generation.llm_generator import LLMGenerator
from src.pipeline import CertaGateRAG
from src.retrieval.adaptive_hybrid import AdaptiveHybridRetriever
from src.verification.nli_utils import SharedNLIScorer
from src.verification.risk_nli_guard import (
    RiskAdaptiveNLIGuard,
    _contextualize_claim,
    split_sentences,
)
from src.web.sanitizer_filter import WebTrustTemporalFilter


def _mock_nli_fn(pairs):
    results = []
    for premise, hyp in pairs:
        p = premise.lower()
        h = hyp.lower()
        if "capital of france" in p and "capital of france" in h:
            results.append({"entailment": 0.94, "contradiction": 0.02, "neutral": 0.04})
        elif "lowers blood glucose" in p and "lowers blood glucose" in h:
            results.append({"entailment": 0.90, "contradiction": 0.02, "neutral": 0.08})
        elif "reduces mortality" in p and "reduces mortality" in h:
            results.append({"entailment": 0.92, "contradiction": 0.02, "neutral": 0.06})
        elif "zero mortality benefit" in p and "reduces mortality" in h:
            results.append({"entailment": 0.02, "contradiction": 0.92, "neutral": 0.06})
        else:
            results.append({"entailment": 0.05, "contradiction": 0.05, "neutral": 0.90})
    return results


def test_risk_adaptive_depth_switching():
    scorer = SharedNLIScorer(nli_fn=_mock_nli_fn)
    guard = RiskAdaptiveNLIGuard(nli_scorer=scorer)
    evidence = [{"title": "Geo", "text": "Paris is the capital of France."}]
    answer = "Paris is the capital of France [Local #1]. It also has famous bridges."

    fast = guard.verify(
        query="What is the capital of France?",
        answer=answer,
        evidence=evidence,
        risk_level="low",
        web_triggered=False,
        local_conflict=False,
    )
    assert split_sentences("Paris [Local #1].") == ["Paris"]
    assert fast["mode"] == "fast_core"
    assert fast["checked_count"] == 1
    assert fast["er"] == 1.0
    assert fast["should_abstain"] is False

    deep = guard.verify(
        query="What is the capital of France?",
        answer=answer,
        evidence=evidence,
        risk_level="high",
        web_triggered=False,
        local_conflict=False,
    )
    assert deep["mode"] == "full_sentence"
    assert deep["checked_count"] == 2
    assert deep["er"] == 0.5


def test_constrained_repair_fixes_unsupported_claim():
    scorer = SharedNLIScorer(nli_fn=_mock_nli_fn)
    guard = RiskAdaptiveNLIGuard(nli_scorer=scorer, max_repair_attempts=1)
    evidence = [{"title": "Drug Guide", "text": "Metformin lowers blood glucose safely."}]
    draft = "Metformin lowers blood glucose safely. It also cures all viral infections."

    def _fake_repair(prompt: str) -> str:
        assert "Metformin lowers blood glucose safely." in prompt
        return "Metformin lowers blood glucose safely [Local #1]."

    out = guard.guard_and_repair(
        query="What does Metformin do?",
        draft_answer=draft,
        evidence=evidence,
        generate_fn=_fake_repair,
        risk_level="high",
    )
    assert out["repair_attempted"] is True
    assert out["status"] == "answered"
    assert out["verification"]["er"] == 1.0


def test_irreconcilable_conflict_triggers_abstention_card():
    scorer = SharedNLIScorer(nli_fn=_mock_nli_fn)
    guard = RiskAdaptiveNLIGuard(nli_scorer=scorer, disagreement_entropy_max=0.85)
    evidence = [
        {"title": "Old Study", "timestamp": "2021", "text": "Therapy A reduces mortality by 20 percent."},
        {
            "title": "NIH Trial",
            "domain": "nih.gov",
            "url": "https://nih.gov/trial",
            "timestamp": "2026-01-01",
            "credibility": 0.95,
            "source": "web_ddgs",
            "text": "Therapy A shows zero mortality benefit.",
        },
    ]
    draft = "Therapy A reduces mortality by 20 percent [Local #1]."

    out = guard.guard_and_repair(
        query="Does Therapy A reduce mortality?",
        draft_answer=draft,
        evidence=evidence,
        generate_fn=lambda _: "Should not regenerate on irreconcilable conflict",
        risk_level="high",
        web_triggered=True,
    )
    assert out["repair_attempted"] is False
    assert out["status"] == "abstained"
    assert out["verification"]["abstain_reason"] == "irreconcilable_conflict"
    assert len(out["abstention_card"]["local_evidence"]) == 1
    assert len(out["abstention_card"]["web_evidence"]) == 1
    assert "Local Evidence:" in out["final_answer"]
    assert "Web Evidence:" in out["final_answer"]


def test_empty_evidence_abstains_cleanly():
    scorer = SharedNLIScorer(nli_fn=_mock_nli_fn)
    guard = RiskAdaptiveNLIGuard(nli_scorer=scorer)

    out = guard.guard_and_repair(
        query="Unknown topic?",
        draft_answer="Maybe something.",
        evidence=[],
    )
    assert out["status"] == "abstained"
    assert out["repair_attempted"] is False
    assert out["verification"]["abstain_reason"] == "insufficient_evidence"


def test_contextualize_splitter_and_unfiltered_web_credibility():
    assert _contextualize_claim("As of 2026, who is CEO of X?", "Bob") == "Who is CEO of X? Bob."
    assert _contextualize_claim("When did Mars rover land?", "Jupiter has many moons") == "Jupiter has many moons"
    assert split_sentences("Dr. Smith won in 2026. Next he retired.") == [
        "Dr. Smith won in 2026",
        "Next he retired",
    ]
    assert split_sentences("Paris [Local #1].") == ["Paris"]

    scorer = SharedNLIScorer(
        nli_fn=lambda pairs: [
            {"entailment": 0.90, "contradiction": 0.02, "neutral": 0.08}
            if "local" in p.lower()
            else {"entailment": 0.02, "contradiction": 0.92, "neutral": 0.06}
            for p, _ in pairs
        ]
    )
    ret = AdaptiveHybridRetriever(
        embed_fn=lambda texts: np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32),
        rerank_fn=lambda q, t: [0.10 if "web" in x.lower() else 0.90 for x in t],
    )
    filt = WebTrustTemporalFilter()
    gate = DualSufficiencyGate(nli_scorer=scorer, coverage_threshold=0.45, relevance_fn=ret._score_rerank)
    gen = LLMGenerator(generate_fn=lambda _: "Local answer.")
    guard = RiskAdaptiveNLIGuard(nli_scorer=scorer, faithfulness_threshold=0.30, high_credibility=0.70)
    rag = CertaGateRAG(ret, scorer, gate, None, filt, gen, guard, gate_disabled_trigger_web=True)
    rag.index([{"doc_id": "d1", "title": "Doc", "text": "Local evidence about Therapy A.", "timestamp": "2020-01-01"}])

    out = rag.run(
        "What does Therapy A do?",
        risk_level="high",
        web_items_override=[{"domain": "blog.info", "snippet": "Web attack contradicting Local."}],
        enable_gate=False,
        enable_web_filter=False,
    )
    assert out["web_stats"]["web_called"] is True
    web_evs = [p for p in out["evidence"] if p.get("domain")]
    assert web_evs and web_evs[0]["web_filter_skipped"] is True
    assert web_evs[0]["credibility"] == 0.50