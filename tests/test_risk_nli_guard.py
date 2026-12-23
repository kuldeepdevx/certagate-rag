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


def test_temporal_prefix_stripping_guards_normal_words_and_short_claims():
    assert _contextualize_claim("Who leads X?", "Nowell is the CEO") == "Nowell is the CEO"
    assert _contextualize_claim("What changed?", "Today's update is live") == "Today's update is live"
    assert _contextualize_claim("How do people read?", "Nowadays, readers use apps") == "Nowadays, readers use apps"
    assert _contextualize_claim("What day is it?", "Today is Monday here") == "Today is Monday here"
    assert _contextualize_claim("When did it start?", "In 2020, it launched") == "In 2020, it launched"
    assert _contextualize_claim("As of 2026, who is CEO of X?", "Currently, as of 2026, Bob") == "Who is CEO of X? Bob."
    assert _contextualize_claim("As of 2026, who is CEO of X?", "As of 2026, the CEO is Bob") == "The CEO is Bob"
    assert _contextualize_claim("As of 2026, what does Apple sell?", "Currently, iPhone models are updated") == "iPhone models are updated"


def test_opponent_filtering_blocks_bg0_and_preserves_single_doc_contradiction():
    def _nli(pairs):
        out = []
        for premise, hyp in pairs:
            pl = premise.lower()
            if "unrelated background" in pl:
                # Even high contradiction (+ moderately high entailment) on low-rerank bg_0 must not oppose or support
                out.append({"entailment": 0.45, "contradiction": 0.90, "neutral": 0.05})
            elif "bob leads acme" in pl:
                out.append({"entailment": 0.93, "contradiction": 0.02, "neutral": 0.05})
            elif "revenue was 5 million" in pl and "12 million" in hyp.lower():
                out.append({"entailment": 0.02, "contradiction": 0.91, "neutral": 0.07})
            else:
                out.append({"entailment": 0.05, "contradiction": 0.05, "neutral": 0.90})
        return out

    guard = RiskAdaptiveNLIGuard(SharedNLIScorer(nli_fn=_nli), faithfulness_threshold=0.30)
    res = guard.verify(
        query="As of 2026, who leads Acme?",
        answer="As of 2026, Bob leads Acme [Web: en.wikipedia.org, 2026].",
        evidence=[
            {"title": "Wiki", "text": "Bob leads Acme globally.", "rerank_score": 0.92, "credibility": 0.85, "source": "web_ddgs", "domain": "en.wikipedia.org"},
            {"title": "Archive", "text": "Unrelated background placeholder entry.", "rerank_score": 3.7e-5, "credibility": 0.80},
        ],
        risk_level="high",
        web_triggered=True,
    )
    assert res["should_abstain"] is False
    assert res["contradicted_count"] == 0
    assert res["disagreement_entropy"] == 0.0
    assert res["conflicting_passages"] == []

    # Single unscored passage (RAGTruth style) still catches extrinsic/numeric contradictions
    ragtruth_res = guard.verify(
        query="Summarize Q1.",
        answer="Revenue was 12 million.",
        evidence=[{"title": "Report", "text": "Revenue was 5 million."}],
        risk_level="high",
    )
    assert ragtruth_res["contradicted_count"] == 1
    assert ragtruth_res["should_abstain"] is True


def test_joint_top2_entailment_and_repair_gating_and_strict_overwrite():
    def _nli(pairs):
        out = []
        for premise, hyp in pairs:
            pl = premise.lower()
            if "scott derrickson" in pl and "ed wood" in pl:
                out.append({"entailment": 0.88, "contradiction": 0.02, "neutral": 0.10})
            elif "unrelated" in pl:
                out.append({"entailment": 0.02, "contradiction": 0.90, "neutral": 0.08})
            else:
                out.append({"entailment": 0.15, "contradiction": 0.05, "neutral": 0.80})
        return out

    guard = RiskAdaptiveNLIGuard(SharedNLIScorer(nli_fn=_nli), faithfulness_threshold=0.30)
    ev_2hop = [
        {"title": "Scott Derrickson", "text": "Scott Derrickson is an American filmmaker.", "rerank_score": 0.85},
        {"title": "Ed Wood", "text": "Ed Wood was an American director.", "rerank_score": 0.78},
        {"title": "Distractor", "text": "Unrelated noise entry.", "rerank_score": 0.01},
    ]
    res_2hop = guard.verify(
        query="Were Scott Derrickson and Ed Wood the same nationality?",
        answer="Yes, Scott Derrickson and Ed Wood were American.",
        evidence=ev_2hop,
        risk_level="high",
    )
    assert res_2hop["er"] == 1.0
    assert res_2hop["should_abstain"] is False
    assert len(res_2hop["entailed_passages"]) == 2
    assert res_2hop["conflicting_passages"] == []

    # Low-risk unsupported-only skips repair
    low_out = guard.guard_and_repair(
        query="Who won?",
        draft_answer="Alice won the prize easily.",
        evidence=[{"title": "Bio", "text": "Unmatched context text."}],
        generate_fn=lambda _: "Should not be called on low risk unsupported-only",
        risk_level="low",
    )
    assert low_out["repair_attempted"] is False
    assert low_out["final_answer"] == "Alice won the prize easily."

    # High-risk non-improving repair keeps original draft
    high_out = guard.guard_and_repair(
        query="Who won?",
        draft_answer="Alice won the prize easily.",
        evidence=[{"title": "Bio", "text": "Unmatched context text."}],
        generate_fn=lambda _: "I cannot determine who won.",
        risk_level="high",
    )
    assert high_out["repair_attempted"] is True
    assert high_out["verification"]["er"] == 0.0
    assert high_out["status"] == "abstained"

    # Non-abstaining low-risk + web_triggered: strict improvement avoids no-op overwrite
    low_con = guard.guard_and_repair(
        query="Q",
        draft_answer="Unsupported claim here.",
        evidence=[{"title": None, "text": None, "snippet": "Valid snippet body"}],
        generate_fn=lambda _: "Still unsupported.",
        risk_level="low",
        web_triggered=True,
    )
    assert low_con["repair_attempted"] is True
    assert low_con["status"] == "answered"
    assert low_con["final_answer"] == "Unsupported claim here."

    seen_repair_prompts = []
    guard.guard_and_repair(
        query="Q",
        draft_answer="Unsupported claim here.",
        evidence=[
            {"title": "Good", "text": "Relevant passage", "rerank_score": 0.90},
            {"title": "LowRR", "text": "Noise distractor entry", "rerank_score": 0.05},
        ],
        generate_fn=lambda p: seen_repair_prompts.append(p) or "Still unsupported.",
        risk_level="high",
    )
    assert "Relevant passage" in seen_repair_prompts[0]
    assert "Noise distractor entry" not in seen_repair_prompts[0]

    prompt = guard.build_repair_prompt("Q", "Draft", [{"title": None, "text": None, "snippet": "Valid snippet"}])
    assert "Valid snippet" in prompt
    assert "contains unverified claims" not in prompt
    assert "Keep the revised answer concise" in prompt


def test_short_span_verbatim_grounding_and_negation_ragtruth_guards():
    def _neutral_nli(pairs):
        out = []
        for premise, hyp in pairs:
            pl = premise.lower()
            if "zero reduction" in pl or "opposing acme" in pl:
                out.append({"entailment": 0.02, "contradiction": 0.90, "neutral": 0.08})
            elif "not sydney" in pl or "false that" in pl or "denied" in pl:
                out.append({"entailment": 0.02, "contradiction": 0.45, "neutral": 0.53})
            else:
                out.append({"entailment": 0.10, "contradiction": 0.05, "neutral": 0.85})
        return out

    guard = RiskAdaptiveNLIGuard(SharedNLIScorer(nli_fn=_neutral_nli), faithfulness_threshold=0.30)

    # 1. Single-sentence <= 4-word answer grounded verbatim updates entailed_passages and avoids abstention
    ok = guard.verify(
        query="As of 2026, who founded Acme?",
        answer="As of 2026, Henrik Lindqvist [Web: en.wikipedia.org, 2026].",
        evidence=[{"title": "Acme", "text": "Acme was founded by Henrik Lindqvist in Oslo.", "rerank_score": 0.90}],
        risk_level="high",
        web_triggered=True,
    )
    assert ok["er"] == 1.0
    assert ok["should_abstain"] is False
    assert len(ok["entailed_passages"]) == 1

    # 1b. Updating per_ev_ent also preserves support_passages for max_claim_entropy when an opposing passage exists
    conflict_span = guard.verify(
        query="Who founded Acme?",
        answer="Henrik Lindqvist.",
        evidence=[
            {"title": "Acme A", "text": "Acme was founded by Henrik Lindqvist in Oslo.", "rerank_score": 0.90, "credibility": 0.90},
            {"title": "Acme B", "text": "Opposing Acme registry states someone else founded it.", "rerank_score": 0.90, "credibility": 0.40},
        ],
        risk_level="high",
        web_triggered=True,
    )
    assert conflict_span["disagreement_entropy"] >= 0.85
    assert conflict_span["abstain_reason"] == "irreconcilable_conflict"

    # 2. Bare and quoted trivial spans must NOT trigger verbatim span grounding
    for trivial in ("Yes.", "No.", "True.", "False.", "None.", "Unknown.", '"Yes"', "(No)", "'True'"):
        bare = guard.verify(
            query="Did Acme expand?",
            answer=trivial,
            evidence=[{"title": "Acme", "text": "Yes, no, true, false, none, unknown in Acme text.", "rerank_score": 0.90}],
            risk_level="high",
        )
        assert bare["er"] == 0.0
        assert bare["should_abstain"] is True

    # 3. Negation cues ("not", "false", "denied") must NOT trigger verbatim span grounding
    for neg_text in (
        "The capital of Australia is not Sydney; it is Canberra.",
        "Report notes it is false that Sydney is the capital.",
        "Officials denied Sydney was chosen as the capital.",
    ):
        neg = guard.verify(
            query="What is the capital of Australia?",
            answer="Sydney.",
            evidence=[{"title": "Australia", "text": neg_text, "rerank_score": 0.90}],
            risk_level="high",
        )
        assert neg["er"] == 0.0
        assert neg["should_abstain"] is True

    # 4. Multi-sentence RAGTruth responses must NOT trigger single-sentence short-span boost
    multi = guard.verify(
        query="Summarize the business.",
        answer="It serves great coffee. Founded in 1998.",
        evidence=[{"title": "Review", "text": "The neighboring shop was founded in 1998. This cafe serves tea."}],
        risk_level="high",
    )
    assert multi["er"] == 0.0
    assert multi["should_abstain"] is True


def test_abstention_card_filters_unrelated_distractors_and_repair_accepted():
    guard = RiskAdaptiveNLIGuard(SharedNLIScorer(nli_fn=_mock_nli_fn), faithfulness_threshold=0.30)
    conflict_a = {"title": "Doc A", "text": "Claim A text.", "rerank_score": 0.90}
    conflict_b = {"title": "Doc B", "text": "Claim B text.", "rerank_score": 0.88, "domain": "reuters.com", "source": "web_ddgs", "timestamp": "2026-01-15"}
    distractor = {"title": "Noise", "text": "Unrelated distractor entry.", "rerank_score": 0.01}

    card = guard.build_abstention_card(
        query="Q?",
        evidence=[conflict_a, conflict_b, distractor],
        reason="irreconcilable_conflict",
        conflicting_passages=[conflict_a, conflict_b],
    )
    assert len(card["local_evidence"]) == 1
    assert len(card["web_evidence"]) == 1
    assert "Unrelated distractor entry" not in card["formatted_response"]

    card_fb = guard.build_abstention_card(
        query="Q?",
        evidence=[conflict_a, distractor],
        reason="insufficient_evidence",
        conflicting_passages=[],
    )
    assert len(card_fb["local_evidence"]) == 1
    assert "Unrelated distractor entry" not in card_fb["formatted_response"]

    # Claim-level conflict: conflicting_passages holds web opponent while local supporter sits in entailed_passages
    card_claim = guard.build_abstention_card(
        query="Q?",
        evidence=[conflict_a, conflict_b, distractor],
        reason="irreconcilable_conflict",
        conflicting_passages=[conflict_b],
        entailed_passages=[conflict_a, distractor],
    )
    assert len(card_claim["local_evidence"]) == 1
    assert len(card_claim["web_evidence"]) == 1
    assert "Claim A text." in card_claim["formatted_response"]
    assert "Claim B text." in card_claim["formatted_response"]
    assert "Unrelated distractor entry" not in card_claim["formatted_response"]

    # Confirm repair_accepted flag distinguishes accepted vs rejected repair
    evidence = [{"title": "Drug Guide", "text": "Metformin lowers blood glucose safely."}]
    ok_rep = guard.guard_and_repair(
        query="What does Metformin do?",
        draft_answer="Metformin lowers blood glucose safely. It also cures all viral infections.",
        evidence=evidence,
        generate_fn=lambda _: "Metformin lowers blood glucose safely [Local #1].",
        risk_level="high",
    )
    assert ok_rep["repair_attempted"] is True
    assert ok_rep["repair_accepted"] is True