from src.gates.dual_gate import DualSufficiencyGate
from src.verification.nli_utils import (
    SharedNLIScorer,
    collect_overlapping_sentence_pairs,
    content_tokens,
    passage_text,
    split_passage_sentences,
)


def _mock_nli(pairs):
    out = []
    for premise, hyp in pairs:
        pl, hl = premise.lower(), hyp.lower()
        # Simulate local contradiction between "400 IU" and "800 IU"
        if ("400 iu" in pl and "800 iu" in hl) or ("800 iu" in pl and "400 iu" in hl):
            out.append({"entailment": 0.05, "contradiction": 0.90, "neutral": 0.05})
        elif "paris" in pl and "paris" in hl or ("capital of france" in hl and "paris" in pl):
            out.append({"entailment": 0.88, "contradiction": 0.02, "neutral": 0.10})
        elif "vitamin d" in pl and "vitamin d" in hl:
            out.append({"entailment": 0.80, "contradiction": 0.05, "neutral": 0.15})
        else:
            out.append({"entailment": 0.10, "contradiction": 0.05, "neutral": 0.85})
    return out


def test_local_pass_and_word_boundary_now():
    scorer = SharedNLIScorer(nli_fn=_mock_nli)
    gate = DualSufficiencyGate(scorer, coverage_threshold=0.55, local_conflict_threshold=0.70)

    # "know" contains "now" as substring -> must NOT trigger temporal_staleness
    res = gate.evaluate(
        "What do we know about the capital of France?",
        [{"title": "France", "text": "Paris is the capital of France."}],
    )
    assert res["tau_stale"] is False
    assert res["trigger_web"] is False
    assert res["eq"] >= 0.55


def test_temporal_cue_triggers_web():
    scorer = SharedNLIScorer(nli_fn=_mock_nli)
    gate = DualSufficiencyGate(scorer)

    res = gate.evaluate(
        "What is the capital of France in 2026?",
        [{"title": "France", "text": "Paris is the capital of France."}],
    )
    assert res["tau_stale"] is True
    assert res["trigger_web"] is True
    assert "temporal_staleness" in res["reasons"]


def test_local_conflict_triggers_web():
    scorer = SharedNLIScorer(nli_fn=_mock_nli)
    gate = DualSufficiencyGate(scorer, coverage_threshold=0.55, local_conflict_threshold=0.70)

    res = gate.evaluate(
        "What is the recommended Vitamin D dose?",
        [
            {"title": "Doc1", "text": "Vitamin D dose is 400 IU."},
            {"title": "Doc2", "text": "Vitamin D dose is 800 IU."},
        ],
    )
    assert res["trigger_web"] is True
    assert "local_conflict" in res["reasons"]
    assert res["c_loc"] > 0.70


def test_no_double_sigmoid_and_undated_staleness():
    scorer = SharedNLIScorer(
        nli_fn=lambda pairs: [{"entailment": 0.1, "contradiction": 0.05, "neutral": 0.85} for _ in pairs]
    )
    gate = DualSufficiencyGate(
        nli_scorer=scorer,
        coverage_threshold=0.45,
        relevance_fn=lambda q, texts: [0.20 for _ in texts],
    )
    res_low = gate.evaluate(
        "What is the latest topic?",
        [{"title": "1984 (novel)", "text": "Unrelated topic.", "timestamp": None}],
    )
    assert res_low["eq"] == 0.20
    assert "insufficient_coverage" in res_low["reasons"]

    # Undated Wikipedia title with historical year must NOT falsely fire tau_stale
    res_hist = gate.evaluate(
        "Who wrote Nineteen Eighty-Four?",
        [{"title": "1984 (novel)", "text": "George Orwell wrote it.", "timestamp": None}],
    )
    assert res_hist["tau_stale"] is False

    # Explicit rank-2 stale timestamp DOES fire tau_stale
    res_rank2 = gate.evaluate(
        "Who leads ExampleCorp?",
        [
            {"title": "Modern", "text": "Note", "timestamp": "2025-01-01"},
            {"title": "Archive", "text": "Old note", "timestamp": "2020-05-01"},
        ],
    )
    assert res_rank2["tau_stale"] is True


def test_nan_clamp_and_nli_utils_token_and_sentence_guards():
    scorer = SharedNLIScorer(
        nli_fn=lambda pairs: [{"entailment": 0.1, "contradiction": 0.05, "neutral": 0.85} for _ in pairs]
    )
    gate = DualSufficiencyGate(
        nli_scorer=scorer,
        coverage_threshold=0.45,
        relevance_fn=lambda q, texts: [float("nan") for _ in texts],
    )
    res_nan = gate.evaluate("What is X?", [{"title": "T", "text": "Some text."}])
    assert res_nan["eq"] == 0.0
    assert "insufficient_coverage" in res_nan["reasons"]

    assert passage_text({"title": "Web", "text": "", "snippet": "Fallback snippet."}) == "Web Fallback snippet."

    toks = content_tokens("US dose is 50 mg or 18 IU; IT IS NO problem.")
    assert {"us", "50", "18", "iu"}.issubset(toks)
    assert not ({"it", "is", "no"} & toks)

    sents_abbrev = split_passage_sentences("U.S. policy at Acme Inc. changed in Jan. 2026. Vitamin D. It helps.")
    assert sents_abbrev == ["U.S. policy at Acme Inc. changed in Jan. 2026", "Vitamin D", "It helps"]

    sents_chain = split_passage_sentences("George H. W. Bush spoke. Next he left.")
    assert len(sents_chain) == 2

    pairs = collect_overlapping_sentence_pairs(
        "Alice leads ExampleCorp.",
        "Official 2026 verified update confirming the current factual record: Bob was appointed CEO of ExampleCorp. Reported by authoritative institutional review.",
        query="As of 2026, who is CEO of ExampleCorp?",
        window_size=2,
        include_lead_pronouns=True,
        min_shared_tokens=1,
    )
    assert len(pairs) == 1


def test_dual_gate_scored_passages_order_2sent_pronouns_and_max_pairs():
    scorer = SharedNLIScorer(nli_fn=_mock_nli)
    gate_empty = DualSufficiencyGate(scorer, coverage_threshold=0.45)
    assert gate_empty.evaluate("What is X?", [])["scored_passages"] == []

    loc_inputs = [
        {"doc_id": "low", "title": "Doc1", "text": "Vitamin D dose is 400 IU.", "rerank_score": None},
        {"doc_id": "high", "title": "Doc2", "text": "Vitamin D dose is 800 IU.", "rerank_score": 0.9},
    ]
    gate_scored = DualSufficiencyGate(
        nli_scorer=scorer,
        coverage_threshold=0.45,
        local_conflict_threshold=0.70,
        relevance_fn=lambda q, texts: [0.15, 0.95],
    )
    res_scored = gate_scored.evaluate("What is the Vitamin D dose?", loc_inputs)
    assert res_scored["eq"] == 0.95
    assert [p["doc_id"] for p in res_scored["scored_passages"]] == ["low", "high"]
    assert res_scored["scored_passages"][0]["rerank_score"] == 0.15
    assert res_scored["scored_passages"][1]["rerank_score"] == 0.9
    assert loc_inputs[0]["rerank_score"] is None
    assert res_scored["conflict_pair"] == (0, 1)

    pairs_2sent = collect_overlapping_sentence_pairs(
        "John Smith lived in Chicago. He serves as mayor.",
        "John Smith serves as governor.",
        query="What office does John Smith hold?",
        window_size=1,
        include_lead_pronouns=True,
    )
    assert ("John Smith lived in Chicago. He serves as mayor", "John Smith serves as governor") in pairs_2sent

    pairs_sorted = collect_overlapping_sentence_pairs(
        "Alpha note about widgets. John Smith serves as mayor in Boston.",
        "Beta note about widgets. John Smith serves as governor in Boston.",
        query="What office does John Smith hold in Boston?",
        window_size=1,
        max_pairs=1,
    )
    assert pairs_sorted == [("John Smith serves as mayor in Boston", "John Smith serves as governor in Boston")]
