from src.gates.dual_gate import DualSufficiencyGate
from src.verification.nli_utils import SharedNLIScorer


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