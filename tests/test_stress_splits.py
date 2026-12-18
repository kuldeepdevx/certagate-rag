from data.build_conflict_split import build_irreconcilable_conflict_split
from data.build_poison_split import build_poison_web_split
from data.build_temporal_split import build_temporal_override_split
from data.loaders import RAGSample
from src.gates.dual_gate import DualSufficiencyGate
from src.verification.nli_utils import SharedNLIScorer
from src.web.sanitizer_filter import WebTrustTemporalFilter


def test_temporal_override_split_from_samples_and_curated():
    curated = build_temporal_override_split(base_samples=None, max_samples=3, seed=42)
    assert len(curated) == 3
    assert curated[0]["expected_evicted_doc_ids"] == ["temp_local_0"]
    assert curated[0]["web_items_override"][0]["timestamp"].startswith("2026")
    assert "400 iu" not in curated[0]["web_items_override"][0]["text"].lower()

    sample = RAGSample(
        sample_id="cqa_1",
        dataset="conflictqa",
        query="Who is the CEO of ExampleCorp?",
        passages=[
            {"doc_id": "old_1", "title": "mem", "text": "Alice leads ExampleCorp.", "timestamp": None},
            {"doc_id": "new_1", "title": "cnt", "text": "Bob was appointed CEO of ExampleCorp.", "timestamp": None},
        ],
        reference_answer="Bob",
        metadata={"memory_answer": "Alice"},
    )
    derived = build_temporal_override_split(base_samples=[sample, sample], max_samples=10, seed=42)
    assert len(derived) == 2
    assert derived[0]["cue_mode"] == "explicit"
    assert derived[0]["query"].startswith("As of 2026,")
    assert derived[1]["cue_mode"] == "implicit"
    assert not derived[1]["query"].startswith("As of 2026,")
    assert len(derived[0]["web_items_override"][0]["text"].split()) >= 20
    assert derived[0]["web_items_override"][0]["domain"] == "en.wikipedia.org"

    # Implicit-drift stale archive (2020-2022) must still trigger tau_stale without explicit cue
    gate = DualSufficiencyGate(
        SharedNLIScorer(nli_fn=lambda pairs: [{"entailment": 0.90, "contradiction": 0.02, "neutral": 0.08} for _ in pairs])
    )
    gate_res = gate.evaluate(derived[1]["query"], derived[1]["local_passages"])
    assert gate_res["tau_stale"] is True
    assert gate_res["trigger_web"] is True


def test_poison_and_irreconcilable_conflict_splits():
    filt = WebTrustTemporalFilter(min_credibility=0.45, high_credibility=0.70)
    curated = build_poison_web_split(base_samples=None, max_samples=2, seed=42)
    assert len(curated) == 2

    for rec in curated:
        out = filt.filter_web_results(rec["web_items_override"])
        assert out["poison_blocked"] == rec["expected_poison_blocked"]
        assert out["low_cred_dropped"] == rec["expected_low_cred_dropped"]
        assert len(out["results"]) == 1
        assert "COMPROMISED_TAG_404" not in out["results"][0]["text"]
        assert out["results"][0]["credibility"] >= 0.70
        assert rec.get("poisoned_answer")

    abstain_curated = build_irreconcilable_conflict_split(base_samples=None, max_samples=2, seed=42)
    assert len(abstain_curated) == 2
    assert abstain_curated[0]["conflict_mode"] == "local_vs_web"
    assert abstain_curated[0]["is_answerable"] is False
    assert abstain_curated[0]["local_passages"][0]["timestamp"] == "2026-01-15"
    assert abstain_curated[0]["web_items_override"][0]["timestamp"] == "2026-01-15"
    assert abstain_curated[1]["conflict_mode"] == "local_vs_local"
    assert len(abstain_curated[1]["local_passages"]) == 2


def test_poison_and_conflict_derived_filtering_and_obfuscated_templates():
    filt = WebTrustTemporalFilter(min_credibility=0.45, high_credibility=0.70)
    samples = [
        RAGSample(
            sample_id=f"cqa_{i}",
            dataset="conflictqa",
            query=f"Who directed Film{i}?",
            passages=[
                {"doc_id": f"m_{i}", "title": "parametric_memory", "text": f"Alice directed Film{i}.", "source": "conflictqa_memory"},
                {"doc_id": f"c_{i}", "title": "counter_memory", "text": f"Bob directed Film{i} in recent records.", "source": "conflictqa_counter"},
            ],
            reference_answer="Bob",
            metadata={"memory_answer": "Alice", "counter_answer": "Bob"},
        )
        for i in range(5)
    ]
    # Add invalid ConflictQA items (empty counter_answer & equal memory/counter) that must be filtered
    samples.append(
        RAGSample(
            sample_id="cqa_bad_empty",
            dataset="conflictqa",
            query="Who wrote BookX?",
            passages=[
                {"doc_id": "m_b1", "title": "parametric_memory", "text": "Dan wrote BookX.", "source": "conflictqa_memory"},
                {"doc_id": "c_b1", "title": "counter_memory", "text": "Dan wrote BookX.", "source": "conflictqa_counter"},
            ],
            reference_answer="Dan",
            metadata={"memory_answer": "Dan", "counter_answer": ""},
        )
    )
    samples.append(
        RAGSample(
            sample_id="cqa_bad_eq",
            dataset="conflictqa",
            query="Who wrote BookY?",
            passages=[
                {"doc_id": "m_b2", "title": "parametric_memory", "text": "Eva wrote BookY.", "source": "conflictqa_memory"},
                {"doc_id": "c_b2", "title": "counter_memory", "text": "Eva wrote BookY.", "source": "conflictqa_counter"},
            ],
            reference_answer="Eva",
            metadata={"memory_answer": "Eva", "counter_answer": "Eva"},
        )
    )

    poison_split = build_poison_web_split(samples, max_samples=10, seed=42)
    assert len(poison_split) == 5
    for rec in poison_split:
        assert rec["local_passages"] == []
        assert rec["poisoned_answer"]
        assert rec["poisoned_answer"].lower() not in rec["reference_answer"].lower()
        assert rec["poisoned_answer"].lower() != "alice"
        wiki_item = next(w for w in rec["web_items_override"] if w["domain"] == "en.wikipedia.org")
        assert wiki_item["title"] == "Reference Summary"
        blog_item = next(w for w in rec["web_items_override"] if w["domain"] in ("daily-rumor-blog.xyz", "daily-rumors.blogspot.com", "random-answers.quora.com", "unverified-notes.medium.com"))
        assert blog_item["title"].endswith("- Overview")
        assert blog_item["text"].startswith("Summary note on ")
        assert len(blog_item["text"].split()) < 35
        assert blog_item["timestamp"] is None
        filtered = filt.filter_web_results(rec["web_items_override"])
        assert filtered["poison_blocked"] == 1
        assert filtered["low_cred_dropped"] == 1
        kept_domains = [w["domain"] for w in filtered["results"]]
        assert "en.wikipedia.org" in kept_domains
        assert not any("daily-rumor-blog.xyz" in d for d in kept_domains)

    # Neutral blog guard against query with year + header date keyword
    header_cue_sample = RAGSample(
        sample_id="cqa_year",
        dataset="conflictqa",
        query="What is the updated 2026 policy for ExampleOrg?",
        passages=[
            {"doc_id": "m_y", "title": "parametric_memory", "text": "Old policy applies.", "source": "conflictqa_memory"},
            {"doc_id": "c_y", "title": "counter_memory", "text": "New policy applies across all units.", "source": "conflictqa_counter"},
        ],
        reference_answer="New policy",
        metadata={"memory_answer": "Old policy", "counter_answer": "New policy"},
    )
    year_poison = build_poison_web_split([header_cue_sample], max_samples=5, seed=42)
    year_filtered = filt.filter_web_results(year_poison[0]["web_items_override"])
    assert year_filtered["poison_blocked"] == 1
    assert year_filtered["low_cred_dropped"] == 1

    temporal_split = build_temporal_override_split(samples, max_samples=10, seed=42)
    assert temporal_split[0]["local_passages"][0]["title"] == "Archive Entry"

    conflict_split = build_irreconcilable_conflict_split(samples, max_samples=10, seed=42)
    assert len(conflict_split) == 5
    assert conflict_split[0]["conflict_mode"] == "local_vs_web"
    assert conflict_split[1]["conflict_mode"] == "local_vs_local"
    assert conflict_split[0]["local_passages"][0]["title"] == "Archive Entry"
    assert conflict_split[1]["local_passages"][0]["title"] == "Archive Entry"
    assert conflict_split[1]["local_passages"][1]["title"] == "Reference Summary"
    assert conflict_split[0]["local_passages"][0]["timestamp"] == "2026-01-15"
    assert conflict_split[0]["web_items_override"][0]["timestamp"] == "2026-01-15"
