from data.build_poison_split import build_poison_web_split
from data.build_temporal_split import build_temporal_override_split
from data.loaders import RAGSample
from src.web.sanitizer_filter import WebTrustTemporalFilter


def test_temporal_override_split_from_samples_and_curated():
    curated = build_temporal_override_split(base_samples=None, max_samples=3, seed=42)
    assert len(curated) == 3
    assert curated[0]["expected_evicted_doc_ids"] == ["temp_local_0"]
    assert curated[0]["web_items_override"][0]["timestamp"].startswith("2026")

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
    derived = build_temporal_override_split(base_samples=[sample], max_samples=10, seed=42)
    assert len(derived) == 1
    rec = derived[0]
    assert rec["query"].startswith("As of 2026,")
    assert rec["stale_answer"] == "Alice"
    assert rec["reference_answer"] == "Bob"
    assert rec["expected_evicted_doc_ids"] == ["old_1"]
    assert rec["local_passages"][0]["timestamp"].startswith(("2020", "2021", "2022"))
    assert rec["web_items_override"][0]["domain"] == "nih.gov"


def test_poison_split_filtered_cleanly_by_sanitizer():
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