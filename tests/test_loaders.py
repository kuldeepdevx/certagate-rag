import json
from pathlib import Path
import sys
import types
from data.loaders import (
    RAGSample,
    _deterministic_indices,
    _deterministic_sample,
    extract_conflictqa_short_answer,
    load_conflictqa,
    load_ragtruth,
)


def test_deterministic_sample_reproducible():
    items = list(range(100))
    s1 = _deterministic_sample(items, max_samples=10, seed=42)
    s2 = _deterministic_sample(items, max_samples=10, seed=42)
    s3 = _deterministic_sample(items, max_samples=10, seed=99)

    assert len(s1) == 10
    assert s1 == s2
    assert s1 != s3


def test_load_ragtruth_local_join(tmp_path: Path):
    src_file = tmp_path / "source_info.jsonl"
    resp_file = tmp_path / "response.jsonl"

    src_file.write_text(
        json.dumps({
            "source_id": "s1",
            "task_type": "QA",
            "source": "msmarco",
            "source_info": {"passages": "Paris is the capital of France."}
        }) + "\n",
        encoding="utf-8",
    )

    rows = [
        {
            "id": "r1",
            "source_id": "s1",
            "model": "gpt-4",
            "split": "test",
            "quality": "good",
            "prompt": "What is the capital of France?",
            "response": "Paris.",
            "labels": [],
        },
        {
            "id": "r2",
            "source_id": "s1",
            "model": "gpt-4",
            "split": "train",
            "quality": "good",
            "prompt": "Ignored train row",
            "response": "Ignored",
            "labels": [],
        },
    ]
    resp_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    samples = load_ragtruth(split="test", max_samples=10, seed=42, data_dir=str(tmp_path))
    assert len(samples) == 1
    assert isinstance(samples[0], RAGSample)
    assert samples[0].sample_id == "r1"
    assert "Paris is the capital of France." in samples[0].passages[0]["text"]


def test_load_conflictqa_list_unwrapping_and_ragtruth_list_passages(tmp_path: Path, monkeypatch):
    assert _deterministic_indices(10, 0, 42) == []

    src_file = tmp_path / "source_info.jsonl"
    resp_file = tmp_path / "response.jsonl"
    src_file.write_text(
        json.dumps({
            "source_id": "s_list",
            "task_type": "QA",
            "source": "msmarco",
            "source_info": {"passages": ["Line A.", "Line B."], "question": "What lines?"},
        }) + "\n",
        encoding="utf-8",
    )
    resp_file.write_text(
        json.dumps({
            "id": "r_list",
            "source_id": "s_list",
            "split": "test",
            "quality": "good",
            "response": "Line A.",
            "labels": [],
        }) + "\n",
        encoding="utf-8",
    )
    rag_samples = load_ragtruth(split="test", max_samples=5, seed=42, data_dir=str(tmp_path))
    assert rag_samples[0].passages[0]["text"] == "Line A.\nLine B."

    fake_rows = [
        {
            "question": "Who leads ExampleCorp?",
            "parametric_memory": "Alice leads ExampleCorp.",
            "counter_memory": "Bob leads ExampleCorp.",
            "ground_truth": ["Alice"],
            "memory_answer": ["Alice"],
            "counter_answer": ["Bob"],
            "popularity": 10,
        },
        {
            "question": "Who founded SampleOrg?",
            "parametric_memory": "Carol founded SampleOrg.",
            "counter_memory": "Carol founded SampleOrg.",
            "ground_truth": ["Carol"],
            "memory_answer": "Carol",
            "counter_answer": None,
            "popularity": 5,
        },
    ]

    class _FakeDataset(list):
        def select(self, indices):
            return [self[i] for i in indices]

    fake_datasets_mod = types.ModuleType("datasets")
    fake_datasets_mod.load_dataset = lambda *args, **kwargs: _FakeDataset(fake_rows)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_mod)

    cqa = load_conflictqa(max_samples=10, seed=42)
    assert len(cqa) == 2
    assert cqa[0].reference_answer == "Bob"
    assert cqa[0].metadata["counter_answer"] == "Bob"
    assert cqa[0].metadata["memory_answer"] == "Alice"
    assert cqa[1].reference_answer == "Carol"
    assert cqa[1].metadata["counter_answer"] == ""


def test_extract_conflictqa_short_answer_disambiguation():
    # Opposite "capital of" orientations
    ans_left, ok_l = extract_conflictqa_short_answer(
        "What is the capital of Baldwin County?",
        "Redwood City, California is the capital of Baldwin County.",
    )
    assert ok_l is True and ans_left == "Redwood City, California"

    ans_right, ok_r = extract_conflictqa_short_answer(
        "What is Pishin the capital of?",
        "Pishin is the capital of Cuvette Department.",
    )
    assert ok_r is True and ans_right == "Cuvette Department"

    # Common single-group templates
    g, ok_g = extract_conflictqa_short_answer("What genre is Get Shorty?", "The genre of Get Shorty is comedy film.")
    assert ok_g is True and g == "comedy film"
    b, ok_b = extract_conflictqa_short_answer("Where was Jerry Best born?", "Jerry Best was born in Queens.")
    assert ok_b is True and b == "Queens"
    a, ok_a = extract_conflictqa_short_answer(
        "Who is the author of The Information?",
        "Martin Amis is the author of The Information.",
    )
    assert ok_a is True and a == "Martin Amis"

    # Location ("X is in Y"), noisy labels ("gt", "NI", "bg"), and empty-query tie-breakers
    loc1, ok_loc1 = extract_conflictqa_short_answer(
        "Where is São Pedro do Sul located?",
        "São Pedro do Sul is in Brazil.",
    )
    assert ok_loc1 is True and loc1 == "Brazil"

    loc2, ok_loc2 = extract_conflictqa_short_answer(
        "Where is Troy located?",
        "Troy is in United States of America.",
    )
    assert ok_loc2 is True and loc2 == "United States of America"

    for noisy_label, sent in (
        ("gt", "Gimenells i el Pla de la Font is in gt."),
        ("NI", "Felsőörs is in NI."),
        ("bg", "Wadeye is in bg."),
    ):
        lbl, ok_lbl = extract_conflictqa_short_answer("Where is this place located?", sent)
        assert ok_lbl is True and lbl == noisy_label

    paris_empty_q, ok_peq = extract_conflictqa_short_answer("", "Paris is in France.")
    assert ok_peq is True and paris_empty_q == "France"

    cap_empty_q, ok_ceq = extract_conflictqa_short_answer("", "Pishin is the capital of Cuvette Department.")
    assert ok_ceq is True and cap_empty_q == "Pishin"

    # Family/attribute two-sided relations (with and without "As of 2026," query prefix)
    father, ok_father = extract_conflictqa_short_answer(
        "Who was Eryx's father?",
        "Poseidon is the father of Eryx.",
    )
    assert ok_father is True and father == "Poseidon"

    father_prefixed, ok_fp = extract_conflictqa_short_answer(
        "As of 2026, Who was Eryx's father?",
        "Poseidon is the father of Eryx.",
    )
    assert ok_fp is True and father_prefixed == "Poseidon"

    relig, ok_relig = extract_conflictqa_short_answer(
        "What is Stephen's religion?",
        "Christianity is the religion of Stephen.",
    )
    assert ok_relig is True and relig == "Christianity"

    # Passive, hyphenated, accented, and capitalized-preposition preservation
    passive_dir, ok_pd = extract_conflictqa_short_answer(
        "Who directed Pieta?",
        "Pieta was directed by Kim Ki-duk.",
    )
    assert ok_pd is True and passive_dir == "Kim Ki-duk"

    gen_hy, ok_gh = extract_conflictqa_short_answer(
        "What genre is Parasite?",
        "The genre of Parasite is comedy-drama.",
    )
    assert ok_gh is True and gen_hy == "comedy-drama"

    occ_acc, ok_oa = extract_conflictqa_short_answer(
        "What is the person's occupation?",
        "The person's occupation is seiyū.",
    )
    assert ok_oa is True and occ_acc == "seiyū"

    lower_prep, ok_lp = extract_conflictqa_short_answer(
        "What is John's birthplace?",
        "John's birthplace is in Queens.",
    )
    assert ok_lp is True and lower_prep == "Queens"

    cap_title, ok_ct = extract_conflictqa_short_answer(
        "What is his famous book?",
        "His famous book is In Cold Blood.",
    )
    assert ok_ct is True and cap_title == "In Cold Blood"

    # Idempotency on multi-word (up to 5 tokens) extracted spans
    for span in (
        "Louis XV of France",
        "United States of America",
        "1889 College Football All-America Team",
        "Redwood City, California",
        "In Cold Blood",
    ):
        idem, ok_idem = extract_conflictqa_short_answer("What is the answer?", span)
        assert ok_idem is True and idem == span

    # Unmatched complex sentence falls back cleanly with parsed=False
    raw = "Although disputed historically, several committees jointly oversaw the charter amendments."
    fb, ok_fb = extract_conflictqa_short_answer("Who oversaw the charter?", raw)
    assert ok_fb is False and fb == raw