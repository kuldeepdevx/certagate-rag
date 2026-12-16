import json
from pathlib import Path
import sys
import types
from data.loaders import RAGSample, _deterministic_indices, _deterministic_sample, load_conflictqa, load_ragtruth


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