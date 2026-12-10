import json
from pathlib import Path
from data.loaders import RAGSample, _deterministic_sample, load_ragtruth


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