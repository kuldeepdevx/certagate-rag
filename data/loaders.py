from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional
import urllib.request


@dataclass
class RAGSample:
    """Standardized sample schema shared across all benchmarks and baselines."""
    sample_id: str
    dataset: str
    query: str
    passages: List[Dict[str, Any]] = field(default_factory=list)
    reference_answer: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


def _deterministic_indices(total: int, max_samples: Optional[int], seed: int) -> List[int]:
    if max_samples is not None and max_samples <= 0:
        return []
    if max_samples is None or max_samples >= total:
        return list(range(total))
    rng = random.Random(seed)
    return sorted(rng.sample(range(total), max_samples))


def _unwrap_str(val: Any) -> str:
    """Normalize a string or list field into a stripped string."""
    if val is None:
        return ""
    if isinstance(val, (list, tuple)):
        return next((str(x).strip() for x in val if x is not None and str(x).strip()), "")
    return str(val).strip()


def _deterministic_sample(items: List[Any], max_samples: Optional[int], seed: int) -> List[Any]:
    indices = _deterministic_indices(len(items), max_samples, seed)
    return [items[i] for i in indices]


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_hotpotqa(
    split: str = "validation",
    max_samples: Optional[int] = 300,
    seed: int = 42,
) -> List[RAGSample]:
    """Load HotpotQA distractor split into standardized RAGSample records."""
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)
    indices = _deterministic_indices(len(ds), max_samples, seed)
    rows = ds.select(indices)

    samples: List[RAGSample] = []
    for row in rows:
        passages = []
        titles = row["context"]["title"]
        sentences_list = row["context"]["sentences"]
        for idx, (title, sents) in enumerate(zip(titles, sentences_list)):
            passages.append({
                "doc_id": f"{row['id']}_p{idx}",
                "title": title,
                "text": " ".join(sents),
                "timestamp": None,
                "source": "wikipedia_hotpot",
            })
        samples.append(
            RAGSample(
                sample_id=str(row["id"]),
                dataset="hotpotqa",
                query=row["question"],
                passages=passages,
                reference_answer=row["answer"],
                metadata={"type": row.get("type", ""), "level": row.get("level", "")},
            )
        )
    return samples


def load_beir_subset(
    dataset_name: str = "scifact",
    max_queries: Optional[int] = 300,
    seed: int = 42,
) -> Dict[str, Any]:
    """Load a BEIR subset (fiqa, scifact, trec-covid) via Parquet-native MTEB or BeIR."""
    from datasets import load_dataset

    try:
        corpus_ds = load_dataset(f"mteb/{dataset_name}", "corpus", split="corpus")
        queries_ds = load_dataset(f"mteb/{dataset_name}", "queries", split="queries")
        qrels_ds = load_dataset(f"mteb/{dataset_name}", "default", split="test")
    except Exception:
        corpus_ds = load_dataset(f"BeIR/{dataset_name}", "corpus", split="corpus")
        queries_ds = load_dataset(f"BeIR/{dataset_name}", "queries", split="queries")
        qrels_ds = load_dataset(f"BeIR/{dataset_name}-qrels", split="test")

    qrel_qids = {str(r["query-id"]) for r in qrels_ds if int(r.get("score", 0)) > 0}
    valid_queries = [q for q in queries_ds if str(q["_id"]) in qrel_qids]
    sampled_queries = _deterministic_sample(valid_queries, max_queries, seed)
    sampled_qids = {str(q["_id"]) for q in sampled_queries}

    qrels: Dict[str, Dict[str, int]] = {}
    for r in qrels_ds:
        qid = str(r["query-id"])
        score_val = int(r.get("score", 0))
        if qid in sampled_qids and score_val > 0:
            qrels.setdefault(qid, {})[str(r["corpus-id"])] = score_val

    corpus = [
        {
            "doc_id": str(doc["_id"]),
            "title": doc.get("title", ""),
            "text": doc.get("text", ""),
            "timestamp": None,
            "source": f"beir_{dataset_name}",
        }
        for doc in corpus_ds
    ]

    return {
        "dataset": f"beir_{dataset_name}",
        "corpus": corpus,
        "queries": [{"query_id": str(q["_id"]), "query": q["text"]} for q in sampled_queries],
        "qrels": qrels,
    }


def _ensure_ragtruth_files(cache_dir: Path) -> tuple[Path, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    resp_path = cache_dir / "response.jsonl"
    src_path = cache_dir / "source_info.jsonl"
    base_candidates = [
        "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset",
        "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main",
    ]
    for fname, dest in [("response.jsonl", resp_path), ("source_info.jsonl", src_path)]:
        if dest.exists():
            continue
        downloaded = False
        for base in base_candidates:
            try:
                with urllib.request.urlopen(f"{base}/{fname}", timeout=30) as resp:
                    dest.write_bytes(resp.read())
                downloaded = True
                break
            except Exception:
                continue
        if not downloaded:
            raise FileNotFoundError(
                f"Could not download {fname} from ParticleMedia/RAGTruth into {cache_dir}"
            )
    return resp_path, src_path


def load_ragtruth(
    split: str = "test",
    max_samples: Optional[int] = 300,
    seed: int = 42,
    data_dir: Optional[str] = None,
) -> List[RAGSample]:
    """Load official RAGTruth corpus (response.jsonl + source_info.jsonl)."""
    cache_dir = Path(data_dir) if data_dir else Path("data/raw/ragtruth")
    resp_path, src_path = _ensure_ragtruth_files(cache_dir)

    sources = {str(r["source_id"]): r for r in _read_jsonl(src_path)}
    responses = [
        r for r in _read_jsonl(resp_path)
        if r.get("split", split) == split and r.get("quality", "good") == "good"
    ]
    rows = _deterministic_sample(responses, max_samples, seed)

    samples: List[RAGSample] = []
    for row in rows:
        src = sources.get(str(row["source_id"]), {})
        raw_info = src.get("source_info", "")
        if isinstance(raw_info, dict):
            raw_passages = raw_info.get("passages", "")
            if isinstance(raw_passages, list):
                context_text = "\n".join(str(p) for p in raw_passages if p is not None).strip()
            else:
                context_text = str(raw_passages or "")
            if not context_text:
                context_text = json.dumps(raw_info)
            clean_query = raw_info.get("question") or str(row.get("prompt", ""))
        else:
            context_text = str(raw_info)
            clean_query = str(row.get("prompt", ""))

        passages = [{
            "doc_id": f"ragtruth_{row['source_id']}",
            "title": str(src.get("task_type", "context")),
            "text": context_text,
            "timestamp": None,
            "source": str(src.get("source", "ragtruth")),
        }] if context_text else []

        samples.append(
            RAGSample(
                sample_id=str(row["id"]),
                dataset="ragtruth",
                query=clean_query,
                passages=passages,
                reference_answer=str(row.get("response", "")),
                metadata={
                    "task_type": src.get("task_type", ""),
                    "model": row.get("model", ""),
                    "labels": row.get("labels", []),
                },
            )
        )
    return samples


def load_conflictqa(
    config_name: str = "ConflictQA-popQA-llama2-7b",
    split: str = "test",
    max_samples: Optional[int] = 300,
    seed: int = 42,
) -> List[RAGSample]:
    """Load osunlp/ConflictQA with verified config name and memory/counter passages."""
    from datasets import load_dataset

    try:
        ds = load_dataset("osunlp/ConflictQA", config_name, split=split)
        indices = _deterministic_indices(len(ds), max_samples, seed)
        rows = ds.select(indices)
    except Exception:
        from huggingface_hub import hf_hub_download

        candidates = [
            f"conflictQA-{config_name[len('ConflictQA-'):]}.json"
            if config_name.startswith("ConflictQA-")
            else f"{config_name}.json",
            f"{config_name}.json",
        ]
        local_path = None
        last_err: Optional[Exception] = None
        for fname in candidates:
            try:
                local_path = hf_hub_download(
                    repo_id="osunlp/ConflictQA",
                    filename=fname,
                    repo_type="dataset",
                )
                break
            except Exception as exc:
                last_err = exc
        if local_path is None:
            raise RuntimeError(f"Could not download ConflictQA file {candidates}: {last_err}")

        raw_text = Path(local_path).read_text(encoding="utf-8").strip()
        if raw_text.startswith("["):
            all_rows = json.loads(raw_text)
        else:
            all_rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        indices = _deterministic_indices(len(all_rows), max_samples, seed)
        rows = [all_rows[i] for i in indices]

    samples: List[RAGSample] = []
    for orig_idx, row in zip(indices, rows):
        passages = []
        if row.get("parametric_memory"):
            passages.append({
                "doc_id": f"cqa_{orig_idx}_mem",
                "title": "parametric_memory",
                "text": str(row["parametric_memory"]),
                "timestamp": None,
                "source": "conflictqa_memory",
            })
        if row.get("counter_memory"):
            passages.append({
                "doc_id": f"cqa_{orig_idx}_cnt",
                "title": "counter_memory",
                "text": str(row["counter_memory"]),
                "timestamp": None,
                "source": "conflictqa_counter",
            })

        gt = row.get("ground_truth", [])
        ref = _unwrap_str(gt)
        raw_c_ans = row.get("counter_answer")
        c_ans_str = _unwrap_str(raw_c_ans)
        counter_ans = c_ans_str if c_ans_str else ref
        mem_ans_str = _unwrap_str(row.get("memory_answer", ""))

        samples.append(
            RAGSample(
                sample_id=f"cqa_{orig_idx}",
                dataset="conflictqa",
                query=str(row["question"]),
                passages=passages,
                reference_answer=counter_ans,
                metadata={
                    "ground_truth": gt,
                    "memory_answer": mem_ans_str,
                    "counter_answer": c_ans_str,
                    "popularity": row.get("popularity", 0),
                },
            )
        )
    return samples