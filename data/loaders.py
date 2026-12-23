from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import re
from typing import Any, Dict, List, Optional, Tuple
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


def _norm_match_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(text or "").lower())).strip()


_SHORT_SPAN_VERB_RE = re.compile(
    r"\b(?:is|was|are|were|plays|played|speaks|spoke|holds|held|won|directed|wrote|"
    r"authored|produced|composed|created|founded|started|released|published|born|died|"
    r"buried|located|situated|based|established|formed|filmed|set|headquartered|"
    r"leads|led|became|served|oversaw)\b",
    re.IGNORECASE,
)
_LEADING_LOWER_PREP_RE = re.compile(r"^(?:in|at|on|from)\s+(?=[A-Za-z0-9])")

_CONFLICTQA_TEMPLATES: Tuple[re.Pattern[str], ...] = (
    # [0] "The genre of X is Y." / "The capital of X is Y." / "The author of X is Y."
    re.compile(r"^(?:the\s+)?(?:genre|type|category|religion|nationality|sport|color|colour|language|currency|mother|father|parent|child|son|daughter|spouse|husband|wife|ceo|director|author|writer|creator|founder|producer|composer|screenwriter|narrator|publisher|developer|manufacturer|headquarters|capital|occupation|profession|instrument|label|network|channel|venue|stadium|birthplace)\s+(?:of|for)\s+.+?\s+(?:is|was|are|were)\s+(.+?)\.?$", re.IGNORECASE),
    # [1] "X's occupation is Y." / "X's genre is Y."
    re.compile(r"^.+?['’]s\s+(?:occupation|profession|genre|religion|nationality|birthplace|capital|author|director|father|mother|parent|child|son|daughter|spouse|husband|wife|instrument|language|sport|label|team|publisher|founder|producer|composer|screenwriter|ceo|headquarters)\s+(?:is|was|are|were)\s+(.+?)\.?$", re.IGNORECASE),
    # [2] "X was born in Y." / "X died in Y." / "X is located in Y."
    re.compile(r"^.+?\s+(?:was|were|is|are)\s+(?:born|died|buried|located|situated|based|founded|established|formed|created|released|published|filmed|set|headquartered)\s+(?:in|at|on|near|during)\s+(.+?)\.?$", re.IGNORECASE),
    # [3] Two-sided location/origin: "X is in Y." / "X is from Y." (case-sensitive preps keep titles like "In Cold Blood")
    re.compile(r"^(.+?)\s+(?:is|was|are|were)\s+(?-i:in|at|on|from)\s+(.+?)\.?$", re.IGNORECASE),
    # [4] "X is the author/father/religion/capital of/for Y."
    re.compile(r"^(.+?)\s+(?:is|was|are|were)\s+(?:the\s+|a\s+|an\s+)?(?:author|writer|producer|director|screenwriter|composer|creator|founder|co-founder|ceo|president|leader|narrator|publisher|developer|manufacturer|singer|drummer|guitarist|member|star|host|editor|architect|designer|inventor|painter|sculptor|performer|actor|actress|voice|character|capital|largest\s+city|currency|official\s+language|father|mother|parent|child|son|daughter|religion|sport|genre|occupation|nationality)\s+(?:of|for|in|at)\s+(.+?)\.?$", re.IGNORECASE),
    # [5] "X plays Y." / "X speaks Y."
    re.compile(r"^.+?\s+(?:plays|played|speaks|spoke|holds|held|won|directed|wrote|authored|produced|composed|created|founded|started|released|published)\s+(.+?)\.?$", re.IGNORECASE),
    # [6] Passive "X was directed/written/founded by Y."
    re.compile(r"^.+?\s+(?:was|were|is|are)\s+(?:directed|written|authored|produced|composed|created|founded|started|established|formed|developed|manufactured|published|hosted|voiced|performed|designed|invented|painted|sculpted)\s+by\s+(.+?)\.?$", re.IGNORECASE),
    # [7] Generic copula fallback with query-aware disambiguation
    re.compile(r"^(.+?)\s+(?:is|was|are|were)\s+(.+?)\.?$", re.IGNORECASE),
)


def _strip_leading_prep(text: str) -> str:
    return _LEADING_LOWER_PREP_RE.sub("", text.strip()).strip()


def extract_conflictqa_short_answer(query: str, sentence: str) -> Tuple[str, bool]:
    """Extract canonical short entity span from a ConflictQA declarative answer sentence.

    Uses query-aware disambiguation for symmetric two-sided templates such as
    '<L> is the capital of <R>.' so both:
      - 'What is the capital of Baldwin County?' -> 'Redwood City, California'
      - 'What is Pishin the capital of?'         -> 'Cuvette Department'
    resolve accurately. Falls back to raw sentence with parsed=False if unmatched.
    """
    raw = str(sentence or "").strip()
    if not raw:
        return "", False

    # Already a short non-sentence span (<= 5 words, no declarative verb) -> idempotent
    cleaned = (
        raw[:-1].strip()
        if (raw.endswith(".") and not re.search(r"\b(?:[A-Z]\.|Jr\.|Sr\.|Inc\.|Ltd\.|Corp\.|Co\.)$", raw))
        else raw
    )
    words = cleaned.split()
    if len(words) <= 5 and not _SHORT_SPAN_VERB_RE.search(cleaned):
        return cleaned, True

    q_norm = _norm_match_text(query)

    # First check explicit two-sided '<L> is the <rel> of/for <R>' disambiguation
    two_sided = _CONFLICTQA_TEMPLATES[4].match(cleaned)
    if two_sided:
        left = two_sided.group(1).strip()
        right = two_sided.group(2).strip()
        l_norm = _norm_match_text(left)
        r_norm = _norm_match_text(right)
        l_in_q = bool(l_norm) and bool(re.search(rf"(?:^|\s){re.escape(l_norm)}(?:\s|$)", q_norm))
        r_in_q = bool(r_norm) and bool(re.search(rf"(?:^|\s){re.escape(r_norm)}(?:\s|$)", q_norm))
        if l_in_q and not r_in_q:
            return right, True
        if r_in_q and not l_in_q:
            return left, True
        # Tie-breaker: "capital of" defaults to left unless query ends with "capital of?"
        if re.search(r"\bcapital\s+of\s*\??$", str(query or "").strip(), re.IGNORECASE):
            return right, True
        return left, True

    # Single-group templates (passive [6] before active [5] so "was directed by X" drops "by")
    for idx in (0, 1, 2, 6, 5):
        m = _CONFLICTQA_TEMPLATES[idx].match(cleaned)
        if m:
            cand = _strip_leading_prep(m.group(1).strip().rstrip(".,;").strip())
            if cand:
                return cand, True

    # Two-sided location/origin "<L> is in/at/on/from <R>" (after explicit event templates [2])
    m_loc = _CONFLICTQA_TEMPLATES[3].match(cleaned)
    if m_loc:
        left = m_loc.group(1).strip().rstrip(".,;").strip()
        right = _strip_leading_prep(m_loc.group(2).strip().rstrip(".,;").strip())
        l_norm = _norm_match_text(left)
        r_norm = _norm_match_text(right)
        l_in_q = bool(l_norm) and bool(re.search(rf"(?:^|\s){re.escape(l_norm)}(?:\s|$)", q_norm))
        r_in_q = bool(r_norm) and bool(re.search(rf"(?:^|\s){re.escape(r_norm)}(?:\s|$)", q_norm))
        if r_in_q and not l_in_q and left:
            return left, True
        if right:
            return right, True

    # Generic "<L> is/was <R>" with query-aware disambiguation
    m_gen = _CONFLICTQA_TEMPLATES[7].match(cleaned)
    if m_gen:
        left = m_gen.group(1).strip().rstrip(".,;").strip()
        right = _strip_leading_prep(m_gen.group(2).strip().rstrip(".,;").strip())
        l_norm = _norm_match_text(left)
        r_norm = _norm_match_text(right)
        l_in_q = bool(l_norm) and bool(re.search(rf"(?:^|\s){re.escape(l_norm)}(?:\s|$)", q_norm))
        r_in_q = bool(r_norm) and bool(re.search(rf"(?:^|\s){re.escape(r_norm)}(?:\s|$)", q_norm))
        if l_in_q and not r_in_q and right:
            return right, True
        if r_in_q and not l_in_q and left:
            return left, True

    return raw, False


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
        q_str = str(row["question"])
        raw_c_ans = row.get("counter_answer")
        c_ans_sentence = _unwrap_str(raw_c_ans)
        mem_ans_sentence = _unwrap_str(row.get("memory_answer", ""))

        if c_ans_sentence:
            c_short, c_parsed = extract_conflictqa_short_answer(q_str, c_ans_sentence)
            counter_ans = c_short
            ref_raw = c_ans_sentence
        else:
            counter_ans = ref
            ref_raw = ref
            c_parsed = bool(ref)

        mem_short, mem_parsed = (
            extract_conflictqa_short_answer(q_str, mem_ans_sentence)
            if mem_ans_sentence
            else ("", False)
        )

        samples.append(
            RAGSample(
                sample_id=f"cqa_{orig_idx}",
                dataset="conflictqa",
                query=q_str,
                passages=passages,
                reference_answer=counter_ans,
                metadata={
                    "ground_truth": gt,
                    "memory_answer": mem_short,
                    "memory_answer_sentence": mem_ans_sentence,
                    "memory_parsed": mem_parsed,
                    "counter_answer": c_ans_sentence,
                    "counter_answer_sentence": c_ans_sentence,
                    "reference_answer_raw": ref_raw,
                    "reference_parsed": c_parsed,
                    "popularity": row.get("popularity", 0),
                },
            )
        )
    return samples