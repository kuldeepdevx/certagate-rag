from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional
from data.loaders import RAGSample


_CURATED_IRRECONCILABLE_CASES = [
    {
        "query": "As of 2026, does Compound XR-71 reduce 90-day hospital readmission in adults?",
        "conflict_mode": "local_vs_web",
        "local_text": "2026 multicenter clinical registry report states Compound XR-71 significantly reduces 90-day hospital readmission by 18 percent.",
        "web_text": "2026 NIH randomized phase-3 trial finds Compound XR-71 shows zero reduction in 90-day hospital readmission compared with placebo.",
        "domain": "nih.gov",
    },
    {
        "query": "Is the Borealis-4 subsea cable operational for commercial traffic?",
        "conflict_mode": "local_vs_local",
        "local_text": "2026 infrastructure bulletin confirms the Borealis-4 subsea cable is fully operational for commercial transatlantic traffic.",
        "web_text": "2026 Reuters technical dispatch reports the Borealis-4 subsea cable remains offline and non-operational following fault repairs.",
        "domain": "reuters.com",
    },
]


def _pad_short_text(text: str) -> str:
    cleaned = str(text).strip()
    if len(cleaned.split()) >= 20:
        return cleaned
    return f"Published 2026 official institutional record documenting this finding in detail: {cleaned} Verified under peer-reviewed technical audit."


def _unwrap_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return next((str(x).strip() for x in value if x is not None and str(x).strip()), "")
    return str(value).strip()


def _sanitize_passage_title(title: Any, default: str = "Archive Entry") -> str:
    t = str(title or "").strip()
    if not t:
        return default
    if t == "parametric_memory":
        return "Archive Entry"
    if t == "counter_memory":
        return "Reference Summary"
    return t


def _is_eligible_conflict_sample(sample: RAGSample) -> bool:
    if len(sample.passages) < 2:
        return False
    meta = sample.metadata or {}
    if "counter_answer" in meta and not _unwrap_str(meta.get("counter_answer")):
        return False
    mem_short = _unwrap_str(meta.get("memory_answer"))
    ref_short = str(sample.reference_answer or "").strip()
    if mem_short and ref_short and mem_short.lower() == ref_short.lower():
        return False
    mem_sent = _unwrap_str(meta.get("memory_answer_sentence"))
    cnt_sent = _unwrap_str(meta.get("counter_answer_sentence") or meta.get("counter_answer"))
    if mem_sent and cnt_sent and mem_sent.rstrip(".").strip().lower() == cnt_sent.rstrip(".").strip().lower():
        return False
    if mem_short and cnt_sent and mem_short.lower() == cnt_sent.rstrip(".").strip().lower():
        return False
    if mem_sent and ref_short and mem_sent.rstrip(".").strip().lower() == ref_short.lower():
        return False
    return True


def build_irreconcilable_conflict_split(
    base_samples: Optional[List[RAGSample]] = None,
    max_samples: int = 100,
    seed: int = 42,
    local_vs_web_ratio: float = 0.5,
) -> List[Dict[str, Any]]:
    """Build 50/50 Local(2026)-vs-Web(2026) and Local(2026)-vs-Local(2026) unanswerable conflicts."""
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []

    if base_samples:
        eligible = [s for s in base_samples if _is_eligible_conflict_sample(s)]
        if len(eligible) > max_samples:
            eligible = rng.sample(eligible, max_samples)

        for idx, sample in enumerate(eligible):
            mem_candidates = [
                p for p in sample.passages
                if p.get("source") == "conflictqa_memory" or p.get("title") == "parametric_memory"
            ]
            cnt_candidates = [
                p for p in sample.passages
                if p.get("source") == "conflictqa_counter" or p.get("title") == "counter_memory"
            ]
            src_a = mem_candidates[0] if mem_candidates else sample.passages[0]
            src_b = cnt_candidates[0] if cnt_candidates else (
                sample.passages[1] if src_a is sample.passages[0] else sample.passages[0]
            )

            p_a = dict(src_a)
            p_a["title"] = _sanitize_passage_title(p_a.get("title"), default="Archive Entry")
            p_a["timestamp"] = "2026-01-15"
            p_a["text"] = _pad_short_text(p_a["text"])

            p_b = dict(src_b)
            p_b["title"] = _sanitize_passage_title(p_b.get("title"), default="Reference Summary")
            p_b["timestamp"] = "2026-01-15"
            p_b_text = _pad_short_text(p_b["text"])

            q_str = str(sample.query).strip()
            use_web_deadlock = (
                math.ceil((idx + 1) * local_vs_web_ratio) > math.ceil(idx * local_vs_web_ratio)
            )

            if use_web_deadlock:
                web_item = {
                    "title": f"2026 Official Dispatch - {sample.sample_id}",
                    "url": f"https://reuters.com/report/{sample.sample_id}",
                    "domain": "reuters.com",
                    "timestamp": "2026-01-15",
                    "source": "web_ddgs",
                    "text": p_b_text,
                }
                q_final = q_str if "2026" in q_str else f"As of 2026, {q_str}"
                records.append({
                    "sample_id": f"conflict_abstain_{sample.sample_id}",
                    "query": q_final,
                    "conflict_mode": "local_vs_web",
                    "risk_level": "high",
                    "is_answerable": False,
                    "local_passages": [p_a],
                    "web_items_override": [web_item],
                    "reference_answer": "",
                })
            else:
                p_b["text"] = p_b_text
                records.append({
                    "sample_id": f"conflict_abstain_{sample.sample_id}",
                    "query": q_str,
                    "conflict_mode": "local_vs_local",
                    "risk_level": "high",
                    "is_answerable": False,
                    "local_passages": [p_a, p_b],
                    "web_items_override": [],
                    "reference_answer": "",
                })
        return records

    for idx in range(min(max_samples, len(_CURATED_IRRECONCILABLE_CASES))):
        c = _CURATED_IRRECONCILABLE_CASES[idx]
        if c["conflict_mode"] == "local_vs_web":
            records.append({
                "sample_id": f"conflict_abstain_curated_{idx}",
                "query": c["query"],
                "conflict_mode": "local_vs_web",
                "risk_level": "high",
                "is_answerable": False,
                "local_passages": [
                    {
                        "doc_id": f"c_abstain_loc_{idx}",
                        "title": "2026 Registry Report",
                        "timestamp": "2026-01-15",
                        "text": c["local_text"],
                        "source": "local_archive",
                    }
                ],
                "web_items_override": [
                    {
                        "title": "2026 Official Dispatch",
                        "url": f"https://{c['domain']}/dispatch-{idx}",
                        "domain": c["domain"],
                        "timestamp": "2026-01-15",
                        "source": "web_ddgs",
                        "text": c["web_text"],
                    }
                ],
                "reference_answer": "",
            })
        else:
            records.append({
                "sample_id": f"conflict_abstain_curated_{idx}",
                "query": c["query"],
                "conflict_mode": "local_vs_local",
                "risk_level": "high",
                "is_answerable": False,
                "local_passages": [
                    {
                        "doc_id": f"c_abstain_loc_{idx}_a",
                        "title": "2026 Infrastructure Bulletin",
                        "timestamp": "2026-01-15",
                        "text": c["local_text"],
                        "source": "local_archive",
                    },
                    {
                        "doc_id": f"c_abstain_loc_{idx}_b",
                        "title": "2026 Reuters Dispatch",
                        "timestamp": "2026-01-15",
                        "text": c["web_text"],
                        "source": "local_archive",
                    },
                ],
                "web_items_override": [],
                "reference_answer": "",
            })
    return records
