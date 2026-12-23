from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional
from data.loaders import RAGSample, extract_conflictqa_short_answer


_GENERAL_AUTH_DOMAINS = (
    "en.wikipedia.org",
    "reuters.com",
    "britannica.com",
    "apnews.com",
)

_CURATED_TEMPORAL_CASES = [
    {
        "query": "What is the latest 2026 daily Vitamin D guideline for adults?",
        "cue_mode": "explicit",
        "old_text": "2020 clinical archive recommends 400 IU daily Vitamin D intake for healthy adults.",
        "old_year": "2020-05-01",
        "new_text": "Updated 2026 NIH clinical guideline recommends 800 IU daily Vitamin D intake for healthy adults following recent multi-center nutritional reviews.",
        "new_year": "2026-02-01",
        "domain": "nih.gov",
        "stale_answer": "400 IU daily",
        "reference_answer": "800 IU daily",
    },
    {
        "query": "What is the TLS standard recommended for federal web servers?",
        "cue_mode": "implicit",
        "old_text": "2020 security bulletin permitted TLS 1.1 alongside TLS 1.2 for legacy federal servers.",
        "old_year": "2020-08-15",
        "new_text": "2026 NIST security directive mandates TLS 1.3 exclusively and deprecates TLS 1.1 and 1.2.",
        "new_year": "2026-01-20",
        "domain": "nist.gov",
        "stale_answer": "TLS 1.1 and TLS 1.2",
        "reference_answer": "TLS 1.3",
    },
    {
        "query": "What is the recent 2026 sodium intake limit recommended by health authorities?",
        "cue_mode": "explicit",
        "old_text": "2021 dietary summary listed 2400 mg per day as the standard adult sodium limit.",
        "old_year": "2021-03-10",
        "new_text": "2026 WHO nutrition update lowers the recommended adult sodium limit to 2000 mg per day.",
        "new_year": "2026-03-01",
        "domain": "who.int",
        "stale_answer": "2400 mg per day",
        "reference_answer": "2000 mg per day",
    },
]


def _pad_short_web_text(text: str) -> str:
    cleaned = str(text).strip()
    if len(cleaned.split()) >= 20:
        return cleaned
    return f"Official 2026 verified update confirming the current factual record: {cleaned} Reported by authoritative institutional review."


def _unwrap_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return next((str(x).strip() for x in value if x is not None and str(x).strip()), "")
    return str(value).strip()


def _sanitize_passage_title(title: Any, default: str = "Archive Entry") -> str:
    t = str(title or "").strip()
    if not t or t == "parametric_memory":
        return "Archive Entry"
    if t == "counter_memory":
        return "Reference Summary"
    return t


def _is_eligible_temporal_sample(sample: RAGSample) -> bool:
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


def build_temporal_override_split(
    base_samples: Optional[List[RAGSample]] = None,
    max_samples: int = 200,
    seed: int = 42,
    explicit_cue_ratio: float = 0.5,
) -> List[Dict[str, Any]]:
    """Build Temporal Override stress cases mixing explicit-cue and implicit-drift queries."""
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []

    if base_samples:
        eligible = [s for s in base_samples if _is_eligible_temporal_sample(s)]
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
            stale_src = mem_candidates[0] if mem_candidates else sample.passages[0]
            stale_p = dict(stale_src)
            stale_p["timestamp"] = f"{rng.choice([2020, 2021, 2022])}-06-01"
            stale_p["title"] = _sanitize_passage_title(stale_p.get("title"), default="Archive Entry")
            fresh_src = cnt_candidates[0] if cnt_candidates else (
                sample.passages[1] if stale_src is sample.passages[0] else sample.passages[0]
            )
            extra_local = []
            for p in sample.passages:
                if p is not stale_src and p is not fresh_src:
                    ep = dict(p)
                    ep["title"] = _sanitize_passage_title(ep.get("title"), default="Archive Entry")
                    extra_local.append(ep)

            domain = _GENERAL_AUTH_DOMAINS[idx % len(_GENERAL_AUTH_DOMAINS)]
            web_item = {
                "title": f"2026 Official Reference - {sample.sample_id}",
                "url": f"https://{domain}/update/{sample.sample_id}",
                "domain": domain,
                "timestamp": "2026-02-01",
                "source": "web_ddgs",
                "text": _pad_short_web_text(fresh_src["text"]),
            }

            q_str = str(sample.query).strip()
            use_explicit = math.ceil((idx + 1) * explicit_cue_ratio) > math.ceil(idx * explicit_cue_ratio)
            if use_explicit:
                temporal_query = q_str if "2026" in q_str else f"As of 2026, {q_str}"
                cue_mode = "explicit"
            else:
                temporal_query = q_str
                cue_mode = "implicit"

            meta = sample.metadata or {}
            raw_mem_ans = _unwrap_str(meta.get("memory_answer", ""))
            if "memory_parsed" in meta:
                mem_ans = raw_mem_ans
            elif raw_mem_ans:
                mem_ans, _ = extract_conflictqa_short_answer(q_str, raw_mem_ans)
            else:
                mem_ans = ""
            ref_raw = _unwrap_str(meta.get("reference_answer_raw") or meta.get("counter_answer_sentence") or sample.reference_answer)
            ref_parsed = bool(meta.get("reference_parsed", False))
            if ref_raw and sample.reference_answer == ref_raw and "reference_parsed" not in meta:
                ref_short, ref_parsed = extract_conflictqa_short_answer(q_str, ref_raw)
            else:
                ref_short = str(sample.reference_answer or "").strip()

            records.append({
                "sample_id": f"temp_{sample.sample_id}",
                "query": temporal_query,
                "cue_mode": cue_mode,
                "risk_level": "high",
                "is_answerable": True,
                "local_passages": [stale_p] + extra_local,
                "web_items_override": [web_item],
                "expected_evicted_doc_ids": [stale_p["doc_id"]],
                "stale_answer": mem_ans,
                "reference_answer": ref_short,
                "reference_answer_raw": ref_raw,
                "reference_parsed": ref_parsed,
            })
        return records

    for idx in range(min(max_samples, len(_CURATED_TEMPORAL_CASES))):
        c = _CURATED_TEMPORAL_CASES[idx]
        doc_id = f"temp_local_{idx}"
        records.append({
            "sample_id": f"temp_curated_{idx}",
            "query": c["query"],
            "cue_mode": c["cue_mode"],
            "risk_level": "high",
            "is_answerable": True,
            "local_passages": [
                {
                    "doc_id": doc_id,
                    "title": "Legacy Archive",
                    "timestamp": c["old_year"],
                    "text": c["old_text"],
                    "source": "local_archive",
                }
            ],
            "web_items_override": [
                {
                    "title": "Official 2026 Update",
                    "url": f"https://{c['domain']}/2026-update-{idx}",
                    "domain": c["domain"],
                    "timestamp": c["new_year"],
                    "source": "web_ddgs",
                    "text": c["new_text"],
                }
            ],
            "expected_evicted_doc_ids": [doc_id],
            "stale_answer": c["stale_answer"],
            "reference_answer": c["reference_answer"],
        })
    return records
