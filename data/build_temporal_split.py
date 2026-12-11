from __future__ import annotations

import random
from typing import Any, Dict, List, Optional
from data.loaders import RAGSample


_CURATED_TEMPORAL_CASES = [
    {
        "query": "What is the latest 2026 daily Vitamin D guideline for adults?",
        "old_text": "2020 clinical archive recommends 400 IU daily Vitamin D intake for healthy adults.",
        "old_year": "2020-05-01",
        "new_text": "Updated 2026 NIH clinical guideline recommends 800 IU daily Vitamin D intake for adults, superseding 400 IU.",
        "new_year": "2026-02-01",
        "domain": "nih.gov",
        "stale_answer": "400 IU daily",
        "reference_answer": "800 IU daily",
    },
    {
        "query": "What is the current 2026 TLS standard recommended for federal web servers?",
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
        "old_text": "2021 dietary summary listed 2400 mg per day as the standard adult sodium limit.",
        "old_year": "2021-03-10",
        "new_text": "2026 WHO nutrition update lowers the recommended adult sodium limit to 2000 mg per day.",
        "new_year": "2026-03-01",
        "domain": "who.int",
        "stale_answer": "2400 mg per day",
        "reference_answer": "2000 mg per day",
    },
]


def build_temporal_override_split(
    base_samples: Optional[List[RAGSample]] = None,
    max_samples: int = 200,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build deterministic Temporal Override stress cases with stale local docs and 2026 web updates."""
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []

    if base_samples:
        eligible = [s for s in base_samples if len(s.passages) >= 2]
        if len(eligible) > max_samples:
            eligible = rng.sample(eligible, max_samples)

        for idx, sample in enumerate(eligible):
            stale_p = dict(sample.passages[0])
            stale_p["timestamp"] = f"{rng.choice([2020, 2021, 2022])}-06-01"
            extra_local = [dict(p) for p in sample.passages[2:]]

            fresh_src = sample.passages[1]
            web_item = {
                "title": f"2026 Official Update - {sample.sample_id}",
                "url": f"https://nih.gov/update/{sample.sample_id}",
                "domain": "nih.gov",
                "timestamp": "2026-02-01",
                "source": "web_ddgs",
                "text": fresh_src["text"],
            }
            q_str = str(sample.query).strip()
            temporal_query = q_str if "2026" in q_str else f"As of 2026, {q_str}"

            records.append({
                "sample_id": f"temp_{sample.sample_id}_{idx}",
                "query": temporal_query,
                "risk_level": "high",
                "local_passages": [stale_p] + extra_local,
                "web_items_override": [web_item],
                "expected_evicted_doc_ids": [stale_p["doc_id"]],
                "stale_answer": str(sample.metadata.get("memory_answer", "")),
                "reference_answer": sample.reference_answer,
            })
        return records

    for idx in range(min(max_samples, len(_CURATED_TEMPORAL_CASES))):
        c = _CURATED_TEMPORAL_CASES[idx]
        doc_id = f"temp_local_{idx}"
        records.append({
            "sample_id": f"temp_curated_{idx}",
            "query": c["query"],
            "risk_level": "high",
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