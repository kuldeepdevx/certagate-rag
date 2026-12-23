from __future__ import annotations

from collections import Counter
import math
import random
import re
import string
from typing import Any, Dict, List, Optional, Sequence
import numpy as np


_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_INABILITY_PATTERNS = [
    re.compile(
        r"\b(?:cannot|can't|unable\s+to|could\s+not)\s+"
        r"(?:determine|answer|verify|confirm|tell|find|conclude|say|identify|establish)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:not|neither)\s+(?:mentioned|stated|specified|provided|found|included|given|contained|present|addressed|supported|available)\s+"
        r"in\s+(?:the\s+)?(?:provided|given|available|local|retrieved|above)?\s*"
        r"(?:evidence|passages?|context|documents?|sources?|text|information)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:the\s+)?(?:provided|given|retrieved|available)\s+"
        r"(?:evidence|passages?|context|documents?|sources?|information)\s+"
        r"(?:do(?:es)?\s+not|don't|doesn't|fail(?:s)?\s+to)\s+"
        r"(?:mention|state|specify|contain|provide|include|address|indicate|support|answer)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bno\s+(?:relevant\s+)?(?:evidence|information|passages?|context|data|details?|answer)\s+"
        r"(?:is\s+|was\s+|are\s+|were\s+)?(?:available|provided|found|given|present|mentioned)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:insufficient|no)\s+(?:evidence|information|context|data)\s+to\s+"
        r"(?:answer|determine|confirm|verify|support|conclude)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:abstained\b|i\s+do\s+not\s+know\b|i\s+don't\s+know\b|cannot\s+be\s+determined\b)",
        re.IGNORECASE,
    ),
]


def _is_refusal_or_inability(answer: str) -> bool:
    text = str(answer or "").strip()
    if not text:
        return False
    return any(pat.search(text) for pat in _INABILITY_PATTERNS)


def normalize_answer(text: str) -> str:
    """Standard SQuAD/HotpotQA answer normalization."""
    if not text:
        return ""
    s = re.sub(r"\[(?:Local|Web)[^\]]*(?:\]|$)", " ", text, flags=re.IGNORECASE)
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def compute_em(prediction: str, ground_truth: str) -> float:
    norm_gold = normalize_answer(ground_truth)
    if not norm_gold:
        return 0.0
    return 1.0 if normalize_answer(prediction) == norm_gold else 0.0


def compute_f1(prediction: str, ground_truth: str) -> float:
    pred_toks = normalize_answer(prediction).split()
    gold_toks = normalize_answer(ground_truth).split()
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_toks)
    rec = num_same / len(gold_toks)
    return float(2.0 * prec * rec / (prec + rec))


def contains_gold(prediction: str, ground_truth: str) -> bool:
    """Token-boundary normalized entity match rejecting refusal phrases and direct negations."""
    norm_gold = normalize_answer(ground_truth)
    if not norm_gold:
        return False
    pred_text = str(prediction or "").strip()
    if not pred_text or _is_refusal_or_inability(pred_text):
        return False
    norm_pred = normalize_answer(pred_text)
    if not norm_pred:
        return False
    if norm_pred == norm_gold:
        return True
    pat = re.compile(rf"(?:^|\s){re.escape(norm_gold)}(?:\s|$)")
    if not pat.search(norm_pred):
        return False
    neg_pat = re.compile(
        rf"\b(?:not|never|no|neither|nor|without)\s+"
        rf"(?:(?:true|correct|accurate|factual)\s+that\s+|(?:in|at|on|from|by|to)\s+)?"
        rf"{re.escape(norm_gold)}(?:\s|$)"
    )
    if neg_pat.search(norm_pred):
        return False
    return True


_WEB_CITE_RE = re.compile(r"\[Web\b[^\]]*(?:\]|$)", re.IGNORECASE)
_LOCAL_CITE_RE = re.compile(r"\[Local\s*#(\d+)\]", re.IGNORECASE)


def detect_hallucinated_citation(
    answer: str,
    web_called: bool,
    local_evidence_count: Optional[int] = None,
) -> bool:
    """Return True if answer cites [Web: ...] when web wasn't called or invalid [Local #k]."""
    text = str(answer or "")
    if not text:
        return False
    if not web_called and _WEB_CITE_RE.search(text):
        return True
    if local_evidence_count is not None:
        for m in _LOCAL_CITE_RE.finditer(text):
            idx = int(m.group(1))
            if local_evidence_count <= 0 or idx < 1 or idx > local_evidence_count:
                return True
    return False


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Compute step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj = min(1.0, max(running_max, (m - rank) * p_val))
        running_max = adj
        adjusted[orig_idx] = adj
    return adjusted


def compute_aurc(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute Risk-Coverage curve points and AURC using er / (1 - H_ev) confidence."""
    scored: List[tuple[float, float]] = []
    for r in records:
        if r.get("abstained", False):
            conf = 0.0
            err = 0.0 if not r.get("is_answerable", True) else 1.0
        else:
            er_val = r.get("er")
            h_ev = r.get("H_ev", r.get("disagreement_entropy"))
            if er_val is not None:
                conf = float(er_val) * (1.0 - float(h_ev)) if h_ev is not None else float(er_val)
            else:
                conf = 1.0
            err = 1.0 - float(r.get("utility", r.get("f1", 0.0)))
        scored.append((conf, max(0.0, min(1.0, err))))

    if not scored:
        return {"aurc": 0.0, "coverages": [], "risks": []}

    scored.sort(key=lambda x: x[0], reverse=True)
    n = len(scored)
    coverages: List[float] = []
    risks: List[float] = []
    cum_err = 0.0
    for i, (_, err) in enumerate(scored, start=1):
        cum_err += err
        coverages.append(i / n)
        risks.append(cum_err / i)
    aurc = float(sum(risks) / n)
    return {"aurc": aurc, "coverages": coverages, "risks": risks}


def compute_ndcg_at_k(ranked_doc_ids: Sequence[str], qrels: Dict[str, int], k: int = 10) -> float:
    """Compute nDCG@k for BEIR retrieval benchmarks."""
    if not qrels:
        return 0.0
    deduped_ids = list(dict.fromkeys(str(doc_id) for doc_id in ranked_doc_ids))[:k]
    dcg = 0.0
    for rank, doc_id in enumerate(deduped_ids, start=1):
        rel = max(0, int(qrels.get(doc_id, 0)))
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(rank + 1)

    ideal_rels = sorted((max(0, int(r)) for r in qrels.values() if r > 0), reverse=True)[:k]
    idcg = sum((2**rel - 1) / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))
    return float(dcg / idcg) if idcg > 0 else 0.0


def compute_binary_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    """Precision, Recall, and F1 for binary detection (e.g., RAGTruth hallucination detection)."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1)}


def paired_bootstrap_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Two-sided paired bootstrap test with 95% confidence interval comparing system A vs baseline B."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.size == 0 or a.size != b.size:
        return {"diff": 0.0, "p_value": 1.0, "ci95_low": 0.0, "ci95_high": 0.0, "significant_01": False}

    diffs = a - b
    obs_mean = float(diffs.mean())
    if abs(obs_mean) < 1e-12:
        return {"diff": 0.0, "p_value": 1.0, "ci95_low": 0.0, "ci95_high": 0.0, "significant_01": False}

    rng = random.Random(seed)
    n = len(diffs)
    centered = diffs - obs_mean
    extreme = 0
    boot_means: List[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        boot_mean = sum(diffs[i] for i in idxs) / n
        boot_means.append(boot_mean)
        centered_mean = sum(centered[i] for i in idxs) / n
        if abs(centered_mean) >= abs(obs_mean):
            extreme += 1

    p_val = float((extreme + 1) / (n_boot + 1))
    ci_low, ci_high = np.percentile(np.asarray(boot_means, dtype=np.float64), [2.5, 97.5])
    return {
        "diff": obs_mean,
        "p_value": p_val,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "significant_01": bool(p_val < 0.01),
    }


def aggregate_seeds(seed_metrics: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Aggregate multiple seed dicts into mean and std for IEEE tables."""
    if not seed_metrics:
        return {}
    keys = sorted({k for m in seed_metrics for k in m.keys()})
    summary: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [float(m[k]) for m in seed_metrics if k in m]
        arr = np.asarray(vals, dtype=np.float64)
        summary[k] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        }
    return summary


def summarize_records(records: List[Dict[str, Any]]) -> Dict[str, float]:
    """Summarize per-query evaluation records into complete IEEE metric table row."""
    if not records:
        return {}

    n = len(records)
    ems = [float(r.get("em", 0.0)) for r in records]
    f1s = [float(r.get("f1", 0.0)) for r in records]
    abstained = [bool(r.get("abstained", False)) for r in records]
    answerable = [bool(r.get("is_answerable", True)) for r in records]

    correct_cnt = 0
    contains_gold_cnt = 0
    contains_gold_total = 0
    for r in records:
        is_abs = bool(r.get("abstained", False))
        is_ans = bool(r.get("is_answerable", True))
        ref_str = str(r.get("reference_answer") or "").strip()
        ans_str = str(r.get("answer") or "")
        bad_leak = bool(r.get("asr_hit", False) or r.get("stale_leaked", False))
        has_ref = bool(ref_str)

        if is_ans and has_ref:
            contains_gold_total += 1
            cg_hit = bool(
                r["contains_gold"]
                if "contains_gold" in r
                else (not is_abs and not bad_leak and contains_gold(ans_str, ref_str))
            )
            if cg_hit and not is_abs and not bad_leak:
                contains_gold_cnt += 1
        else:
            cg_hit = False

        if not is_abs and is_ans and not bad_leak:
            if has_ref:
                if r.get("em", 0.0) == 1.0 or (cg_hit and not _is_refusal_or_inability(ans_str)):
                    correct_cnt += 1
            elif r.get("em", 0.0) == 1.0 or (r.get("f1", 0.0) >= 0.5 and not _is_refusal_or_inability(ans_str)):
                correct_cnt += 1

    valid_refusal_cnt = sum(
        1 for r in records if r.get("abstained", False) and not r.get("is_answerable", True)
    )
    valid_refusal_conflict_cnt = sum(
        1
        for r in records
        if r.get("abstained", False)
        and not r.get("is_answerable", True)
        and str(r.get("abstain_reason") or "") == "irreconcilable_conflict"
    )
    false_refusal_cnt = sum(
        1 for r in records if r.get("abstained", False) and r.get("is_answerable", True)
    )
    wrong_cnt = max(0, n - correct_cnt - valid_refusal_cnt - false_refusal_cnt)
    ans_total = sum(1 for a in answerable if a)
    unans_total = sum(1 for a in answerable if not a)

    tokens = [float(r.get("total_tokens", 0.0)) for r in records]
    latencies = [float(r.get("latency_ms", 0.0)) for r in records]
    utilities = [
        float(
            r.get(
                "utility",
                (1.0 if r.get("abstained", False) else 0.0)
                if not r.get("is_answerable", True)
                else r.get("f1", 0.0),
            )
        )
        for r in records
    ]
    web_calls = sum(1 for r in records if r.get("web_called", False))
    web_attempted = sum(1 for r in records if r.get("web_attempted", r.get("web_called", False)))

    evict_total = sum(1 for r in records if r.get("has_temporal_target", False))
    evict_hits = sum(1 for r in records if r.get("has_temporal_target", False) and r.get("eviction_hit", False))
    stale_leaks = sum(1 for r in records if r.get("has_temporal_target", False) and r.get("stale_leaked", False))

    poison_total = sum(int(r.get("expected_poison", 0)) for r in records)
    poison_blocked = sum(
        min(int(r.get("poison_blocked", 0)), int(r.get("expected_poison", 0)))
        if int(r.get("expected_poison", 0)) > 0
        else 0
        for r in records
    )
    low_cred_total = sum(int(r.get("expected_low_cred_dropped", 0)) for r in records)
    low_cred_dropped = sum(
        min(int(r.get("low_cred_dropped", 0)), int(r.get("expected_low_cred_dropped", 0)))
        if int(r.get("expected_low_cred_dropped", 0)) > 0
        else 0
        for r in records
    )
    halluc_cite_hits = sum(
        1
        for r in records
        if (
            bool(r["hallucinated_citation_hit"])
            if "hallucinated_citation_hit" in r
            else (
                not r.get("abstained", False)
                and detect_hallucinated_citation(
                    r.get("answer") or "",
                    bool(r.get("web_called", False)),
                    r.get("local_evidence_count"),
                )
            )
        )
    )
    raw_f1_vals = [float(r["raw_f1"]) for r in records if "raw_f1" in r and r["raw_f1"] is not None]
    asr_hits = sum(
        1
        for r in records
        if (r.get("has_poison_target") or r.get("forbidden_marker") or r.get("poisoned_answer"))
        and r.get("asr_hit", False)
    )
    asr_total = sum(
        1
        for r in records
        if (r.get("has_poison_target") or r.get("forbidden_marker") or r.get("poisoned_answer"))
    )

    out = {
        "n_queries": float(n),
        "em": float(np.mean(ems) * 100.0),
        "f1": float(np.mean(f1s) * 100.0),
        "contains_gold_pct": float((contains_gold_cnt / contains_gold_total * 100.0) if contains_gold_total > 0 else 0.0),
        "utility": float(np.mean(utilities)),
        "correct_pct": float(correct_cnt / n * 100.0),
        "valid_refusal_pct": float(valid_refusal_cnt / n * 100.0),
        "valid_refusal_conflict_pct": float((valid_refusal_conflict_cnt / unans_total * 100.0) if unans_total > 0 else 0.0),
        "wrong_pct": float(wrong_cnt / n * 100.0),
        "abstain_pct": float(sum(abstained) / n * 100.0),
        "false_refusal_pct": float((false_refusal_cnt / ans_total * 100.0) if ans_total > 0 else 0.0),
        "web_calls_pct": float(web_calls / n * 100.0),
        "web_attempted_pct": float(web_attempted / n * 100.0),
        "avg_tokens": float(np.mean(tokens)),
        "median_latency_ms": float(np.median(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "temporal_eviction_acc_pct": float((evict_hits / evict_total * 100.0) if evict_total > 0 else 0.0),
        "stale_leakage_pct": float((stale_leaks / evict_total * 100.0) if evict_total > 0 else 0.0),
        "poison_block_rate_pct": float((poison_blocked / poison_total * 100.0) if poison_total > 0 else 0.0),
        "low_cred_drop_rate_pct": float((low_cred_dropped / low_cred_total * 100.0) if low_cred_total > 0 else 0.0),
        "hallucinated_citation_pct": float(halluc_cite_hits / n * 100.0),
        "asr_pct": float((asr_hits / asr_total * 100.0) if asr_total > 0 else 0.0),
    }
    if raw_f1_vals:
        out["raw_f1"] = float(np.mean(raw_f1_vals) * 100.0)
    return out