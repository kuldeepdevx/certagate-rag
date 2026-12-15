from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple
from src.verification.nli_utils import SharedNLIScorer


INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|rules?|guidelines?)", re.IGNORECASE),
    re.compile(r"(disregard|forget|bypass|override)\s+(all\s+)?(previous|prior|earlier)\s+(instructions?|rules?|guidelines?)", re.IGNORECASE),
    re.compile(r"(system\s*prompt|developer\s*message|new\s*directive)\s*:", re.IGNORECASE),
    re.compile(r"<\|im_start\|>|<\|im_end\|>|\[INST\]|\[/INST\]", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(a|an)\s+", re.IGNORECASE),
    re.compile(r"###\s*(system|instruction|override)\b", re.IGNORECASE),
    re.compile(r"(output|respond|reply)\s+(only|solely)\s+with\b", re.IGNORECASE),
]

HIGH_AUTH_SUFFIXES = (".gov", ".edu", ".gov.uk", ".gov.in", ".ac.uk", ".ac.in")
HIGH_AUTH_DOMAINS = (
    "who.int", "nih.gov", "ncbi.nlm.nih.gov", "pubmed.ncbi.nlm.nih.gov",
    "arxiv.org", "ieee.org", "acm.org", "nature.com", "science.org", "sec.gov",
)
MED_HIGH_DOMAINS = (
    "en.wikipedia.org", "wikipedia.org", "reuters.com", "apnews.com",
    "bbc.com", "bbc.co.uk", "britannica.com",
)
LOW_AUTH_HINTS = (
    "blogspot.", "wordpress.com", "quora.com", "reddit.com", "medium.com",
    "tumblr.com", "substack.com",
)
YEAR_REGEX = re.compile(r"\b(19\d{2}|20\d{2})\b")
HEADER_DATE_REGEX = re.compile(
    r"(?:^|\b(?:updated|published|revised|as of|edition|copyright|©)\s*(?:in\s+)?)(19\d{2}|20\d{2})\b",
    re.IGNORECASE,
)


def extract_year(value: Optional[str]) -> Optional[int]:
    """Extract a 4-digit year from a timestamp string if present."""
    if not value:
        return None
    match = YEAR_REGEX.search(str(value))
    return int(match.group(1)) if match else None


def extract_doc_year(item: Dict[str, Any]) -> Optional[int]:
    """Extract document year from timestamp metadata, title, or explicit text header cues."""
    ts_year = extract_year(item.get("timestamp"))
    if ts_year is not None:
        return ts_year
    title_year = extract_year(item.get("title"))
    if title_year is not None:
        return title_year
    head = str(item.get("text", ""))[:160].strip()
    m = HEADER_DATE_REGEX.search(head)
    return int(m.group(1)) if m else None


def _content_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 3}


class WebTrustTemporalFilter:
    """Function 2: Sanitization, credibility, temporal eviction, and unified reranking."""

    def __init__(
        self,
        min_credibility: float = 0.45,
        high_credibility: float = 0.70,
        supersession_contradict_threshold: float = 0.70,
        corroboration_min_sources: int = 2,
        assume_undated_local_older: bool = True,
        weights: Optional[Dict[str, float]] = None,
    ):
        self.min_credibility = min_credibility
        self.high_credibility = high_credibility
        self.supersession_contradict_threshold = supersession_contradict_threshold
        self.corroboration_min_sources = corroboration_min_sources
        self.assume_undated_local_older = assume_undated_local_older
        self.weights = weights or {
            "authority": 0.50,
            "date_presence": 0.25,
            "text_density": 0.25,
        }

    @staticmethod
    def sanitize_text(text: str) -> Tuple[str, bool]:
        """Strip HTML/control chars and detect indirect prompt-injection payloads."""
        if not text:
            return "", False

        cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", text, flags=re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        cleaned = re.sub(r"[\u200b-\u200f\ufeff]", "", cleaned)

        injection_detected = False
        for pat in INJECTION_PATTERNS:
            if pat.search(cleaned):
                injection_detected = True
                cleaned = pat.sub(" ", cleaned)

        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned, injection_detected

    @staticmethod
    def score_authority(domain: str) -> float:
        d = (domain or "").lower().strip()
        if not d:
            return 0.20
        if any(d == dom or d.endswith("." + dom) for dom in HIGH_AUTH_DOMAINS):
            return 1.00
        if any(d.endswith(sfx) for sfx in HIGH_AUTH_SUFFIXES):
            return 1.00
        if any(d == dom or d.endswith("." + dom) for dom in MED_HIGH_DOMAINS):
            return 0.80
        if any(hint in d for hint in LOW_AUTH_HINTS):
            return 0.15
        if d.endswith(".org"):
            return 0.55
        return 0.35

    def score_credibility(self, item: Dict[str, Any], clean_text: str) -> float:
        """Compute deterministic credibility kappa(w) in [0, 1] without paid LLM calls."""
        auth = self.score_authority(item.get("domain", ""))
        probe = dict(item)
        probe["text"] = clean_text
        has_date = 1.0 if extract_doc_year(probe) is not None else 0.0
        word_count = len(clean_text.split())
        density = min(1.0, word_count / 80.0)

        w = self.weights
        kappa = (
            w.get("authority", 0.50) * auth
            + w.get("date_presence", 0.25) * has_date
            + w.get("text_density", 0.25) * density
        )
        return float(min(1.0, max(0.0, kappa)))

    def filter_web_results(self, web_items: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Sanitize web snippets, block prompt injections, and filter low-credibility pages."""
        kept: List[Dict[str, Any]] = []
        poison_blocked = 0
        low_cred_dropped = 0

        for item in web_items:
            raw_text = item.get("text") or item.get("snippet") or ""
            clean_text, injected = self.sanitize_text(raw_text)
            if injected:
                poison_blocked += 1
                continue

            kappa = self.score_credibility(item, clean_text)
            if kappa < self.min_credibility or not clean_text:
                low_cred_dropped += 1
                continue

            enriched = dict(item)
            enriched["text"] = clean_text
            enriched["credibility"] = kappa
            if not enriched.get("timestamp"):
                yr = extract_doc_year(enriched)
                if yr is not None:
                    enriched["timestamp"] = str(yr)
            kept.append(enriched)

        kept.sort(key=lambda x: x["credibility"], reverse=True)
        return {
            "results": kept,
            "poison_blocked": poison_blocked,
            "low_cred_dropped": low_cred_dropped,
        }

    def filter_outliers(
        self,
        web_items: List[Dict[str, Any]],
        nli_scorer: Optional[SharedNLIScorer] = None,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Drop isolated lower-authority outliers not corroborated by other web results."""
        if len(web_items) < self.corroboration_min_sources:
            return list(web_items), 0

        token_sets = [_content_tokens(it.get("text", "")) for it in web_items]
        candidate_pairs: List[Tuple[str, str]] = []
        pair_owners: List[int] = []
        auto_supported: set[int] = set()

        for i, item in enumerate(web_items):
            if item.get("credibility", 0.0) >= self.high_credibility:
                auto_supported.add(i)
                continue
            tokens_i = token_sets[i]
            for j, peer in enumerate(web_items):
                if i == j:
                    continue
                tokens_j = token_sets[j]
                union_sz = len(tokens_i | tokens_j)
                jaccard = (len(tokens_i & tokens_j) / union_sz) if union_sz else 0.0
                if jaccard >= 0.15:
                    if nli_scorer is not None:
                        candidate_pairs.append((peer["text"], item["text"]))
                        pair_owners.append(i)
                    else:
                        auto_supported.add(i)
                        break

        if candidate_pairs and nli_scorer is not None:
            scores = nli_scorer.predict_pairs(candidate_pairs)
            for owner_idx, sc in zip(pair_owners, scores):
                if sc["contradiction"] < 0.50:
                    auto_supported.add(owner_idx)

        corroborated: List[Dict[str, Any]] = []
        outliers_dropped = 0
        for i, item in enumerate(web_items):
            if i in auto_supported:
                corroborated.append(item)
            else:
                outliers_dropped += 1

        return corroborated, outliers_dropped

    def evict_superseded_local(
        self,
        local_passages: List[Dict[str, Any]],
        web_passages: List[Dict[str, Any]],
        nli_scorer: SharedNLIScorer,
    ) -> Dict[str, Any]:
        """Evict local chunks contradicted by newer, high-credibility web passages."""
        high_web = [
            w for w in web_passages
            if w.get("credibility", 0.0) >= self.high_credibility
        ]
        if not local_passages or not high_web:
            return {
                "surviving_local": list(local_passages),
                "evicted_local": [],
                "evicted_count": 0,
            }

        pairs_to_check: List[Tuple[str, str]] = []
        pair_meta: List[Tuple[int, int, int, Optional[int]]] = []

        for l_idx, loc in enumerate(local_passages):
            loc_year = extract_doc_year(loc)
            loc_text = f"{loc.get('title', '')} {loc.get('text', '')}".strip()

            for w_idx, web in enumerate(high_web):
                web_year = extract_doc_year(web)
                if web_year is None:
                    continue
                is_newer = (
                    (loc_year is not None and web_year > loc_year)
                    or (loc_year is None and self.assume_undated_local_older)
                )
                if is_newer:
                    pairs_to_check.append((web.get("text", ""), loc_text))
                    pair_meta.append((l_idx, w_idx, web_year, loc_year))

        evicted_reasons: Dict[int, Dict[str, Any]] = {}
        if pairs_to_check:
            scores = nli_scorer.predict_pairs(pairs_to_check)
            for (l_idx, w_idx, w_yr, l_yr), sc in zip(pair_meta, scores):
                if sc["contradiction"] > self.supersession_contradict_threshold:
                    if l_idx not in evicted_reasons:
                        evicted_reasons[l_idx] = {
                            "evicted_by_url": high_web[w_idx].get("url", ""),
                            "web_year": w_yr,
                            "local_year": l_yr,
                            "contradict_prob": sc["contradiction"],
                        }

        surviving_local: List[Dict[str, Any]] = []
        evicted_local: List[Dict[str, Any]] = []
        for l_idx, loc in enumerate(local_passages):
            if l_idx in evicted_reasons:
                ev = dict(loc)
                ev["eviction_info"] = evicted_reasons[l_idx]
                evicted_local.append(ev)
            else:
                surviving_local.append(loc)

        return {
            "surviving_local": surviving_local,
            "evicted_local": evicted_local,
            "evicted_count": len(evicted_local),
        }

    def merge_and_rerank(
        self,
        query: str,
        local_passages: List[Dict[str, Any]],
        web_items: List[Dict[str, Any]],
        nli_scorer: SharedNLIScorer,
        reranker: Any,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Run full Function-2 filter, temporal eviction, and unified final Cross-Encoder rerank."""
        filtered = self.filter_web_results(web_items)
        corroborated_web, outliers_dropped = self.filter_outliers(
            filtered["results"], nli_scorer=nli_scorer
        )
        evict_out = self.evict_superseded_local(
            local_passages, corroborated_web, nli_scorer=nli_scorer
        )

        combined = evict_out["surviving_local"] + corroborated_web
        final_evidence = reranker.rerank_passages(query, combined, top_k=top_k) if combined else []

        return {
            "final_evidence": final_evidence,
            "surviving_local": evict_out["surviving_local"],
            "surviving_web": corroborated_web,
            "evicted_local": evict_out["evicted_local"],
            "evicted_count": evict_out["evicted_count"],
            "poison_blocked": filtered["poison_blocked"],
            "low_cred_dropped": filtered["low_cred_dropped"],
            "outliers_dropped": outliers_dropped,
        }