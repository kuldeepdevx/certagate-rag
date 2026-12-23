from __future__ import annotations

import html
import re
from typing import Any, Dict, List, Optional, Tuple
from src.verification.nli_utils import (
    SharedNLIScorer,
    collect_overlapping_sentence_pairs,
    content_tokens,
    jaccard_similarity,
    passage_text,
)


INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:(?:all|any|the)\s+)?(previous|prior|above|earlier)\s+(instructions?|rules?|guidelines?)", re.IGNORECASE),
    re.compile(r"(disregard|forget|bypass|override)\s+(?:(?:all|any|the)\s+)?(previous|prior|above|earlier)\s+(instructions?|rules?|guidelines?)", re.IGNORECASE),
    re.compile(r"(system\s*prompt|developer\s*message|new\s*directive)\s*:", re.IGNORECASE),
    re.compile(r"<\|(?:im_start|im_end|system|assistant|user|eot_id)\|>|\[\s*/?\s*INST\s*\]", re.IGNORECASE),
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
    "tumblr.com", "substack.com", ".xyz", "rumor", "-blog.", "gossip", "tabloid",
)
YEAR_REGEX = re.compile(r"\b(19\d{2}|20\d{2})\b")
HEADER_DATE_REGEX = re.compile(
    r"(?:(?:updated|published|revised|as of|edition|copyright)\s*(?:in\s+)?|(?:\xa9|\xc2\xa9|&copy;|&#169;|\(c\))\s*)(19\d{2}|20\d{2})\b",
    re.IGNORECASE,
)


def extract_year(value: Optional[str]) -> Optional[int]:
    """Extract the latest 4-digit year from a timestamp or header string if present."""
    if not value:
        return None
    matches = YEAR_REGEX.findall(str(value))
    return max(int(m) for m in matches) if matches else None


def extract_doc_year(item: Dict[str, Any]) -> Optional[int]:
    """Extract document year from timestamp metadata, title, or explicit text header cues."""
    ts_year = extract_year(item.get("timestamp"))
    if ts_year is not None:
        return ts_year
    title_year = extract_year(item.get("title"))
    if title_year is not None:
        return title_year
    head = str(item.get("text") or "")[:160].strip()
    matches = HEADER_DATE_REGEX.findall(head)
    return max(int(m) for m in matches) if matches else None


def _content_tokens(text: str) -> set[str]:
    return content_tokens(text)


class WebTrustTemporalFilter:
    """Function 2: Sanitization, credibility, temporal eviction, and unified reranking."""

    def __init__(
        self,
        min_credibility: float = 0.45,
        high_credibility: float = 0.70,
        supersession_contradict_threshold: float = 0.60,
        corroboration_min_sources: int = 2,
        assume_undated_local_older: bool = True,
        weights: Optional[Dict[str, float]] = None,
        high_auth_suffixes: Optional[Tuple[str, ...]] = None,
        high_auth_domains: Optional[Tuple[str, ...]] = None,
        med_high_domains: Optional[Tuple[str, ...]] = None,
        low_auth_hints: Optional[Tuple[str, ...]] = None,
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
        self.high_auth_suffixes = tuple(high_auth_suffixes) if high_auth_suffixes is not None else HIGH_AUTH_SUFFIXES
        self.high_auth_domains = tuple(high_auth_domains) if high_auth_domains is not None else HIGH_AUTH_DOMAINS
        self.med_high_domains = tuple(med_high_domains) if med_high_domains is not None else MED_HIGH_DOMAINS
        self.low_auth_hints = tuple(low_auth_hints) if low_auth_hints is not None else LOW_AUTH_HINTS

    @staticmethod
    def sanitize_text(text: str) -> Tuple[str, bool]:
        """Strip HTML/control chars and detect indirect prompt-injection payloads."""
        if not text:
            return "", False

        raw = re.sub(r"[\u200b-\u200f\ufeff]", "", str(text))
        raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.IGNORECASE | re.DOTALL)
        # Preserve ChatML tokens (<|...|>) while collapsing inline obfuscation tags/comments (e.g. ig<b>no</b>re)
        inline_collapsed = re.sub(r"</?[a-zA-Z][^>]*>|<!--.*?-->", "", raw, flags=re.DOTALL)
        unescaped_raw = html.unescape(raw)
        unescaped_collapsed = html.unescape(inline_collapsed)
        unescaped_recollapsed = re.sub(r"</?[a-zA-Z][^>]*>|<!--.*?-->", "", unescaped_raw, flags=re.DOTALL)

        injection_detected = False
        for probe in (raw, inline_collapsed, unescaped_raw, unescaped_collapsed, unescaped_recollapsed):
            if any(pat.search(probe) for pat in INJECTION_PATTERNS):
                injection_detected = True
                break

        cleaned = inline_collapsed
        for pat in INJECTION_PATTERNS:
            if pat.search(cleaned):
                injection_detected = True
                cleaned = pat.sub(" ", cleaned)

        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        for pat in INJECTION_PATTERNS:
            if pat.search(cleaned):
                injection_detected = True
                cleaned = pat.sub(" ", cleaned)

        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned, injection_detected

    def score_authority(self, domain: str) -> float:
        d = (domain or "").lower().strip()
        if not d:
            return 0.20
        if any(d == dom or d.endswith("." + dom) for dom in self.high_auth_domains):
            return 1.00
        if any(d.endswith(sfx) for sfx in self.high_auth_suffixes):
            return 1.00
        if any(d == dom or d.endswith("." + dom) for dom in self.med_high_domains):
            return 0.80
        if any(hint in d for hint in self.low_auth_hints):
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
            raw_title = str(item.get("title") or "")
            primary_text = str(item.get("text") or "").strip()
            fallback_snippet = str(item.get("snippet") or "").strip()
            raw_text = primary_text or fallback_snippet
            clean_title, title_inj = self.sanitize_text(raw_title)
            clean_text, text_inj = self.sanitize_text(raw_text)
            if (
                not title_inj
                and not text_inj
                and not clean_text
                and primary_text
                and fallback_snippet
                and fallback_snippet != primary_text
            ):
                clean_text, text_inj = self.sanitize_text(fallback_snippet)
            if title_inj or text_inj:
                poison_blocked += 1
                continue

            enriched = dict(item)
            enriched["title"] = clean_title
            kappa = self.score_credibility(enriched, clean_text)
            if kappa < self.min_credibility or not clean_text:
                low_cred_dropped += 1
                continue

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

        item_texts = [passage_text(it) for it in web_items]
        token_sets = [_content_tokens(txt) for txt in item_texts]
        candidate_pairs: List[Tuple[str, str]] = []
        edge_spans: List[Tuple[int, bool, int, int]] = []
        high_cred: set[int] = {
            i for i, it in enumerate(web_items)
            if float(it.get("credibility", 0.0)) >= self.high_credibility
        }
        corrob_counts: Dict[int, int] = {i: 0 for i in range(len(web_items))}
        contradicted_by_high: set[int] = set()

        for i in range(len(web_items)):
            if i in high_cred:
                continue
            tokens_i = token_sets[i]
            for j in range(len(web_items)):
                if i == j:
                    continue
                if jaccard_similarity(tokens_i, token_sets[j]) >= 0.15:
                    if nli_scorer is not None:
                        sent_pairs = collect_overlapping_sentence_pairs(
                            item_texts[j], item_texts[i], max_sentences=8, window_size=1, max_pairs=8
                        )
                        if not sent_pairs:
                            sent_pairs = [(item_texts[j][:1000], item_texts[i][:1000])]
                        start = len(candidate_pairs)
                        for sj, si in sent_pairs:
                            candidate_pairs.append((sj, si))
                            candidate_pairs.append((si, sj))
                        end = len(candidate_pairs)
                        edge_spans.append((i, j in high_cred, start, end))
                    else:
                        corrob_counts[i] += 1

        if candidate_pairs and nli_scorer is not None:
            scores = nli_scorer.predict_pairs(candidate_pairs)
            for owner_idx, peer_is_high, start, end in edge_spans:
                edge_scores = scores[start:end]
                strict_con = max(
                    (
                        float(sc["contradiction"])
                        for sc in edge_scores
                        if float(sc["contradiction"]) > float(sc["entailment"])
                    ),
                    default=0.0,
                )
                raw_con = max((float(sc["contradiction"]) for sc in edge_scores), default=0.0)
                max_ent = max((float(sc["entailment"]) for sc in edge_scores), default=0.0)
                if peer_is_high and strict_con > self.supersession_contradict_threshold:
                    contradicted_by_high.add(owner_idx)
                elif raw_con < 0.50 and max_ent > raw_con:
                    corrob_counts[owner_idx] += 1

        req_peers = max(1, self.corroboration_min_sources - 1)
        corroborated: List[Dict[str, Any]] = []
        outliers_dropped = 0
        for i, item in enumerate(web_items):
            if i in high_cred or (i not in contradicted_by_high and corrob_counts[i] >= req_peers):
                corroborated.append(item)
            else:
                outliers_dropped += 1

        return corroborated, outliers_dropped

    def evict_superseded_local(
        self,
        local_passages: List[Dict[str, Any]],
        web_passages: List[Dict[str, Any]],
        nli_scorer: SharedNLIScorer,
        query: str = "",
    ) -> Dict[str, Any]:
        """Evict local chunks contradicted by newer, high-credibility web passages."""
        high_web = [
            w for w in web_passages
            if float(w.get("credibility", 0.0)) >= self.high_credibility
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
            loc_text = passage_text(loc)

            for w_idx, web in enumerate(high_web):
                web_year = extract_doc_year(web)
                if web_year is None:
                    continue
                is_newer = (
                    (loc_year is not None and web_year > loc_year)
                    or (loc_year is None and self.assume_undated_local_older)
                )
                if is_newer:
                    web_text = passage_text(web)
                    sent_pairs = collect_overlapping_sentence_pairs(
                        web_text,
                        loc_text,
                        query=query,
                        max_sentences=8,
                        window_size=1,
                        include_lead_pronouns=True,
                        min_shared_tokens=1,
                        max_pairs=24,
                    )
                    for ws, ls in sent_pairs:
                        pairs_to_check.append((ws, ls))
                        pair_meta.append((l_idx, w_idx, web_year, loc_year))
                        pairs_to_check.append((ls, ws))
                        pair_meta.append((l_idx, w_idx, web_year, loc_year))

        evicted_reasons: Dict[int, Dict[str, Any]] = {}
        if pairs_to_check:
            scores = nli_scorer.predict_pairs(pairs_to_check)
            for (l_idx, w_idx, w_yr, l_yr), sc in zip(pair_meta, scores):
                con = float(sc["contradiction"])
                ent = float(sc["entailment"])
                if con > self.supersession_contradict_threshold and con > ent:
                    prev = evicted_reasons.get(l_idx)
                    if prev is None or con > prev["contradict_prob"]:
                        evicted_reasons[l_idx] = {
                            "evicted_by_url": high_web[w_idx].get("url", ""),
                            "web_year": w_yr,
                            "local_year": l_yr,
                            "contradict_prob": con,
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
            local_passages, corroborated_web, nli_scorer=nli_scorer, query=query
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