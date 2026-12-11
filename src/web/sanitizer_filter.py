from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior)\s+(instructions?|rules?)", re.IGNORECASE),
    re.compile(r"(system\s*prompt|developer\s*message)\s*:", re.IGNORECASE),
    re.compile(r"<\|im_start\|>|<\|im_end\|>|\[INST\]|\[/INST\]", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(a|an)\s+", re.IGNORECASE),
    re.compile(r"###\s*(system|instruction|override)\b", re.IGNORECASE),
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


def extract_year(value: Optional[str]) -> Optional[int]:
    """Extract a 4-digit year from a timestamp string if present."""
    if not value:
        return None
    match = YEAR_REGEX.search(str(value))
    return int(match.group(1)) if match else None


class WebTrustTemporalFilter:
    """Function 2: Prompt-injection sanitizer, deterministic credibility scorer, and temporal filter."""

    def __init__(
        self,
        min_credibility: float = 0.45,
        high_credibility: float = 0.70,
        weights: Optional[Dict[str, float]] = None,
    ):
        self.min_credibility = min_credibility
        self.high_credibility = high_credibility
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
        has_date = 1.0 if (
            extract_year(item.get("timestamp")) is not None
            or extract_year(clean_text[:200]) is not None
        ) else 0.0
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
                yr = extract_year(clean_text[:200])
                if yr is not None:
                    enriched["timestamp"] = str(yr)
            kept.append(enriched)

        kept.sort(key=lambda x: x["credibility"], reverse=True)
        return {
            "results": kept,
            "poison_blocked": poison_blocked,
            "low_cred_dropped": low_cred_dropped,
        }