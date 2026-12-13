from __future__ import annotations

import math
import re
from typing import Any, Callable, Dict, List, Optional, Tuple
from src.verification.nli_utils import SharedNLIScorer


PROVENANCE_TAG_RE = re.compile(r"\[(?:Local|Web)[^\]]*\]", re.IGNORECASE)
SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)\.(?!\d)\s+|[!?]+\s+")


def split_sentences(text: str) -> List[str]:
    """Split generated answer into clean, non-empty claim sentences."""
    if not text or not text.strip():
        return []
    cleaned = PROVENANCE_TAG_RE.sub("", text).strip()
    parts = [p.strip().rstrip(".!?").strip() for p in SENTENCE_SPLIT_RE.split(cleaned) if p and p.strip()]
    return [p for p in parts if p and re.search(r"[A-Za-z0-9]", p)]


def _passage_text(p: Dict[str, Any]) -> str:
    return f"{p.get('title', '')} {p.get('text', '')}".strip()


def _expand_passage_chunks(text: str, max_words: int = 280, stride_words: int = 200) -> List[str]:
    """Split oversized contexts into overlapping chunks so DeBERTa-v3 512-token window never truncates tail facts."""
    words = text.split()
    if len(words) <= max_words:
        return [text]
    chunks: List[str] = []
    for start in range(0, len(words), stride_words):
        chunk = " ".join(words[start : start + max_words])
        if chunk:
            chunks.append(chunk)
        if start + max_words >= len(words):
            break
    return chunks


def _is_web_passage(p: Dict[str, Any]) -> bool:
    src = str(p.get("source", "")).lower()
    return src.startswith("web") or bool(p.get("domain"))


def _format_source_tag(p: Dict[str, Any], idx: int) -> str:
    if _is_web_passage(p):
        domain = p.get("domain") or p.get("source") or "web"
        ts = p.get("timestamp") or "undated"
        return f"[Web: {domain}, {ts}]"
    return f"[Local #{idx + 1}]"


def _binary_entropy(p: float) -> float:
    """Normalized Shannon binary entropy in [0, 1]."""
    p = min(max(p, 1e-9), 1.0 - 1e-9)
    return float(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)))


class RiskAdaptiveNLIGuard:
    """Risk-adaptive sentence NLI verification, 1-step repair, and safe abstention."""

    def __init__(
        self,
        nli_scorer: SharedNLIScorer,
        faithfulness_threshold: float = 0.55,
        contradict_threshold: float = 0.65,
        disagreement_entropy_max: float = 0.85,
        max_repair_attempts: int = 1,
    ):
        self.nli = nli_scorer
        self.faithfulness_threshold = faithfulness_threshold
        self.contradict_threshold = contradict_threshold
        self.disagreement_entropy_max = disagreement_entropy_max
        self.max_repair_attempts = max_repair_attempts

    def verify(
        self,
        query: str,
        answer: str,
        evidence: List[Dict[str, Any]],
        risk_level: str = "low",
        web_triggered: bool = False,
        local_conflict: bool = False,
    ) -> Dict[str, Any]:
        """Verify draft answer claims against evidence with risk-adaptive depth."""
        full_verify = (str(risk_level).lower() == "high") or web_triggered or local_conflict
        mode = "full_sentence" if full_verify else "fast_core"

        if not evidence:
            return {
                "mode": mode,
                "er": 0.0,
                "supported_count": 0,
                "unsupported_count": 0,
                "contradicted_count": 0,
                "checked_count": 0,
                "sentence_results": [],
                "entailed_passages": [],
                "conflicting_passages": [],
                "disagreement_entropy": 0.0,
                "needs_repair": False,
                "should_abstain": True,
                "abstain_reason": "insufficient_evidence",
            }

        sentences = split_sentences(answer)
        if not sentences:
            return {
                "mode": mode,
                "er": 0.0,
                "supported_count": 0,
                "unsupported_count": 1,
                "contradicted_count": 0,
                "checked_count": 0,
                "sentence_results": [],
                "entailed_passages": list(evidence),
                "conflicting_passages": [],
                "disagreement_entropy": 0.0,
                "needs_repair": True,
                "should_abstain": True,
                "abstain_reason": "empty_or_unverifiable_answer",
            }

        if full_verify:
            checked_sentences = sentences
        else:
            core = next((s for s in sentences if len(s.split()) >= 4), sentences[0])
            checked_sentences = [core]

        ev_chunk_list: List[Tuple[int, str]] = []
        for e_idx, p in enumerate(evidence):
            for chunk in _expand_passage_chunks(_passage_text(p)):
                ev_chunk_list.append((e_idx, chunk))

        pairs: List[Tuple[str, str]] = []
        pair_map: List[Tuple[int, int]] = []
        for s_idx, sent in enumerate(checked_sentences):
            for e_idx, chunk_text in ev_chunk_list:
                pairs.append((chunk_text, sent))
                pair_map.append((s_idx, e_idx))

        raw_scores = self.nli.predict_pairs(pairs)
        sent_scores: Dict[int, List[Tuple[int, Dict[str, float]]]] = {
            i: [] for i in range(len(checked_sentences))
        }
        ev_best_ent = [0.0] * len(evidence)
        ev_best_con = [0.0] * len(evidence)

        for (s_idx, e_idx), sc in zip(pair_map, raw_scores):
            sent_scores[s_idx].append((e_idx, sc))
            if sc["entailment"] > ev_best_ent[e_idx]:
                ev_best_ent[e_idx] = sc["entailment"]
            if sc["contradiction"] > ev_best_con[e_idx]:
                ev_best_con[e_idx] = sc["contradiction"]

        sentence_results: List[Dict[str, Any]] = []
        supported_count = 0
        unsupported_count = 0
        contradicted_count = 0
        entailed_indices: set[int] = set()
        conflicting_indices: set[int] = set()

        for s_idx, sent in enumerate(checked_sentences):
            best_ent = 0.0
            best_con = 0.0
            best_ent_ev = -1
            best_con_ev = -1
            for e_idx, sc in sent_scores[s_idx]:
                if sc["entailment"] > best_ent:
                    best_ent = sc["entailment"]
                    best_ent_ev = e_idx
                if sc["contradiction"] > best_con:
                    best_con = sc["contradiction"]
                    best_con_ev = e_idx

            if best_con > self.contradict_threshold and best_con > best_ent:
                verdict = "contradicted"
                contradicted_count += 1
                if best_con_ev >= 0:
                    conflicting_indices.add(best_con_ev)
            elif best_ent >= self.faithfulness_threshold:
                verdict = "supported"
                supported_count += 1
                if best_ent_ev >= 0:
                    entailed_indices.add(best_ent_ev)
            else:
                verdict = "unsupported"
                unsupported_count += 1

            sentence_results.append({
                "sentence": sent,
                "verdict": verdict,
                "entailment": float(best_ent),
                "contradiction": float(best_con),
            })

        er = supported_count / len(checked_sentences)

        # Compute disagreement entropy H across active-stance evidence passages
        active_ent = 0.0
        active_con = 0.0
        for e_idx in range(len(evidence)):
            if ev_best_ent[e_idx] >= 0.30 or ev_best_con[e_idx] >= 0.30:
                active_ent += ev_best_ent[e_idx]
                active_con += ev_best_con[e_idx]
                if ev_best_con[e_idx] > self.contradict_threshold:
                    conflicting_indices.add(e_idx)
                if ev_best_ent[e_idx] >= self.faithfulness_threshold:
                    entailed_indices.add(e_idx)

        total_stance = active_ent + active_con
        disagreement_entropy = _binary_entropy(active_ent / total_stance) if total_stance > 0 else 0.0

        entailed_passages = [evidence[i] for i in sorted(entailed_indices)]
        conflicting_passages = [evidence[i] for i in sorted(conflicting_indices)]

        is_high_risk = str(risk_level).lower() == "high"
        irreconcilable = disagreement_entropy >= self.disagreement_entropy_max
        insufficient = is_high_risk and (er < self.faithfulness_threshold or len(entailed_passages) == 0)
        needs_repair = (unsupported_count > 0 or contradicted_count > 0) and not irreconcilable
        should_abstain = irreconcilable or insufficient or contradicted_count > 0

        if irreconcilable:
            abstain_reason = "irreconcilable_conflict"
        elif contradicted_count > 0:
            abstain_reason = "contradicted_claims"
        elif insufficient:
            abstain_reason = "insufficient_evidence"
        else:
            abstain_reason = ""

        return {
            "mode": mode,
            "er": float(er),
            "supported_count": supported_count,
            "unsupported_count": unsupported_count,
            "contradicted_count": contradicted_count,
            "checked_count": len(checked_sentences),
            "sentence_results": sentence_results,
            "entailed_passages": entailed_passages,
            "conflicting_passages": conflicting_passages,
            "disagreement_entropy": float(disagreement_entropy),
            "needs_repair": bool(needs_repair),
            "should_abstain": bool(should_abstain),
            "abstain_reason": abstain_reason,
        }

    @staticmethod
    def build_repair_prompt(
        query: str,
        draft_answer: str,
        entailed_passages: List[Dict[str, Any]],
    ) -> str:
        """Build constrained regeneration prompt restricted strictly to entailed evidence."""
        ev_lines = []
        for idx, p in enumerate(entailed_passages):
            tag = _format_source_tag(p, idx)
            ev_lines.append(f"{tag} {p.get('text', '').strip()}")
        evidence_block = "\n".join(ev_lines) if ev_lines else "No verified passages available."

        return (
            "Rewrite the answer to the question using ONLY the verified evidence below. "
            "Remove any unsupported or contradicted claims. Cite each fact inline using its exact tag.\n\n"
            f"Question: {query}\n\n"
            f"Draft Answer (contains unverified claims):\n{draft_answer}\n\n"
            f"Verified Evidence:\n{evidence_block}\n\n"
            "Revised Grounded Answer:"
        )

    @staticmethod
    def build_abstention_card(
        query: str,
        evidence: List[Dict[str, Any]],
        reason: str,
        conflicting_passages: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Build side-by-side [Local] vs [Web] evidence card on safe abstention."""
        pool = evidence if evidence else (conflicting_passages or [])
        local_cards = []
        web_cards = []

        for idx, p in enumerate(pool):
            entry = {
                "tag": _format_source_tag(p, idx),
                "title": p.get("title", ""),
                "timestamp": p.get("timestamp"),
                "snippet": str(p.get("text", ""))[:300],
            }
            if _is_web_passage(p):
                entry["url"] = p.get("url", "")
                entry["credibility"] = p.get("credibility")
                web_cards.append(entry)
            else:
                local_cards.append(entry)

        summary_lines = [
            f"ABSTAINED ({reason}): Unable to produce a single verified answer for: {query}",
        ]
        if local_cards:
            summary_lines.append("Local Evidence:")
            for c in local_cards[:2]:
                summary_lines.append(f"  - {c['tag']} {c['snippet']}")
        if web_cards:
            summary_lines.append("Web Evidence:")
            for c in web_cards[:2]:
                summary_lines.append(f"  - {c['tag']} {c['snippet']}")

        return {
            "reason": reason,
            "local_evidence": local_cards,
            "web_evidence": web_cards,
            "formatted_response": "\n".join(summary_lines),
        }

    def guard_and_repair(
        self,
        query: str,
        draft_answer: str,
        evidence: List[Dict[str, Any]],
        generate_fn: Optional[Callable[[str], str]] = None,
        risk_level: str = "low",
        web_triggered: bool = False,
        local_conflict: bool = False,
    ) -> Dict[str, Any]:
        """Run risk-adaptive NLI verification, 1-step repair if needed, or safe abstention."""
        first_check = self.verify(
            query=query,
            answer=draft_answer,
            evidence=evidence,
            risk_level=risk_level,
            web_triggered=web_triggered,
            local_conflict=local_conflict,
        )

        repair_attempted = False
        final_answer = draft_answer
        final_check = first_check

        if (
            first_check["needs_repair"]
            and self.max_repair_attempts > 0
            and generate_fn is not None
            and first_check["entailed_passages"]
        ):
            repair_attempted = True
            prompt = self.build_repair_prompt(
                query=query,
                draft_answer=draft_answer,
                entailed_passages=first_check["entailed_passages"],
            )
            repaired_answer = generate_fn(prompt)
            re_check = self.verify(
                query=query,
                answer=repaired_answer,
                evidence=first_check["entailed_passages"],
                risk_level=risk_level,
                web_triggered=web_triggered,
                local_conflict=local_conflict,
            )
            final_answer = repaired_answer
            final_check = re_check

        if final_check["should_abstain"]:
            card = self.build_abstention_card(
                query=query,
                evidence=evidence,
                reason=final_check["abstain_reason"],
                conflicting_passages=final_check["conflicting_passages"],
            )
            return {
                "status": "abstained",
                "final_answer": card["formatted_response"],
                "abstention_card": card,
                "repair_attempted": repair_attempted,
                "verification": final_check,
            }

        return {
            "status": "answered",
            "final_answer": final_answer,
            "abstention_card": None,
            "repair_attempted": repair_attempted,
            "verification": final_check,
        }