from __future__ import annotations

import math
import re
from typing import Any, Callable, Dict, List, Optional, Tuple
from src.verification.nli_utils import (
    SharedNLIScorer,
    collect_overlapping_sentence_pairs,
    content_tokens,
    is_web_passage,
    passage_text,
    split_passage_sentences,
)


PROVENANCE_TAG_RE = re.compile(r"\[(?:Local|Web)[^\]]*\]", re.IGNORECASE)
_TEMPORAL_PREFIX_RE = re.compile(
    r"^(?:as\s+of\s+(?:19|20)\d{2}(?:\s*[:,]?\s+|\s+)|(?:currently|recently)\b(?:\s*,\s*|\s+)|(?:today|now)\s*,\s*)",
    re.IGNORECASE,
)
_BARE_TRIVIAL_SPANS = frozenset({"yes", "no", "true", "false", "none", "unknown"})
_SPAN_NEGATION_CUES = frozenset({
    "not", "never", "no", "neither", "nor", "without", "unlike",
    "false", "untrue", "denied", "refuted", "disputed", "incorrect",
})


def _normalize_span_text(text: str) -> str:
    return " ".join(str(text or "").lower().split()).strip(".,;:!?\"'()\u201c\u201d\u2018\u2019")


def _has_unnegated_span(passage: str, norm_span: str) -> bool:
    """Return True if norm_span matches passage on token boundaries without a leading negation cue."""
    if not passage or not norm_span:
        return False
    norm_ev = " ".join(passage.lower().split())
    pattern = rf"(?<!\w){re.escape(norm_span)}(?!\w)"
    for match in re.finditer(pattern, norm_ev):
        prefix = norm_ev[max(0, match.start() - 56) : match.start()]
        clause_tail = re.split(r"[.!?;]", prefix)[-1]
        prev_words = re.findall(r"[a-z0-9]+", clause_tail)[-4:]
        if not any(w in _SPAN_NEGATION_CUES for w in prev_words):
            return True
    return False


def _strip_temporal_prefix(text: str) -> str:
    """Strip leading temporal framing prefixes safely, returning original text if empty."""
    orig = (text or "").strip()
    if not orig:
        return ""
    cur = orig
    while True:
        nxt = _TEMPORAL_PREFIX_RE.sub("", cur, count=1).strip()
        if nxt == cur:
            break
        cur = nxt
    return cur if cur else orig


def _capitalize_claim(text: str) -> str:
    """Capitalize sentence start unless it looks like mixed-case camelCase (e.g. iPhone)."""
    if text and text[0].islower() and (len(text) < 2 or not text[1].isupper()):
        return text[0].upper() + text[1:]
    return text


def split_sentences(text: str) -> List[str]:
    """Split generated answer into clean, non-empty claim sentences."""
    if not text or not text.strip():
        return []
    cleaned = PROVENANCE_TAG_RE.sub("", text).strip()
    return split_passage_sentences(cleaned, max_sentences=None)


def _passage_text(p: Dict[str, Any]) -> str:
    return passage_text(p)


def _contextualize_claim(query: str, sentence: str) -> str:
    """Strip leading temporal framing and wrap short elliptical answers (<= 3 words) with query."""
    s_clean = _strip_temporal_prefix(sentence)
    if not s_clean:
        return sentence
    if len(s_clean.split()) > 3:
        return _capitalize_claim(s_clean)
    q_clean = _strip_temporal_prefix(query)
    if not q_clean:
        return s_clean
    q_clean = _capitalize_claim(q_clean)
    return f"{q_clean} {s_clean.rstrip('.!?')}."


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
    return is_web_passage(p)


def _default_credibility(p: Dict[str, Any]) -> float:
    """Default local docs to 0.80 and unfiltered web items to 0.50 (< 0.70)."""
    if p.get("web_filter_skipped") or _is_web_passage(p):
        return 0.50
    return 0.80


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
        faithfulness_threshold: float = 0.30,
        contradict_threshold: float = 0.65,
        disagreement_entropy_max: float = 0.85,
        max_repair_attempts: int = 1,
        high_credibility: float = 0.70,
    ):
        self.nli = nli_scorer
        self.faithfulness_threshold = faithfulness_threshold
        self.contradict_threshold = contradict_threshold
        self.disagreement_entropy_max = disagreement_entropy_max
        self.max_repair_attempts = max_repair_attempts
        self.high_credibility = high_credibility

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

        ev_texts = [_passage_text(p) for p in evidence]
        ev_chunk_list: List[Tuple[int, str]] = []
        for e_idx, txt in enumerate(ev_texts):
            if not txt:
                continue
            for chunk in _expand_passage_chunks(txt):
                if chunk.strip():
                    ev_chunk_list.append((e_idx, chunk))

        if not ev_chunk_list:
            return {
                "mode": mode,
                "er": 0.0,
                "supported_count": 0,
                "unsupported_count": len(checked_sentences),
                "contradicted_count": 0,
                "checked_count": len(checked_sentences),
                "sentence_results": [
                    {"sentence": s, "verdict": "unsupported", "entailment": 0.0, "contradiction": 0.0}
                    for s in checked_sentences
                ],
                "entailed_passages": [],
                "conflicting_passages": [],
                "disagreement_entropy": 0.0,
                "needs_repair": False,
                "should_abstain": True,
                "abstain_reason": "insufficient_evidence",
            }

        rr_ok: List[bool] = [
            True if p.get("rerank_score") is None else float(p["rerank_score"]) >= 0.25
            for p in evidence
        ]
        eligible_rr = [i for i in range(len(evidence)) if rr_ok[i] and ev_texts[i]]
        joint_pair_idxs: Optional[Tuple[int, int]] = None
        joint_text = ""
        if len(eligible_rr) >= 2:
            ranked_rr = sorted(
                eligible_rr,
                key=lambda i: (
                    -(float(evidence[i]["rerank_score"]) if evidence[i].get("rerank_score") is not None else 1.0),
                    i,
                ),
            )
            i0, i1 = ranked_rr[0], ranked_rr[1]
            w0 = ev_texts[i0].split()
            w1 = ev_texts[i1].split()
            if w0 and w1:
                b0 = min(len(w0), max(140, 280 - len(w1)))
                b1 = min(len(w1), 280 - b0)
                joint_text = f"{' '.join(w0[:b0])} {' '.join(w1[:b1])}".strip()
                if joint_text:
                    joint_pair_idxs = (i0, i1)

        pairs: List[Tuple[str, str]] = []
        pair_map: List[Tuple[int, int]] = []
        for s_idx, sent in enumerate(checked_sentences):
            hyp = _contextualize_claim(query, sent)
            for e_idx, chunk_text in ev_chunk_list:
                pairs.append((chunk_text, hyp))
                pair_map.append((s_idx, e_idx))
            if joint_text:
                pairs.append((joint_text, hyp))
                pair_map.append((s_idx, -1))

        raw_scores = self.nli.predict_pairs(pairs)
        sent_scores: Dict[int, List[Tuple[int, Dict[str, float]]]] = {
            i: [] for i in range(len(checked_sentences))
        }
        joint_ent_scores: Dict[int, float] = {}
        for (s_idx, e_idx), sc in zip(pair_map, raw_scores):
            if e_idx >= 0:
                sent_scores[s_idx].append((e_idx, sc))
            else:
                joint_ent_scores[s_idx] = float(sc["entailment"])

        sentence_results: List[Dict[str, Any]] = []
        supported_count = 0
        unsupported_count = 0
        contradicted_count = 0
        entailed_indices: set[int] = set()
        conflicting_indices: set[int] = set()
        max_claim_entropy = 0.0

        q_clean = _strip_temporal_prefix(query)
        q_toks = content_tokens(q_clean) if q_clean else set()
        ev_toks = [content_tokens(txt) for txt in ev_texts]
        single_unscored_ev = len(evidence) == 1 and evidence[0].get("rerank_score") is None
        is_single_sentence_answer = len(sentences) == 1 and len(checked_sentences) == 1

        for s_idx, sent in enumerate(checked_sentences):
            s_clean = _strip_temporal_prefix(sent) or sent
            target_toks = q_toks | content_tokens(s_clean)
            can_oppose = [
                rr_ok[i] and (single_unscored_ev or not target_toks or bool(ev_toks[i] & target_toks))
                for i in range(len(evidence))
            ]

            best_ent = 0.0
            best_con = 0.0
            best_ent_ev = -1
            best_con_ev = -1
            per_ev_ent = [0.0] * len(evidence)
            per_ev_con = [0.0] * len(evidence)

            for e_idx, sc in sent_scores[s_idx]:
                if sc["entailment"] > per_ev_ent[e_idx]:
                    per_ev_ent[e_idx] = sc["entailment"]
                if sc["contradiction"] > per_ev_con[e_idx]:
                    per_ev_con[e_idx] = sc["contradiction"]
                if sc["entailment"] > best_ent:
                    best_ent = sc["entailment"]
                    best_ent_ev = e_idx
                if can_oppose[e_idx] and sc["contradiction"] > best_con:
                    best_con = sc["contradiction"]
                    best_con_ev = e_idx

            norm_span = _normalize_span_text(s_clean)
            span_words = s_clean.split()
            span_eligible = (
                is_single_sentence_answer
                and 1 <= len(span_words) <= 4
                and bool(content_tokens(s_clean))
                and norm_span not in _BARE_TRIVIAL_SPANS
                and bool(norm_span)
            )
            if span_eligible:
                span_floor = max(0.85, self.faithfulness_threshold)
                con_cap = min(0.35, self.contradict_threshold)
                for e_idx in range(len(evidence)):
                    if (
                        rr_ok[e_idx]
                        and per_ev_con[e_idx] < con_cap
                        and (not q_toks or bool(ev_toks[e_idx] & q_toks))
                        and _has_unnegated_span(ev_texts[e_idx], norm_span)
                    ):
                        if span_floor > per_ev_ent[e_idx]:
                            per_ev_ent[e_idx] = span_floor
                        if per_ev_ent[e_idx] > best_ent:
                            best_ent = per_ev_ent[e_idx]
                            best_ent_ev = e_idx

            single_best_ent = best_ent
            joint_ent = joint_ent_scores.get(s_idx, 0.0)
            used_joint_ent = False
            if (
                joint_pair_idxs is not None
                and single_best_ent < self.faithfulness_threshold
                and joint_ent >= self.faithfulness_threshold
            ):
                best_ent = joint_ent
                used_joint_ent = True

            stance_floor = min(0.40, self.faithfulness_threshold)
            claim_ent_mass = 0.0
            claim_con_mass = 0.0
            support_passages = 0
            oppose_passages = 0
            for e_idx in range(len(evidence)):
                e_val = per_ev_ent[e_idx]
                c_val = per_ev_con[e_idx]
                if e_val >= stance_floor and e_val > c_val:
                    claim_ent_mass += e_val
                    support_passages += 1
                    if e_val >= self.faithfulness_threshold:
                        entailed_indices.add(e_idx)
                elif can_oppose[e_idx] and c_val >= stance_floor and c_val > e_val:
                    claim_con_mass += c_val
                    oppose_passages += 1
                    if c_val > self.contradict_threshold:
                        conflicting_indices.add(e_idx)

            if used_joint_ent and joint_pair_idxs is not None:
                for j_idx in joint_pair_idxs:
                    if per_ev_con[j_idx] <= self.contradict_threshold:
                        entailed_indices.add(j_idx)
                if support_passages == 0 and joint_ent >= stance_floor:
                    claim_ent_mass = max(claim_ent_mass, joint_ent)
                    support_passages = 1

            if support_passages >= 1 and oppose_passages >= 1:
                tot = claim_ent_mass + claim_con_mass
                h_claim = _binary_entropy(claim_ent_mass / tot) if tot > 0 else 0.0
                if h_claim > max_claim_entropy:
                    max_claim_entropy = h_claim

            if best_con > self.contradict_threshold and best_con >= best_ent:
                verdict = "contradicted"
                contradicted_count += 1
                if best_con_ev >= 0:
                    conflicting_indices.add(best_con_ev)
            elif best_ent >= self.faithfulness_threshold:
                verdict = "supported"
                supported_count += 1
                if not used_joint_ent and best_ent_ev >= 0:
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

        # Bidirectional sentence-level conflict entropy across query-relevant high-credibility top-4 passages
        max_ev_entropy = 0.0
        if full_verify and len(evidence) >= 2:
            cred_idxs = []
            for i, p in enumerate(evidence[:4]):
                raw_cred = p.get("credibility")
                cred = _default_credibility(p) if raw_cred is None else float(raw_cred)
                raw_rr = p.get("rerank_score")
                rr_val = 1.0 if raw_rr is None else float(raw_rr)
                if (
                    cred >= self.high_credibility
                    and rr_val >= 0.30
                    and ev_texts[i]
                    and (not q_toks or bool(ev_toks[i] & q_toks))
                ):
                    cred_idxs.append(i)
            if len(cred_idxs) >= 2:
                ev_pairs: List[Tuple[str, str]] = []
                ev_pair_idxs: List[Tuple[int, int]] = []
                for idx_a in range(len(cred_idxs)):
                    for idx_b in range(idx_a + 1, len(cred_idxs)):
                        i, j = cred_idxs[idx_a], cred_idxs[idx_b]
                        ti, tj = ev_texts[i], ev_texts[j]
                        for sa, sb in collect_overlapping_sentence_pairs(ti, tj, query=q_clean, max_sentences=8):
                            ev_pairs.append((sa, sb))
                            ev_pairs.append((sb, sa))
                            ev_pair_idxs.append((i, j))
                if ev_pairs:
                    ev_scores = self.nli.predict_pairs(ev_pairs)
                    for idx, (i, j) in enumerate(ev_pair_idxs):
                        bi_con = min(
                            ev_scores[2 * idx]["contradiction"],
                            ev_scores[2 * idx + 1]["contradiction"],
                        )
                        if bi_con > self.contradict_threshold:
                            raw_ki = evidence[i].get("credibility")
                            raw_kj = evidence[j].get("credibility")
                            ki = _default_credibility(evidence[i]) if raw_ki is None else float(raw_ki)
                            kj = _default_credibility(evidence[j]) if raw_kj is None else float(raw_kj)
                            h_ev = _binary_entropy(ki / (ki + kj)) if (ki + kj) > 0 else 0.0
                            if h_ev > max_ev_entropy:
                                max_ev_entropy = h_ev
                            conflicting_indices.add(i)
                            conflicting_indices.add(j)

        disagreement_entropy = float(max(max_claim_entropy, max_ev_entropy))

        entailed_passages = [evidence[i] for i in sorted(entailed_indices)]
        conflicting_passages = [evidence[i] for i in sorted(conflicting_indices)]

        is_high_risk = str(risk_level).lower() == "high"
        irreconcilable = disagreement_entropy >= self.disagreement_entropy_max
        insufficient = is_high_risk and (er < self.faithfulness_threshold or len(entailed_passages) == 0)
        needs_repair = (contradicted_count > 0 or (full_verify and unsupported_count > 0)) and not irreconcilable
        should_abstain = is_high_risk and (irreconcilable or insufficient or contradicted_count > 0)

        if not should_abstain:
            abstain_reason = ""
        elif irreconcilable:
            abstain_reason = "irreconcilable_conflict"
        elif contradicted_count > 0:
            abstain_reason = "contradicted_claims"
        else:
            abstain_reason = "insufficient_evidence"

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
        max_chars_per_doc: int = 1200,
        max_total_chars: int = 9000,
    ) -> str:
        """Build constrained regeneration prompt restricted strictly to entailed evidence."""
        ev_lines = []
        remaining = max(500, max_total_chars)
        for idx, p in enumerate(entailed_passages):
            if remaining <= 0:
                break
            tag = _format_source_tag(p, idx)
            title = str(p.get("title") or "").strip()
            header = f"{tag} ({title})" if title else tag
            doc_budget = min(max_chars_per_doc, max(0, remaining - len(header) - 2))
            if doc_budget <= 0:
                break
            body = (str(p.get("text") or "").strip() or str(p.get("snippet") or "").strip())[:doc_budget]
            if not body:
                continue
            entry = f"{header}: {body}"
            ev_lines.append(entry)
            remaining -= len(entry) + 1
        evidence_block = "\n".join(ev_lines) if ev_lines else "No verified passages available."

        return (
            "Revise or confirm the answer to the question using ONLY the verified evidence below. "
            "Keep the revised answer concise: output ONLY the exact short answer span (name, entity, date, "
            "number, or yes/no) supported by the verified evidence, with inline citations. Use one brief "
            "sentence only if a short phrase cannot answer. Remove any unsupported or contradicted claims, "
            "and never repeat the question or echo 'Revised Grounded Answer:'.\n\n"
            f"Question: {query}\n\n"
            f"Draft Answer:\n{draft_answer}\n\n"
            f"Verified Evidence:\n{evidence_block}\n\n"
            "Answer:"
        )

    @staticmethod
    def build_abstention_card(
        query: str,
        evidence: List[Dict[str, Any]],
        reason: str,
        conflicting_passages: Optional[List[Dict[str, Any]]] = None,
        entailed_passages: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Build side-by-side [Local] vs [Web] evidence card on safe abstention without distractor leakage."""
        pool: List[Dict[str, Any]] = []
        seen_ids: set[int] = set()
        if conflicting_passages:
            filtered_entailed = [
                p for p in (entailed_passages or [])
                if p.get("rerank_score") is None or float(p["rerank_score"]) >= 0.25
            ]
            source_items = list(conflicting_passages) + filtered_entailed
        else:
            ev_list = list(evidence or [])
            rr_filtered = [
                p for p in ev_list
                if p.get("rerank_score") is None or float(p["rerank_score"]) >= 0.25
            ]
            source_items = rr_filtered if rr_filtered else ev_list[:2]

        for item in source_items:
            key = id(item)
            if key not in seen_ids:
                seen_ids.add(key)
                pool.append(item)
        local_cards = []
        web_cards = []

        for idx, p in enumerate(pool):
            entry = {
                "tag": _format_source_tag(p, idx),
                "title": p.get("title", ""),
                "timestamp": p.get("timestamp"),
                "snippet": (str(p.get("text") or "").strip() or str(p.get("snippet") or "").strip())[:300],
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
        repair_accepted = False
        final_answer = draft_answer
        final_check = first_check

        if (
            first_check["needs_repair"]
            and self.max_repair_attempts > 0
            and generate_fn is not None
            and evidence
        ):
            repair_attempted = True
            rr_filtered_evidence = [
                p for p in evidence
                if p.get("rerank_score") is None or float(p["rerank_score"]) >= 0.25
            ]
            repair_evidence = first_check["entailed_passages"] or rr_filtered_evidence or evidence
            prompt = self.build_repair_prompt(
                query=query,
                draft_answer=draft_answer,
                entailed_passages=repair_evidence,
            )
            repaired_answer = generate_fn(prompt)
            re_check = self.verify(
                query=query,
                answer=repaired_answer,
                evidence=evidence,
                risk_level=risk_level,
                web_triggered=web_triggered,
                local_conflict=local_conflict,
            )
            improved = (
                re_check["contradicted_count"] < first_check["contradicted_count"]
                and re_check["er"] >= first_check["er"]
            ) or (
                re_check["contradicted_count"] <= first_check["contradicted_count"]
                and re_check["er"] > first_check["er"]
            )
            if improved:
                repair_accepted = True
                final_answer = repaired_answer
                final_check = re_check

        if final_check["should_abstain"]:
            card = self.build_abstention_card(
                query=query,
                evidence=evidence,
                reason=final_check["abstain_reason"],
                conflicting_passages=final_check["conflicting_passages"],
                entailed_passages=final_check["entailed_passages"],
            )
            return {
                "status": "abstained",
                "final_answer": card["formatted_response"],
                "abstention_card": card,
                "repair_attempted": repair_attempted,
                "repair_accepted": repair_accepted,
                "verification": final_check,
            }

        return {
            "status": "answered",
            "final_answer": final_answer,
            "abstention_card": None,
            "repair_attempted": repair_attempted,
            "repair_accepted": repair_accepted,
            "verification": final_check,
        }