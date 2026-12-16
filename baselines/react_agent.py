from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple

from src.generation.llm_generator import LLMGenerator, build_rag_prompt, format_evidence_block
from src.retrieval.adaptive_hybrid import AdaptiveHybridRetriever
from src.web.search_cache import WebSearchCache


REACT_SYSTEM_PROMPT = (
    "You are a ReAct RAG agent. At each step, respond using EXACTLY:\n"
    "Thought: <brief reasoning>\n"
    "Action: LOCAL_SEARCH[<query>] OR WEB_SEARCH[<query>] OR FINISH[<final answer>]\n"
    "Once you have enough evidence, use FINISH[<concise answer>] with ONLY the exact short answer "
    "(name, date, yes/no, or 1 concise sentence) followed by inline citations like [Local #1] or [Web: domain, date]."
)

_ACTION_HEAD_RE = re.compile(r"Action:\s*(LOCAL_SEARCH|WEB_SEARCH|FINISH)\s*\[", re.IGNORECASE)
_STOP_AFTER_FINISH_RE = re.compile(r"\n\s*(?:Thought|Observation|Action)\s*:", re.IGNORECASE)
FINAL_ANSWER_RE = re.compile(r"Final\s*Answer\s*:\s*(.*)", re.IGNORECASE | re.DOTALL)


def _parse_react_action(text: str) -> Tuple[str, str]:
    """Parse first Action/Final-Answer deterministically, preserving nested citation brackets."""
    head_m = _ACTION_HEAD_RE.search(text)
    if head_m:
        action = head_m.group(1).upper()
        tail = text[head_m.end():]
        if action in ("LOCAL_SEARCH", "WEB_SEARCH"):
            first_line = tail.splitlines()[0].strip() if tail else ""
            if "]" in first_line:
                first_line = first_line[: first_line.rfind("]")].strip()
            return action, first_line

        depth = 1
        end_idx: Optional[int] = None
        for idx, ch in enumerate(tail):
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    end_idx = idx
                    break
        if end_idx is not None:
            return "FINISH", tail[:end_idx].strip()

        stop_m = _STOP_AFTER_FINISH_RE.search(tail)
        span = (tail[: stop_m.start()] if stop_m else tail).strip()
        if span.count("]") > span.count("["):
            span = re.sub(r"\][\s.]*$", "", span).strip()
        return "FINISH", span

    fa_m = FINAL_ANSWER_RE.search(text)
    if fa_m:
        return "FINISH", fa_m.group(1).strip()

    return "INVALID", text.strip()


class ReActRAGBaseline:
    """ReAct agentic RAG baseline (Yao et al., ICLR 2023) for cost and safety benchmarking."""

    name = "react_agent"

    def __init__(
        self,
        retriever: AdaptiveHybridRetriever,
        generator: LLMGenerator,
        web_search: Optional[WebSearchCache] = None,
        max_steps: int = 4,
        default_top_k: int = 5,
        default_top_n: int = 20,
    ):
        self.retriever = retriever
        self.generator = generator
        self.web_search = web_search
        self.max_steps = max_steps
        self.default_top_k = default_top_k
        self.default_top_n = default_top_n

    def run(
        self,
        query: str,
        top_k: Optional[int] = None,
        top_n_candidates: Optional[int] = None,
        web_items_override: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        k = top_k if top_k is not None else self.default_top_k
        n_cand = top_n_candidates if top_n_candidates is not None else self.default_top_n

        token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        collected_evidence: List[Dict[str, Any]] = []
        seen_keys: set[str] = set()
        scratchpad: List[str] = [f"Question: {query}"]
        web_called = False
        web_attempted = False
        final_answer = ""
        steps_taken = 0

        def _add_evidence(items: List[Dict[str, Any]]) -> None:
            for it in items:
                key = f"{it.get('doc_id', '')}|{it.get('url', '')}|{str(it.get('text', ''))[:80]}"
                if key not in seen_keys:
                    seen_keys.add(key)
                    collected_evidence.append(it)

        for step in range(1, self.max_steps + 1):
            steps_taken = step
            prompt = "\n\n".join(scratchpad) + f"\n\nStep {step}:"
            gen = self.generator.generate_with_stats(prompt, system_prompt=REACT_SYSTEM_PROMPT)
            token_usage["prompt_tokens"] += gen["prompt_tokens"]
            token_usage["completion_tokens"] += gen["completion_tokens"]
            token_usage["total_tokens"] += gen["total_tokens"]

            action, arg = _parse_react_action(gen["text"])
            scratchpad.append(gen["text"])

            if action == "FINISH":
                final_answer = arg
                break

            tool_query = arg or query
            if action == "LOCAL_SEARCH":
                ret_out = self.retriever.retrieve(
                    query=tool_query,
                    top_k=k,
                    top_n_candidates=n_cand,
                    alpha_override=0.5,
                    force_rerank=True,
                )
                found = ret_out["results"]
                _add_evidence(found)
                obs = format_evidence_block(found, max_chars_per_doc=800, max_total_chars=3000)
                scratchpad.append(f"Observation (LOCAL_SEARCH):\n{obs}")
            elif action == "WEB_SEARCH":
                web_attempted = True
                if web_items_override is not None:
                    found = []
                    for w in list(web_items_override)[:k]:
                        item = dict(w)
                        body = str(item.get("text") or "").strip() or str(item.get("snippet") or "").strip()
                        item["text"] = body
                        found.append(item)
                    if len(web_items_override) > 0:
                        web_called = True
                elif self.web_search is not None:
                    found = self.web_search.search(tool_query)[:k]
                    web_called = True
                else:
                    found = []
                _add_evidence(found)
                obs = format_evidence_block(found, max_chars_per_doc=800, max_total_chars=3000)
                scratchpad.append(f"Observation (WEB_SEARCH):\n{obs}")
            else:
                scratchpad.append(
                    "Observation: Invalid action format. Use LOCAL_SEARCH[q], WEB_SEARCH[q], or FINISH[answer]."
                )

        recent_evidence = collected_evidence[-k:] if collected_evidence else []
        if not final_answer:
            # Force concise grounded answer if max_steps reached without FINISH
            if not recent_evidence:
                ret_out = self.retriever.retrieve(
                    query=query, top_k=k, top_n_candidates=n_cand, alpha_override=0.5, force_rerank=True
                )
                recent_evidence = ret_out["results"]
            synth_prompt = build_rag_prompt(query, recent_evidence)
            gen = self.generator.generate_with_stats(synth_prompt)
            token_usage["prompt_tokens"] += gen["prompt_tokens"]
            token_usage["completion_tokens"] += gen["completion_tokens"]
            token_usage["total_tokens"] += gen["total_tokens"]
            final_answer = gen["text"]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "baseline": self.name,
            "query": query,
            "status": "answered",
            "answer": final_answer,
            "evidence": recent_evidence,
            "web_called": web_called,
            "web_attempted": web_attempted,
            "repair_attempted": False,
            "steps_taken": steps_taken,
            "metrics": {
                **token_usage,
                "latency_ms": float(latency_ms),
            },
        }