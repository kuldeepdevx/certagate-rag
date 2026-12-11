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
    "Use FINISH[...] once you have enough evidence to answer the question."
)

LOCAL_OR_WEB_RE = re.compile(
    r"Action:\s*(LOCAL_SEARCH|WEB_SEARCH)\s*\[([^\n]+)\]",
    re.IGNORECASE,
)
FINISH_RE = re.compile(r"Action:\s*FINISH\s*\[(.*)\]", re.IGNORECASE | re.DOTALL)
FINAL_ANSWER_RE = re.compile(r"Final\s*Answer\s*:\s*(.*)", re.IGNORECASE | re.DOTALL)


def _parse_react_action(text: str) -> Tuple[str, str]:
    """Parse Thought/Action LLM output safely even if FINISH contains citation brackets."""
    finish_m = FINISH_RE.search(text)
    if finish_m:
        return "FINISH", finish_m.group(1).strip()

    fa_m = FINAL_ANSWER_RE.search(text)
    if fa_m:
        return "FINISH", fa_m.group(1).strip()

    tool_m = LOCAL_OR_WEB_RE.search(text)
    if tool_m:
        action = tool_m.group(1).upper()
        arg = tool_m.group(2).strip()
        if arg.endswith("]"):
            arg = arg[:-1].strip()
        return action, arg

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
                    top_k=min(3, k),
                    top_n_candidates=n_cand,
                    alpha_override=0.5,
                    force_rerank=True,
                )
                found = ret_out["results"]
                _add_evidence(found)
                obs = format_evidence_block(found)
                scratchpad.append(f"Observation (LOCAL_SEARCH):\n{obs}")
            elif action == "WEB_SEARCH":
                web_called = True
                if web_items_override is not None:
                    found = list(web_items_override)[:k]
                elif self.web_search is not None:
                    found = self.web_search.search(tool_query)[:k]
                else:
                    found = []
                _add_evidence(found)
                obs = format_evidence_block(found)
                scratchpad.append(f"Observation (WEB_SEARCH):\n{obs}")
            else:
                scratchpad.append(
                    "Observation: Invalid action format. Use LOCAL_SEARCH[q], WEB_SEARCH[q], or FINISH[answer]."
                )

        if not final_answer:
            # Force concise grounded answer if max_steps reached without FINISH
            if not collected_evidence:
                ret_out = self.retriever.retrieve(
                    query=query, top_k=k, top_n_candidates=n_cand, alpha_override=0.5, force_rerank=True
                )
                collected_evidence = ret_out["results"]
            synth_prompt = build_rag_prompt(query, collected_evidence[:k])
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
            "evidence": collected_evidence[:k],
            "web_called": web_called,
            "repair_attempted": False,
            "steps_taken": steps_taken,
            "metrics": {
                **token_usage,
                "latency_ms": float(latency_ms),
            },
        }