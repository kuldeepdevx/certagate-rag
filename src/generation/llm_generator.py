from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, List, Optional


THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
ORPHAN_THINK_END_RE = re.compile(r"^.*?</think>", re.DOTALL | re.IGNORECASE)


def _clean_generated_text(raw_text: str) -> str:
    """Strip complete, truncated, or prefilled <think> reasoning blocks."""
    cleaned = THINK_BLOCK_RE.sub("", str(raw_text or ""))
    cleaned = UNCLOSED_THINK_RE.sub("", cleaned)
    cleaned = ORPHAN_THINK_END_RE.sub("", cleaned)
    return cleaned.strip()

DEFAULT_SYSTEM_PROMPT = (
    "You are a precise, evidence-grounded assistant. Answer directly with the exact "
    "short answer (name, date, yes/no, or 1 concise sentence) using ONLY the provided "
    "evidence passages, followed by inline citations like [Local #1] or [Web: domain, date]. "
    "Do not invent facts or add extra filler."
)


def format_evidence_block(
    evidence: List[Dict[str, Any]],
    max_chars_per_doc: int = 1200,
    max_total_chars: int = 9000,
) -> str:
    """Format retrieved local and web passages with provenance tags within a char budget."""
    if not evidence:
        return "No evidence passages available."

    lines: List[str] = []
    remaining = max(500, max_total_chars)
    for idx, item in enumerate(evidence):
        if remaining <= 0:
            break
        src = str(item.get("source") or "").lower()
        if src.startswith("web") or item.get("domain"):
            domain = item.get("domain") or src or "web"
            ts = item.get("timestamp") or "undated"
            tag = f"[Web: {domain}, {ts}]"
        else:
            tag = f"[Local #{idx + 1}]"
        title = str(item.get("title") or "").strip()
        header = f"{tag} ({title})" if title else tag
        doc_budget = min(max_chars_per_doc, max(0, remaining - len(header) - 4))
        if doc_budget <= 0:
            break
        text = (str(item.get("text") or "").strip() or str(item.get("snippet") or "").strip())[:doc_budget]
        entry = f"{header}: {text}"
        lines.append(entry)
        remaining -= len(entry) + 2
    return "\n\n".join(lines)


def build_rag_prompt(
    query: str,
    evidence: List[Dict[str, Any]],
    max_chars_per_doc: int = 1200,
    max_total_chars: int = 9000,
) -> str:
    """Construct standard grounded RAG prompt with bounded evidence so Question is never truncated."""
    ev_block = format_evidence_block(
        evidence,
        max_chars_per_doc=max_chars_per_doc,
        max_total_chars=max_total_chars,
    )
    return (
        f"Evidence Passages:\n{ev_block}\n\n"
        f"Question: {query}\n\n"
        "Grounded Answer with Inline Citations:"
    )


class LLMGenerator:
    """Shared Hugging Face generator (Qwen3-8B 4-bit) with token and latency accounting."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-8B",
        load_in_4bit: bool = True,
        enable_thinking: bool = False,
        max_new_tokens: int = 512,
        max_input_tokens: int = 4096,
        do_sample: bool = True,
        temperature: float = 0.2,
        top_p: float = 0.9,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        generate_fn: Optional[Callable[[str], str]] = None,
    ):
        self.model_id = model_id
        self.load_in_4bit = load_in_4bit
        self.enable_thinking = enable_thinking
        self.max_new_tokens = max_new_tokens
        self.max_input_tokens = max_input_tokens
        self.do_sample = do_sample
        self.temperature = temperature
        self.top_p = top_p
        self.system_prompt = system_prompt
        self._generate_fn = generate_fn

        self._tokenizer = None
        self._model = None

    def _load_model(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self._tokenizer.pad_token_id is None and self._tokenizer.eos_token_id is not None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

        if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
            model_kwargs: Dict[str, Any] = {"device_map": {"": 1}}
        else:
            model_kwargs = {"device_map": "auto"}

        if self.load_in_4bit and torch.cuda.is_available():
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        elif torch.cuda.is_available():
            model_kwargs["torch_dtype"] = torch.float16

        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, **model_kwargs)
        self._model.eval()

    def _format_chat_prompt(self, prompt: str, system_prompt: Optional[str]) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        if hasattr(self._tokenizer, "apply_chat_template") and getattr(
            self._tokenizer, "chat_template", None
        ):
            try:
                return self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.enable_thinking,
                )
            except TypeError:
                return self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        return f"{system_prompt}\n\n{prompt}" if system_prompt else prompt

    def generate_with_stats(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate text and return exact token counts and wall-clock latency (ms)."""
        sys_p = self.system_prompt if system_prompt is None else system_prompt
        t0 = time.perf_counter()

        if self._generate_fn is not None:
            raw_text = str(self._generate_fn(prompt))
            clean_text = _clean_generated_text(raw_text)
            p_tok = len(prompt.split())
            c_tok = len(clean_text.split())
            return {
                "text": clean_text,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
            }

        import torch

        self._load_model()
        formatted = self._format_chat_prompt(prompt, sys_p)
        inputs = self._tokenizer(
            formatted,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        ).to(self._model.device)
        prompt_tokens = int(inputs["input_ids"].shape[-1])

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "pad_token_id": self._tokenizer.pad_token_id,
        }
        if self.do_sample:
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = self.top_p

        with torch.inference_mode():
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        new_ids = output_ids[0][prompt_tokens:]
        completion_tokens = int(new_ids.shape[-1])
        raw_text = self._tokenizer.decode(new_ids, skip_special_tokens=True)
        clean_text = _clean_generated_text(raw_text)

        del inputs, output_ids

        return {
            "text": clean_text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
        }

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Convenience wrapper returning generated answer text only."""
        return self.generate_with_stats(prompt, system_prompt=system_prompt)["text"]