from __future__ import annotations

from typing import Any, Dict, Optional


def resolve_device(requested: str = "auto") -> str:
    """Resolve hardware-portable device string: 'cuda:0', 'mps', or 'cpu'."""
    req = str(requested or "auto").lower().strip()
    import torch

    if req == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if req == "cuda":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if req == "mps":
        return "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"
    return "cpu"


def resolve_dtype(requested: str = "auto", device: str = "cpu") -> Any:
    """Resolve PyTorch dtype from YAML string safely for the target device."""
    import torch

    req = str(requested or "auto").lower().strip()
    if device == "cpu":
        return torch.float32
    if req == "fp32":
        return torch.float32
    if req == "bf16":
        if device.startswith("cuda") and getattr(torch.cuda, "is_bf16_supported", lambda: False)():
            return torch.bfloat16
        return torch.float16
    if req == "fp16":
        return torch.float16
    # auto
    if device.startswith("cuda") and getattr(torch.cuda, "is_bf16_supported", lambda: False)():
        return torch.bfloat16
    return torch.float16


def resolve_quantization(requested: str = "auto", device: str = "cpu") -> str:
    """Resolve quantization mode: '4bit', '8bit', or 'none' (bitsandbytes requires CUDA)."""
    req = str(requested or "auto").lower().strip()
    if not device.startswith("cuda"):
        return "none"
    if req == "auto":
        return "4bit"
    if req in ("4bit", "8bit", "none"):
        return req
    return "none"


def resolve_device_map(device: str = "cpu") -> Any:
    """Return multi-GPU-friendly device_map for Hugging Face CausalLM loading."""
    import torch

    if device.startswith("cuda"):
        if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
            return {"": 1}
        return "auto"
    if device == "mps":
        return {"": "mps"}
    return {"": "cpu"}


def resolve_max_input_tokens(configured_max: int, tokenizer: Any) -> int:
    """Clamp configured max_input_tokens to the tokenizer's real model_max_length."""
    cfg_val = max(128, int(configured_max))
    tok_max: Optional[int] = getattr(tokenizer, "model_max_length", None)
    if isinstance(tok_max, int) and 128 <= tok_max < 1_000_000:
        return min(cfg_val, tok_max)
    return cfg_val


def build_bnb_quant_config(quant_mode: str, compute_dtype: Any) -> Optional[Any]:
    """Build BitsAndBytesConfig lazily for 4-bit/8-bit CUDA loading."""
    if quant_mode not in ("4bit", "8bit"):
        return None
    from transformers import BitsAndBytesConfig

    if quant_mode == "4bit":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    return BitsAndBytesConfig(load_in_8bit=True)


def runtime_summary(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return resolved runtime parameters without triggering model downloads."""
    rt = cfg.get("runtime", {})
    dev = resolve_device(rt.get("device", "auto"))
    quant = resolve_quantization(rt.get("quantization", "auto"), dev)
    return {
        "device": dev,
        "dtype": str(rt.get("dtype", "auto")),
        "quantization": quant,
        "max_input_tokens": int(rt.get("max_input_tokens", 4096)),
        "embed_batch_size": int(rt.get("embed_batch_size", 256)),
        "rerank_batch_size": int(rt.get("rerank_batch_size", 64)),
    }
