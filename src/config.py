from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Set
import yaml


_VALID_DEVICES = frozenset({"auto", "cuda", "mps", "cpu"})
_VALID_DTYPES = frozenset({"auto", "bf16", "fp16", "fp32"})
_VALID_QUANTS = frozenset({"auto", "4bit", "8bit", "none"})
_VALID_FUSION_MODES = frozenset({"rrf", "linear"})


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if k == "base_config":
            continue
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def _load_yaml_recursive(path: Path, seen: Set[Path]) -> Dict[str, Any]:
    resolved = path.resolve()
    if resolved in seen:
        raise ValueError(f"Circular base_config reference detected: {resolved}")
    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {resolved}")
    seen.add(resolved)

    with open(resolved, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping: {resolved}")

    base_ref = raw.get("base_config")
    if not base_ref:
        return raw

    base_path = Path(str(base_ref))
    if not base_path.is_absolute():
        base_path = (resolved.parent / base_path).resolve()
        if not base_path.exists():
            # Fallback to repo-root relative path
            repo_rel = (Path(__file__).resolve().parents[1] / str(base_ref)).resolve()
            if repo_rel.exists():
                base_path = repo_rel
    base_cfg = _load_yaml_recursive(base_path, seen)
    return _deep_merge(base_cfg, raw)


def validate_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate critical numerical and runtime invariants on merged configuration."""
    g_cfg = cfg.get("gates", {})
    r_cfg = cfg.get("retrieval", {})
    w_cfg = cfg.get("web_filter", {})
    v_cfg = cfg.get("verification", {})
    rt_cfg = cfg.get("runtime", {})

    cov = float(g_cfg.get("coverage_threshold", 0.45))
    loc_c = float(g_cfg.get("local_conflict_threshold", 0.70))
    sup_c = float(w_cfg.get("supersession_contradict_threshold", 0.60))
    ver_c = float(v_cfg.get("contradict_threshold", 0.65))
    min_cred = float(w_cfg.get("min_credibility", 0.45))
    high_cred = float(w_cfg.get("high_credibility", 0.70))

    if not (0.0 < cov < 1.0):
        raise ValueError(f"gates.coverage_threshold must be in (0, 1), got {cov}")
    if not (0.0 < loc_c < 1.0):
        raise ValueError(f"gates.local_conflict_threshold must be in (0, 1), got {loc_c}")
    if not (0.0 < sup_c < 1.0):
        raise ValueError(f"web_filter.supersession_contradict_threshold must be in (0, 1), got {sup_c}")
    if sup_c > ver_c:
        raise ValueError(
            f"web_filter.supersession_contradict_threshold ({sup_c}) must be <= "
            f"verification.contradict_threshold ({ver_c})"
        )
    if min_cred > high_cred:
        raise ValueError(
            f"web_filter.min_credibility ({min_cred}) must be <= high_credibility ({high_cred})"
        )

    weights = w_cfg.get("weights", {})
    if weights:
        w_sum = sum(float(v) for v in weights.values())
        if abs(w_sum - 1.0) > 1e-6:
            raise ValueError(f"web_filter.weights must sum to 1.0, got {w_sum:.6f}")

    if r_cfg:
        f_mode = str(r_cfg.get("fusion_mode", "rrf")).lower().strip()
        if f_mode not in _VALID_FUSION_MODES:
            raise ValueError(
                f"retrieval.fusion_mode must be one of {sorted(_VALID_FUSION_MODES)}, got {f_mode!r}"
            )
        raw_rrf_k = r_cfg.get("rrf_k", 60)
        if isinstance(raw_rrf_k, bool) or not isinstance(raw_rrf_k, int) or raw_rrf_k < 1:
            raise ValueError(f"retrieval.rrf_k must be an integer >= 1, got {raw_rrf_k!r}")
        margin_t = float(r_cfg.get("rerank_margin_threshold", 0.15))
        if not (0.0 <= margin_t <= 1.0):
            raise ValueError(f"retrieval.rerank_margin_threshold must be in [0, 1], got {margin_t}")
        disagree_a = float(r_cfg.get("disagree_alpha_min", 0.40))
        if not (0.0 <= disagree_a <= 1.0):
            raise ValueError(f"retrieval.disagree_alpha_min must be in [0, 1], got {disagree_a}")

    if rt_cfg:
        dev = str(rt_cfg.get("device", "auto")).lower()
        dt = str(rt_cfg.get("dtype", "auto")).lower()
        qt = str(rt_cfg.get("quantization", "auto")).lower()
        if dev not in _VALID_DEVICES:
            raise ValueError(f"runtime.device must be one of {sorted(_VALID_DEVICES)}, got {dev!r}")
        if dt not in _VALID_DTYPES:
            raise ValueError(f"runtime.dtype must be one of {sorted(_VALID_DTYPES)}, got {dt!r}")
        if qt not in _VALID_QUANTS:
            raise ValueError(f"runtime.quantization must be one of {sorted(_VALID_QUANTS)}, got {qt!r}")

    return cfg


def load_config(config_path: str | Path = "configs/default.yaml") -> Dict[str, Any]:
    """Load YAML config with recursive base_config deep-merge and invariant validation."""
    cfg = _load_yaml_recursive(Path(config_path), set())
    return validate_config(cfg)


def compute_config_digest(cfg: Dict[str, Any]) -> str:
    """Compute deterministic 8-hex SHA-1 digest of the fully merged configuration."""
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()[:8]


def resolve_reference_year(cfg: Optional[Dict[str, Any]] = None) -> int:
    """Return pinned temporal.reference_year or current UTC year when None."""
    from datetime import datetime, timezone

    if cfg:
        raw = cfg.get("temporal", {}).get("reference_year")
        if raw is not None:
            return int(raw)
    return datetime.now(timezone.utc).year
