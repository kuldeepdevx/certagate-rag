from pathlib import Path
import pytest
import yaml

from src.config import compute_config_digest, load_config, resolve_reference_year, validate_config


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_default_config_valid():
    cfg_path = REPO_ROOT / "configs" / "default.yaml"
    assert cfg_path.exists(), "configs/default.yaml is missing"

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert cfg["project"]["name"] == "CertaGate-RAG"
    assert 0.0 < cfg["gates"]["coverage_threshold"] < 1.0
    assert 0.0 < cfg["gates"]["local_conflict_threshold"] < 1.0
    assert 0.0 < cfg["web_filter"]["supersession_contradict_threshold"] < 1.0

    weights = cfg["web_filter"]["weights"]
    assert abs(sum(weights.values()) - 1.0) < 1e-6

    # Ensure dead keys removed & reproducibility pins preserved
    assert "chunk_size" not in cfg["retrieval"]
    assert "chunk_overlap" not in cfg["retrieval"]
    assert "val_calibration_samples" not in cfg["evaluation"]
    assert cfg["runtime"]["quantization"] == "4bit"
    assert cfg["runtime"]["dtype"] == "fp16"
    assert cfg["temporal"]["reference_year"] == 2026


def test_ablation_and_backbone_configs_merge_and_validate():
    base = load_config(REPO_ROOT / "configs" / "default.yaml")
    base_digest = compute_config_digest(base)
    assert resolve_reference_year(base) == 2026
    assert isinstance(resolve_reference_year({"temporal": {"reference_year": None}}), int)

    seen_dirs = {base["evaluation"]["results_dir"]}
    assert base["evaluation"]["results_dir"] == "results"

    for rel in (
        "configs/ablations/wo_stage0.yaml",
        "configs/ablations/wo_gate.yaml",
        "configs/ablations/wo_web_filter.yaml",
        "configs/ablations/wo_nli_guard.yaml",
    ):
        merged = load_config(REPO_ROOT / rel)
        assert compute_config_digest(merged) != base_digest
        assert merged["gates"]["coverage_threshold"] == base["gates"]["coverage_threshold"]
        expected_dir = f"results/ablations/{Path(rel).stem}"
        assert merged["evaluation"]["results_dir"] == expected_dir
        assert expected_dir not in seen_dirs
        seen_dirs.add(expected_dir)

    wo_gate = load_config(REPO_ROOT / "configs" / "ablations" / "wo_gate.yaml")
    assert wo_gate["pipeline"]["enable_gate"] is False
    assert wo_gate["pipeline"]["gate_disabled_trigger_web"] is True

    for rel, expected_id in (
        ("configs/backbones/qwen3_8b.yaml", "Qwen/Qwen3-8B"),
        ("configs/backbones/qwen25_7b.yaml", "Qwen/Qwen2.5-7B-Instruct"),
        ("configs/backbones/llama31_8b.yaml", "meta-llama/Llama-3.1-8B-Instruct"),
    ):
        merged = load_config(REPO_ROOT / rel)
        assert merged["models"]["generator_id"] == expected_id
        expected_dir = f"results/backbones/{Path(rel).stem}"
        assert merged["evaluation"]["results_dir"] == expected_dir
        assert expected_dir not in seen_dirs
        seen_dirs.add(expected_dir)


def test_validate_config_rejects_bad_invariants():
    bad_sup = load_config(REPO_ROOT / "configs" / "default.yaml")
    bad_sup["web_filter"]["supersession_contradict_threshold"] = 0.80
    bad_sup["verification"]["contradict_threshold"] = 0.65
    with pytest.raises(ValueError):
        validate_config(bad_sup)

    bad_w = load_config(REPO_ROOT / "configs" / "default.yaml")
    bad_w["web_filter"]["weights"]["authority"] = 0.90
    with pytest.raises(ValueError):
        validate_config(bad_w)

    bad_fusion = load_config(REPO_ROOT / "configs" / "default.yaml")
    bad_fusion["retrieval"]["fusion_mode"] = "invalid"
    with pytest.raises(ValueError):
        validate_config(bad_fusion)

    bad_rrf_k = load_config(REPO_ROOT / "configs" / "default.yaml")
    bad_rrf_k["retrieval"]["rrf_k"] = 0
    with pytest.raises(ValueError):
        validate_config(bad_rrf_k)

    bad_rrf_float = load_config(REPO_ROOT / "configs" / "default.yaml")
    bad_rrf_float["retrieval"]["rrf_k"] = 60.5
    with pytest.raises(ValueError):
        validate_config(bad_rrf_float)

    bad_disagree = load_config(REPO_ROOT / "configs" / "default.yaml")
    bad_disagree["retrieval"]["disagree_alpha_min"] = 1.5
    with pytest.raises(ValueError):
        validate_config(bad_disagree)

    bad_margin = load_config(REPO_ROOT / "configs" / "default.yaml")
    bad_margin["retrieval"]["rerank_margin_threshold"] = -0.1
    with pytest.raises(ValueError):
        validate_config(bad_margin)
