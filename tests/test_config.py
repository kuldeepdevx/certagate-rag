from pathlib import Path
import yaml


def test_default_config_valid():
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    assert cfg_path.exists(), "configs/default.yaml is missing"

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert cfg["project"]["name"] == "CertaGate-RAG"
    assert 0.0 < cfg["gates"]["coverage_threshold"] < 1.0
    assert 0.0 < cfg["gates"]["local_conflict_threshold"] < 1.0
    assert 0.0 < cfg["web_filter"]["supersession_contradict_threshold"] < 1.0

    weights = cfg["web_filter"]["weights"]
    assert abs(sum(weights.values()) - 1.0) < 1e-6