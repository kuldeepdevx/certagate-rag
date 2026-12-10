from pathlib import Path
from src.web.search_cache import WebSearchCache


def test_web_search_cache_roundtrip(tmp_path: Path):
    db_file = tmp_path / "web_cache.db"
    cache = WebSearchCache(db_path=str(db_file), max_results=3)

    assert cache.get_cached("What is CertaGate-RAG?") is None

    sample_results = [
        {
            "title": "Test Article",
            "url": "https://en.wikipedia.org/wiki/Test",
            "domain": cache._extract_domain("https://en.wikipedia.org/wiki/Test"),
            "snippet": "Test snippet",
            "text": "Full clean test text",
            "timestamp": "2026-01-15",
            "source": "web_ddgs",
        }
    ]
    cache.set_cached("What is CertaGate-RAG?", sample_results)

    # Case-insensitive and whitespace-trimmed lookup
    loaded = cache.get_cached("  what is certagate-rag?  ")
    assert loaded is not None
    assert len(loaded) == 1
    assert loaded[0]["domain"] == "en.wikipedia.org"
    assert loaded[0]["timestamp"] == "2026-01-15"