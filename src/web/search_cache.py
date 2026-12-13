from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse


class WebSearchCache:
    """SQLite-backed free web search and clean-text extractor (ddgs + trafilatura)."""

    def __init__(self, db_path: str = "data/cache/web_cache.db", max_results: int = 5):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_results = max_results
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS search_cache (
                        query TEXT PRIMARY KEY,
                        results_json TEXT NOT NULL,
                        created_at REAL NOT NULL
                    )
                    """
                )

    def get_cached(self, query: str) -> Optional[List[Dict[str, Any]]]:
        norm_q = query.strip().lower()
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT results_json FROM search_cache WHERE query = ?",
                (norm_q,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def set_cached(self, query: str, results: List[Dict[str, Any]]) -> None:
        norm_q = query.strip().lower()
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO search_cache (query, results_json, created_at)
                    VALUES (?, ?, ?)
                    """,
                    (norm_q, json.dumps(results), time.time()),
                )

    @staticmethod
    def _extract_domain(url: str) -> str:
        try:
            return urlparse(url).netloc.lower()
        except Exception:
            return ""

    @staticmethod
    def _fetch_clean_page(url: str, timeout_sec: float = 5.0) -> tuple[str, Optional[str]]:
        """Fetch full text and publication date using trafilatura with strict timeout."""
        def _download_and_extract() -> tuple[str, Optional[str]]:
            import trafilatura

            downloaded = trafilatura.fetch_url(url)
            if not downloaded:
                return "", None
            meta = trafilatura.extract_metadata(downloaded)
            pub_date = meta.date if meta and getattr(meta, "date", None) else None
            text = trafilatura.extract(downloaded, include_comments=False, include_tables=True) or ""
            return text[:4000], pub_date

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(_download_and_extract)
        try:
            res = future.result(timeout=timeout_sec)
            executor.shutdown(wait=False)
            return res
        except (FuturesTimeoutError, Exception):
            executor.shutdown(wait=False)
            return "", None

    def search(
        self,
        query: str,
        fetch_full_text: bool = True,
        delay_sec: float = 0.1,
        max_retries: int = 2,
    ) -> List[Dict[str, Any]]:
        """Return cached web results or fetch fresh ones via ddgs with backoff."""
        cached = self.get_cached(query)
        if cached is not None:
            return cached

        from ddgs import DDGS

        raw_items: List[Dict[str, Any]] = []
        search_succeeded = False
        for attempt in range(max_retries):
            try:
                with DDGS() as ddgs:
                    raw_items = list(ddgs.text(query, max_results=self.max_results))
                search_succeeded = True
                break
            except Exception:
                if attempt < max_retries - 1:
                    time.sleep((2 ** attempt) + delay_sec)

        raw_results: List[Dict[str, Any]] = []
        for item in raw_items:
            url = item.get("href", "")
            snippet = item.get("body", "")
            title = item.get("title", "")
            full_text, pub_date = ("", None)
            if fetch_full_text and url:
                full_text, pub_date = self._fetch_clean_page(url)
                if delay_sec > 0:
                    time.sleep(delay_sec)

            raw_results.append({
                "title": title,
                "url": url,
                "domain": self._extract_domain(url),
                "snippet": snippet,
                "text": full_text if full_text else snippet,
                "timestamp": pub_date,
                "source": "web_ddgs",
            })

        if search_succeeded:
            self.set_cached(query, raw_results)
        return raw_results