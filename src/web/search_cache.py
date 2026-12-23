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

    def __init__(
        self,
        db_path: str = "data/cache/web_cache.db",
        max_results: int = 5,
        ttl_sec: float = 7 * 86400.0,
    ):
        self.db_path = Path(db_path)
        self.max_results = max_results
        self.ttl_sec = ttl_sec
        self._db_ready = False

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(self.db_path)

    def _ensure_db(self) -> None:
        if self._db_ready:
            return
        self._init_db()
        self._db_ready = True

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

    def _cache_key(self, query: str, fetch_full_text: Optional[bool] = None) -> str:
        norm = " ".join(query.strip().lower().split())
        if not norm:
            return ""
        if fetch_full_text is None:
            return norm
        return f"{norm}||k={self.max_results}||full={int(fetch_full_text)}"

    def get_cached(self, query: str, fetch_full_text: Optional[bool] = None) -> Optional[List[Dict[str, Any]]]:
        key = self._cache_key(query, fetch_full_text=fetch_full_text)
        if not key:
            return None
        self._ensure_db()
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT results_json, created_at FROM search_cache WHERE query = ?",
                (key,),
            ).fetchone()
            if row is None and fetch_full_text is not None:
                row = conn.execute(
                    "SELECT results_json, created_at FROM search_cache WHERE query = ?",
                    (self._cache_key(query, fetch_full_text=None),),
                ).fetchone()
        if row is None:
            return None
        results_json, created_at = row[0], float(row[1])
        if self.ttl_sec > 0 and (time.time() - created_at) > self.ttl_sec:
            return None
        parsed = json.loads(results_json)
        return parsed if parsed else None

    def set_cached(
        self,
        query: str,
        results: List[Dict[str, Any]],
        fetch_full_text: Optional[bool] = None,
    ) -> None:
        if not results or not query.strip():
            return
        self._ensure_db()
        key = self._cache_key(query, fetch_full_text=fetch_full_text)
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO search_cache (query, results_json, created_at)
                    VALUES (?, ?, ?)
                    """,
                    (key, json.dumps(results), time.time()),
                )

    @staticmethod
    def _extract_domain(url: Any) -> str:
        try:
            url_str = str(url or "").strip()
            if not url_str:
                return ""
            return str(urlparse(url_str).netloc or "").lower()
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
            executor.shutdown(wait=False, cancel_futures=True)
            return res
        except (FuturesTimeoutError, Exception):
            executor.shutdown(wait=False, cancel_futures=True)
            return "", None

    def search(
        self,
        query: str,
        fetch_full_text: bool = True,
        delay_sec: float = 0.1,
        max_retries: int = 2,
    ) -> List[Dict[str, Any]]:
        """Return cached web results or fetch fresh ones via ddgs with backoff."""
        if not query or not query.strip():
            return []
        cached = self.get_cached(query, fetch_full_text=fetch_full_text)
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
            url = str(item.get("href") or "").strip()
            snippet = str(item.get("body") or "")
            title = str(item.get("title") or "")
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

        if search_succeeded and raw_results:
            self.set_cached(query, raw_results, fetch_full_text=fetch_full_text)
        return raw_results