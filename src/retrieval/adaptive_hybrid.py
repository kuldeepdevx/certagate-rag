from __future__ import annotations

import inspect
import math
import re
from typing import Any, Callable, Dict, List, Optional
import numpy as np
from src.verification.nli_utils import passage_text


BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._\-][A-Za-z0-9]+)*")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _minmax_norm(scores: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return scores
    if scores.size == 1:
        return np.asarray([1.0 if float(scores[0]) > 0.0 else 0.0], dtype=np.float32)
    min_s = float(scores.min())
    max_s = float(scores.max())
    if max_s - min_s < 1e-9:
        return np.zeros_like(scores, dtype=np.float32)
    return ((scores - min_s) / (max_s - min_s)).astype(np.float32)


class AdaptiveHybridRetriever:
    """Stage 0: Zero-shot adaptive hybrid retrieval (BM25 + Dense) with conditional reranking."""

    def __init__(
        self,
        embedder_id: str = "BAAI/bge-base-en-v1.5",
        reranker_id: str = "BAAI/bge-reranker-base",
        reranker_max_length: int = 512,
        rerank_margin_threshold: float = 0.08,
        alpha_slope: float = 2.0,
        alpha_bias: float = -0.5,
        embed_batch_size: int = 256,
        rerank_batch_size: int = 64,
        device: str = "auto",
        dtype: str = "fp16",
        embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
        rerank_fn: Optional[Callable[[str, List[str]], List[float]]] = None,
    ):
        self.embedder_id = embedder_id
        self.reranker_id = reranker_id
        self.reranker_max_length = reranker_max_length
        self.rerank_margin_threshold = rerank_margin_threshold
        self.alpha_slope = alpha_slope
        self.alpha_bias = alpha_bias
        self.embed_batch_size = embed_batch_size
        self.rerank_batch_size = rerank_batch_size
        self.device = device
        self.dtype = dtype

        self._embed_fn = embed_fn
        self._rerank_fn = rerank_fn
        self._embedder = None
        self._reranker = None

        self.passages: List[Dict[str, Any]] = []
        self._doc_vecs: Optional[np.ndarray] = None
        self._bm25 = None
        self._faiss_index = None

    def _get_embeddings(self, texts: List[str], is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        if self._embed_fn is not None:
            vecs = np.asarray(self._embed_fn(texts), dtype=np.float32)
        else:
            if self._embedder is None:
                import torch
                from sentence_transformers import SentenceTransformer
                from src.runtime import resolve_device, resolve_dtype

                dev = resolve_device(self.device)
                dt = resolve_dtype(self.dtype, dev)
                self._embedder = SentenceTransformer(self.embedder_id, device=dev)
                if dev.startswith("cuda") and dt == torch.float16:
                    self._embedder.half()
                elif dev.startswith("cuda") and dt == torch.bfloat16:
                    self._embedder.bfloat16()

            encode_inputs = texts
            if is_query and "bge" in self.embedder_id.lower():
                encode_inputs = [f"{BGE_QUERY_PREFIX}{t}" for t in texts]

            vecs = self._embedder.encode(
                encode_inputs,
                batch_size=self.embed_batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)

        vecs = np.atleast_2d(vecs)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms < 1e-9, 1.0, norms)
        return (vecs / norms).astype(np.float32)

    def score_relevance(self, query: str, texts: List[str]) -> List[float]:
        """Public Cross-Encoder relevance scorer returning probabilities in [0, 1]."""
        if not texts:
            return []
        if self._rerank_fn is not None:
            return [float(s) for s in self._rerank_fn(query, texts)]
        if self._reranker is None:
            import torch
            from sentence_transformers import CrossEncoder
            from src.runtime import resolve_device, resolve_dtype

            dev = resolve_device(self.device)
            dt = resolve_dtype(self.dtype, dev)
            ce_kwargs: Dict[str, Any] = {
                "max_length": self.reranker_max_length,
                "device": dev,
            }
            init_params = inspect.signature(CrossEncoder.__init__).parameters
            if "activation_fn" in init_params:
                ce_kwargs["activation_fn"] = torch.nn.Sigmoid()
            elif "default_activation_function" in init_params:
                ce_kwargs["default_activation_function"] = torch.nn.Sigmoid()
            self._reranker = CrossEncoder(self.reranker_id, **ce_kwargs)
            if dev.startswith("cuda") and dt == torch.float16:
                self._reranker.model.half()
            elif dev.startswith("cuda") and dt == torch.bfloat16:
                self._reranker.model.bfloat16()
        pairs = [(query, t) for t in texts]
        scores = self._reranker.predict(pairs, batch_size=self.rerank_batch_size, show_progress_bar=False)
        return [float(s) for s in scores]

    def _score_rerank(self, query: str, texts: List[str]) -> List[float]:
        """Backward-compatible alias for score_relevance()."""
        return self.score_relevance(query, texts)

    def index(self, passages: List[Dict[str, Any]]) -> None:
        """Build BM25 and FAISS dense index over passage dicts."""
        self.passages = list(passages)
        if not self.passages:
            self._bm25 = None
            self._faiss_index = None
            self._doc_vecs = None
            return

        from rank_bm25 import BM25Okapi
        import faiss

        full_texts = [passage_text(p) for p in self.passages]
        tokenized = [_tokenize(t) for t in full_texts]
        self._bm25 = BM25Okapi(tokenized)

        doc_vecs = self._get_embeddings(full_texts, is_query=False)
        self._doc_vecs = doc_vecs
        dim = doc_vecs.shape[1]
        self._faiss_index = faiss.IndexFlatIP(dim)
        self._faiss_index.add(doc_vecs)

    def compute_lexical_specificity(self, query: str) -> float:
        """Compute unsupervised lambda(q) in [0, 1] from IDF and entity/code density."""
        raw_tokens = _TOKEN_RE.findall(query)
        if not raw_tokens:
            return 0.0

        special_count = 0
        for idx, tok in enumerate(raw_tokens):
            has_digit_or_sym = any(c.isdigit() or c in "-_." for c in tok)
            is_upper_or_inner_cap = (len(tok) >= 2 and tok.isupper()) or (idx > 0 and tok[0].isupper())
            if has_digit_or_sym or is_upper_or_inner_cap:
                special_count += 1
        entity_ratio = special_count / len(raw_tokens)

        idf_norm = 0.5
        if self._bm25 is not None and getattr(self._bm25, "idf", None):
            pos_idfs = [max(0.0, float(v)) for v in self._bm25.idf.values()]
            max_possible = max(pos_idfs) if pos_idfs else 0.0
            if max_possible > 1e-9:
                idfs = [max(0.0, float(self._bm25.idf.get(tok.lower(), 0.0))) for tok in raw_tokens]
                mean_idf = sum(idfs) / len(idfs)
                idf_norm = min(1.0, max(0.0, mean_idf / max_possible))

        return float(min(1.0, max(0.0, 0.5 * entity_ratio + 0.5 * idf_norm)))

    def rerank_passages(
        self,
        query: str,
        passages: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Jointly rerank any list of passages (used in Stage 0 and Function 2)."""
        if not passages or top_k <= 0:
            return []
        texts = [passage_text(p) for p in passages]
        scores = self._score_rerank(query, texts)
        ranked = sorted(zip(passages, scores), key=lambda x: x[1], reverse=True)
        out: List[Dict[str, Any]] = []
        for p, s in ranked[:top_k]:
            item = dict(p)
            item["rerank_score"] = float(s)
            out.append(item)
        return out

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        top_n_candidates: int = 20,
        alpha_override: Optional[float] = None,
        force_rerank: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Run adaptive hybrid search with margin-gated cross-encoder reranking."""
        if not self.passages or self._bm25 is None or self._faiss_index is None or top_k <= 0:
            return {
                "results": [],
                "alpha": 0.5,
                "lambda_q": 0.0,
                "reranker_used": False,
                "margin": 0.0,
            }

        top_n_candidates = max(1, top_n_candidates)

        n_docs = len(self.passages)
        pool_k = min(n_docs, max(top_n_candidates * 5, 100))

        q_tokens = _tokenize(query)
        if n_docs == 1:
            overlap = float(len(set(q_tokens) & set(_tokenize(passage_text(self.passages[0])))))
            bm25_raw = np.asarray([overlap], dtype=np.float32)
        else:
            bm25_raw = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)
        top_bm25_idx = set(np.argsort(-bm25_raw)[:pool_k].tolist())

        q_vec = self._get_embeddings([query], is_query=True)
        sim_scores, sim_indices = self._faiss_index.search(q_vec, pool_k)
        dense_score_map: Dict[int, float] = {}
        for score, idx in zip(sim_scores[0], sim_indices[0]):
            if idx >= 0:
                dense_score_map[int(idx)] = float(score)

        pool_indices = sorted(top_bm25_idx | set(dense_score_map.keys()))
        pool_bm25 = np.asarray([bm25_raw[i] for i in pool_indices], dtype=np.float32)
        if self._doc_vecs is not None:
            pool_dense = np.asarray(
                [
                    dense_score_map[i]
                    if i in dense_score_map
                    else float(np.dot(self._doc_vecs[i], q_vec[0]))
                    for i in pool_indices
                ],
                dtype=np.float32,
            )
        else:
            fallback_min = min(dense_score_map.values()) if dense_score_map else 0.0
            pool_dense = np.asarray(
                [dense_score_map.get(i, fallback_min) for i in pool_indices], dtype=np.float32
            )

        lambda_q = self.compute_lexical_specificity(query)
        alpha = (
            float(alpha_override)
            if alpha_override is not None
            else _sigmoid(self.alpha_slope * lambda_q + self.alpha_bias)
        )

        bm25_norm = _minmax_norm(pool_bm25)
        if n_docs == 1 and pool_dense.size == 1:
            dense_norm = np.asarray([min(1.0, max(0.0, float(pool_dense[0])))], dtype=np.float32)
        else:
            dense_norm = _minmax_norm(pool_dense)
        hybrid_scores = alpha * bm25_norm + (1.0 - alpha) * dense_norm

        order = np.argsort(-hybrid_scores)[: min(top_n_candidates, len(pool_indices))]
        candidates: List[Dict[str, Any]] = []
        for pos in order:
            doc_idx = pool_indices[int(pos)]
            p = dict(self.passages[doc_idx])
            p["hybrid_score"] = float(hybrid_scores[int(pos)])
            p["bm25_score"] = float(bm25_norm[int(pos)])
            p["dense_score"] = float(dense_norm[int(pos)])
            candidates.append(p)

        margin = (
            candidates[0]["hybrid_score"] - candidates[1]["hybrid_score"]
            if len(candidates) >= 2
            else 1.0
        )

        if force_rerank is not None:
            should_rerank = force_rerank and len(candidates) > 1
        else:
            should_rerank = len(candidates) > 1 and margin < self.rerank_margin_threshold

        if should_rerank:
            final_results = self.rerank_passages(query, candidates, top_k=top_k)
            reranker_used = True
        else:
            final_results = candidates[:top_k]
            reranker_used = False

        return {
            "results": final_results,
            "alpha": float(alpha),
            "lambda_q": float(lambda_q),
            "reranker_used": reranker_used,
            "margin": float(margin),
        }