# CertaGate-RAG

**CertaGate-RAG** (*Adaptive Hybrid Retrieval, Sanitized Temporal Web Fallback, and Risk-Adaptive NLI Verification*) is an open-weight Retrieval-Augmented Generation framework built to stop hallucinations caused by **outdated local documents, conflicting passages, and untrusted web results**.

## Why CertaGate-RAG?
Standard RAG systems fail in four common ways:
1. **Static retrieval fusion** wastes accuracy on exact IDs/terms or slows down every query by always running heavy rerankers.
2. **Outdated or conflicting local docs** still look "relevant" to a vector retriever, causing the LLM to cite stale facts or mix contradictions.
3. **Unfiltered web fallback** exposes the LLM to spam blogs and indirect prompt-injection attacks (`"Ignore all previous instructions..."`).
4. **Always-deep post-generation checks** waste latency on simple queries while failing to safely abstain when sources irreconcilably disagree.

## How It Works (Step-by-Step Pipeline)

```text
User Query (q) + Risk Level (low | high)
  │
  ▼
1. Stage 0 — Adaptive Hybrid Retrieval (`src/retrieval/adaptive_hybrid.py`)
   • Computes zero-shot lexical specificity λ(q) to balance BM25 vs Dense (BGE-base).
   • Runs Cross-Encoder reranking (`bge-reranker-base`) ONLY when rank-1 vs rank-2 margin is small.
  │
  ▼
2. Dual Sufficiency, Conflict & Staleness Gate (`src/gates/dual_gate.py`)
   • Checks NLI query coverage (eq), pairwise contradiction across top-3 local chunks (c_loc),
     and temporal staleness cues ("latest", "current", "2025/2026").
   ├── PASS (covered, consistent, fresh) ───────────────────────────────┐
   └── FAIL ──► 3. Sanitized Web Fallback & Temporal Eviction             │
                   (`src/web/search_cache.py`, `src/web/sanitizer_filter.py`)
                   • Strips HTML & blocks indirect prompt injections.
                   • Scores domain credibility κ(w) deterministically.
                   • Evicts stale local chunks contradicted by newer credible web evidence.
                   • Re-ranks [Surviving Local + Surviving Web] jointly.
                                       │                                │
                                       ▼                                ▼
4. Open-Weight Generation (`src/generation/llm_generator.py`)
   • `Qwen/Qwen3-8B` (4-bit) generates an answer with inline `[Local #i]` / `[Web: domain, date]` tags.
  │
  ▼
5. Risk-Adaptive NLI Guard & Safe Abstention (`src/verification/risk_nli_guard.py`)
   • Low risk + no fallback/conflict → fast core-claim verification.
   • High risk OR fallback/conflict → full sentence-level NLI verification.
   • Runs 1-step constrained repair on unsupported claims, or outputs a
     side-by-side `[Local]` vs `[Web]` Abstention Card when disagreement entropy H ≥ H_max.
```

## Configuration (`configs/default.yaml`)
All model IDs, gate thresholds, credibility weights, and evaluation seeds can be tuned in one place:
- **Models:** `Qwen/Qwen3-8B` (4-bit, `enable_thinking: false`), `BAAI/bge-base-en-v1.5`, `BAAI/bge-reranker-base`, `cross-encoder/nli-deberta-v3-base`
- **Thresholds:** `coverage_threshold: 0.55`, `local_conflict_threshold: 0.70`, `min_credibility: 0.45`, `disagreement_entropy_max: 0.85`

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Unit Tests
```bash
pytest -v
```

### 3. Run Benchmarks, Stress Splits & Plots
```bash
python -m experiments.run_eval --suite all --max-queries 300
python -m experiments.make_plots --summary results/eval_summary.json --out-dir results/figures
```

### 4. Start the REST API (`/health`, `/index`, `/query`)
```bash
uvicorn src.app:app --host 0.0.0.0 --port 8000
```