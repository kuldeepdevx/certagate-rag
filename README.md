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
   • Checks query coverage (eq), bidirectional pairwise contradiction across top-3 local chunks (c_loc),
     and temporal staleness cues / stale archive timestamps (`ts <= reference_year - 4`).
   ├── PASS (covered, consistent, fresh) ───────────────────────────────┐
   └── FAIL ──► 3. Sanitized Web Fallback & Temporal Eviction             │
                   (`src/web/search_cache.py`, `src/web/sanitizer_filter.py`)
                   • Strips HTML & blocks indirect prompt injections across raw/inline/unescaped views.
                   • Scores domain credibility κ_web(w) deterministically using YAML trust lists.
                   • Evicts stale local chunks contradicted by newer credible web evidence.
                   • Re-ranks [Surviving Local + Surviving Web] jointly.
                                       │                                │
                                       ▼                                ▼
4. Open-Weight Generation (`src/generation/llm_generator.py`)
   • Hardware-portable runtime (`src/runtime.py`) loads `Qwen/Qwen3-8B` (pinned 4-bit FP16 in `default.yaml`)
     with concise short-span prompting and dynamic citation rules (`[Local #i]` / `[Web: domain, date]`).
  │
  ▼
5. Risk-Adaptive NLI Guard & Safe Abstention (`src/verification/risk_nli_guard.py`)
   • Low risk + no fallback/conflict → fast core-claim verification.
   • High risk OR fallback/conflict → full sentence-level NLI verification.
   • Runs 1-step constrained repair on unsupported/contradicted claims, or outputs a
     clean side-by-side `[Local]` vs `[Web]` Abstention Card when disagreement entropy H ≥ H_max.
```

## Configuration (`configs/`)
All configs load through `src/config.py` with recursive `base_config` deep-merge and invariant validation:
- `configs/default.yaml` — Primary reproducible IEEE configuration (`coverage_threshold: 0.45`, `local_conflict_threshold: 0.70`, `min_credibility: 0.45`, `supersession_contradict_threshold: 0.60`, `faithfulness_threshold: 0.30`, `contradict_threshold: 0.65`, `disagreement_entropy_max: 0.85`, `max_new_tokens: 128`, `runtime.quantization: "4bit"`, `runtime.dtype: "fp16"`, `temporal.reference_year: 2026`).
- `configs/ablations/` — Leave-one-out presets: `wo_stage0.yaml`, `wo_gate.yaml`, `wo_web_filter.yaml`, `wo_nli_guard.yaml`.
- `configs/backbones/` — Generator backbone presets: `qwen3_8b.yaml`, `qwen25_7b.yaml`, `llama31_8b.yaml`.

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Unit Tests
```bash
pytest -v
```

### 3. Run Benchmarks, Ablations, Risk Sensitivity & Plots
```bash
# Main multi-seed evaluation (includes untimed CUDA warmup, Holm-Bonferroni CIs, cue/conflict slices)
python -m experiments.run_eval --suite all --max-queries 100 --seeds 42 123 456

# Fast risk-policy sensitivity check (writes isolated eval_summary_risklow_sys_certagate_rag.json; presets isolate results/{ablations,backbones}/<name>)
python -m experiments.run_eval --suite stress --systems certagate_rag --risk-override low --max-queries 50 --seeds 42

# Offline zero-GPU re-scorer for saved JSONL checkpoints (raw vs canonical short-entity EM/F1 & hallucinated citations)
python -m experiments.rescore_jsonl results/checkpoints

# Publication plots (outcome breakdowns, staggered Pareto frontier, ablations, Risk-Coverage/AURC)
python -m experiments.make_plots --summary results/eval_summary.json --out-dir results/figures
```

### 4. Start the REST API (`/health`, `/index`, `/query`)
```bash
CERTAGATE_CONFIG=configs/default.yaml uvicorn src.app:app --host 0.0.0.0 --port 8000
```
