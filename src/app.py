from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.pipeline import CertaGateRAG


app = FastAPI(title="CertaGate-RAG API", version="1.0.0")
_PIPELINE: Optional[CertaGateRAG] = None
_LOCK = threading.RLock()


def get_pipeline() -> CertaGateRAG:
    global _PIPELINE
    with _LOCK:
        if _PIPELINE is None:
            cfg_path = os.environ.get("CERTAGATE_CONFIG", "configs/default.yaml")
            _PIPELINE = CertaGateRAG.from_config(cfg_path)
        return _PIPELINE


class PassageInput(BaseModel):
    doc_id: str = Field(..., min_length=1)
    title: str = ""
    text: str = Field(..., min_length=1)
    timestamp: Optional[str] = None
    source: str = "local"


class IndexRequest(BaseModel):
    passages: List[PassageInput] = Field(..., min_length=1)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    risk_level: str = Field(default="low", pattern="^(low|high)$")
    top_k: Optional[int] = Field(default=None, ge=1, le=20)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "certagate-rag"}


@app.post("/index")
def index_passages(req: IndexRequest) -> Dict[str, Any]:
    clean_passages = [
        p.model_dump() for p in req.passages if p.doc_id.strip() and p.text.strip()
    ]
    if not clean_passages:
        raise HTTPException(status_code=422, detail="At least one non-empty passage is required.")
    with _LOCK:
        rag = get_pipeline()
        rag.index(clean_passages)
    return {"status": "indexed", "count": len(clean_passages)}


@app.post("/query")
def query_rag(req: QueryRequest) -> Dict[str, Any]:
    clean_query = req.query.strip()
    if not clean_query:
        raise HTTPException(status_code=422, detail="Query must be non-empty.")
    with _LOCK:
        rag = get_pipeline()
        if not rag.retriever.passages:
            raise HTTPException(status_code=400, detail="No passages indexed. Call /index first.")
        return rag.run(query=clean_query, risk_level=req.risk_level, top_k=req.top_k)
