from __future__ import annotations

from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.pipeline import CertaGateRAG


app = FastAPI(title="CertaGate-RAG API", version="1.0.0")
_PIPELINE: Optional[CertaGateRAG] = None


def get_pipeline() -> CertaGateRAG:
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = CertaGateRAG.from_config("configs/default.yaml")
    return _PIPELINE


class PassageInput(BaseModel):
    doc_id: str
    title: str = ""
    text: str
    timestamp: Optional[str] = None
    source: str = "local"


class IndexRequest(BaseModel):
    passages: List[PassageInput]


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    risk_level: str = Field(default="low", pattern="^(low|high)$")
    top_k: Optional[int] = Field(default=None, ge=1, le=20)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "certagate-rag"}


@app.post("/index")
def index_passages(req: IndexRequest) -> Dict[str, Any]:
    rag = get_pipeline()
    rag.index([p.model_dump() for p in req.passages])
    return {"status": "indexed", "count": len(req.passages)}


@app.post("/query")
def query_rag(req: QueryRequest) -> Dict[str, Any]:
    rag = get_pipeline()
    if not rag.retriever.passages:
        raise HTTPException(status_code=400, detail="No passages indexed. Call /index first.")
    return rag.run(query=req.query, risk_level=req.risk_level, top_k=req.top_k)