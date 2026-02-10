from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .config import Config
from .pipeline import run_pipeline


app = FastAPI(
    title="sentinel-agents API",
    version="0.1.0",
    description="Multi-agent retrieval QA over local docs (PyTorch bi-encoder).",
)

# Global config + simple in-memory cache so we don't rebuild every request
CFG = Config()
CACHE: Dict[str, Any] = {
    "last_ingest_time": None,
    "last_docs_dir": None,
}

def _exists(path: str) -> bool:
    try:
        return os.path.exists(path)
    except Exception:
        return False


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    docs_dir: str = Field(default="data/docs")
    top_k: Optional[int] = Field(default=None, ge=1, le=10)
    rebuild_index: bool = Field(default=False)


class Citation(BaseModel):
    doc_id: str
    chunk_id: str
    score: float


class AskResponse(BaseModel):
    ok: bool
    question: str
    answer: str
    citations: List[Citation]
    artifacts: Dict[str, str]
    notes: str = ""


class IngestRequest(BaseModel):
    docs_dir: str = Field(default="data/docs")
    question_for_smoke_test: str = Field(default="What is this repository about?")


class IngestResponse(BaseModel):
    ok: bool
    docs_dir: str
    notes: str
    artifacts: Dict[str, str]


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "service": "sentinel-agents",
        "artifacts_present": {
            "chunks": _exists(CFG.chunks_path),
            "pairs": _exists(CFG.train_pairs_path),
            "model": _exists(CFG.model_path),
            "index": _exists(CFG.index_path),
        },
    }


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest) -> IngestResponse:
    """
    Ingest docs, train model, build index once.
    We run the full pipeline with a smoke-test question.
    """
    res = run_pipeline(req.docs_dir, req.question_for_smoke_test, force_rebuild_index=True)

    CACHE["last_ingest_time"] = time.time()
    CACHE["last_docs_dir"] = req.docs_dir

    return IngestResponse(
        ok=bool(res.get("ok", False)),
        docs_dir=req.docs_dir,
        notes=str(res.get("notes") or res.get("error") or ""),
        artifacts={k: str(v) for k, v in res.get("artifacts", {}).items()},
    )


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    """
    Answer a question over docs.
    - If artifacts already exist, you can skip rebuild (fast).
    - If you updated docs, call /ingest or set rebuild_index=true.
    """
    # allow overriding top_k at runtime
    if req.top_k is not None:
        object.__setattr__(CFG, "top_k", req.top_k)  # type: ignore

    # Decide whether to rebuild
    force = bool(req.rebuild_index)

    # If user points to a different docs_dir than last ingest, force rebuild for safety
    if CACHE.get("last_docs_dir") is not None and CACHE["last_docs_dir"] != req.docs_dir:
        force = True

    # If no artifacts exist yet, force rebuild
    if not (_exists(CFG.model_path) and _exists(CFG.index_path) and _exists(CFG.chunks_path)):
        force = True

    res = run_pipeline(req.docs_dir, req.question, force_rebuild_index=force)

    hits = res.get("retrieval_preview", []) or []
    citations = [
        Citation(doc_id=h["doc_id"], chunk_id=h["chunk_id"], score=float(h["score"]))
        for h in hits
    ]

    return AskResponse(
        ok=bool(res.get("ok", False)),
        question=req.question,
        answer=str(res.get("final_answer", "")),
        citations=citations,
        artifacts={k: str(v) for k, v in res.get("artifacts", {}).items()},
        notes=str(res.get("notes") or res.get("error") or ""),
    )
