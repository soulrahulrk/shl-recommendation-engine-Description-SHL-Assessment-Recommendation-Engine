"""SHL API and browser client. Run with python -m uvicorn api:app."""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

import shl_service as service

ROOT = Path(__file__).resolve().parent
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.catalog()
    app.state.index = app.state.reranker = None
    if os.environ.get("SHL_SEMANTIC") == "1":
        try:
            from src.vector_store import SHLVectorStore

            index = SHLVectorStore(data_dir=str(service.DATA_DIR))
            index.build_index(["catalog_enriched.json"])
            app.state.index = index
        except (ImportError, OSError, ValueError, RuntimeError, TypeError):
            log.warning("Semantic retrieval unavailable. Using the catalog ranker.")
    if os.environ.get("SHL_RERANK") == "1":
        try:
            from llm.rerank import LLMReranker

            app.state.reranker = LLMReranker()
        except (ImportError, OSError, ValueError, RuntimeError, TypeError):
            log.warning("Optional reranking unavailable. Using retrieval scores.")
    yield


app = FastAPI(title="SHL Assessment Recommender", version="2.0", lifespan=lifespan)
app.state.index = app.state.reranker = None
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class RecommendRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=service.MAX_QUERY)
    limit: int = Field(default=10, ge=1, le=10)
    max_duration: int | None = Field(default=None, ge=1, le=600)
    remote_only: bool = False
    adaptive_only: bool = False
    test_type: str | None = Field(default=None, max_length=80)


class AssessmentResponse(BaseModel):
    url: str
    adaptive_support: str
    description: str
    duration: int | None
    remote_support: str
    test_type: list[str]
    name: str


class RecommendResponse(BaseModel):
    recommended_assessments: list[AssessmentResponse]


@app.get("/", include_in_schema=False)
@app.get("/finder", include_in_schema=False)
def finder():
    return FileResponse(ROOT / "browser-demo" / "index.html")


@app.get("/health")
def health_check():
    semantic = app.state.index is not None
    return {
        **service.health(),
        "mode": "semantic" if semantic else "catalog",
        "vector_store_loaded": semantic,
        "llm_available": app.state.reranker is not None,
    }


@app.post("/recommend", response_model=RecommendResponse)
def recommend(request: RecommendRequest):
    try:
        records = service.recommend(
            **request.model_dump(), vector_store=app.state.index, reranker=app.state.reranker
        )
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    return {"recommended_assessments": records}


@app.get("/assessments")
def list_assessments(limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0)):
    rows = service.catalog()
    return {
        "total": len(rows),
        "limit": limit,
        "offset": offset,
        "assessments": rows[offset : offset + limit],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
