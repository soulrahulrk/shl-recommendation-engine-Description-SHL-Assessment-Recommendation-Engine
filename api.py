"""SHL API and browser client. Run with python -m uvicorn api:app."""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

import shl_service as service
from shl_service import rerank

ROOT = Path(__file__).resolve().parent
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.catalog()
    app.state.index = None
    if os.environ.get("SHL_SEMANTIC", "1") != "0":
        try:
            from shl_service.semantic import SemanticIndex

            app.state.index = SemanticIndex()
        except (ImportError, OSError, ValueError, RuntimeError, TypeError):
            log.warning("Semantic retrieval unavailable. Using the catalog ranker.")
    yield


app = FastAPI(title="SHL Assessment Recommender", version="2.0", lifespan=lifespan)
app.state.index = None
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
    use_llm: bool = Field(
        default=False,
        description="Send a redacted job description and candidate excerpts to NVIDIA through Vercel AI Gateway for reranking.",
    )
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
    retrieval: str
    llm_status: str
    llm_model: str | None
    max_duration: int | None


@app.get("/", include_in_schema=False)
@app.get("/finder", include_in_schema=False)
def finder():
    return FileResponse(ROOT / "browser-demo" / "index.html")


@app.get("/health")
def health_check(http: Request):
    semantic = app.state.index is not None
    return {
        **service.health(),
        "mode": "hybrid" if semantic else "catalog",
        "encoder": "all-MiniLM-L6-v2" if semantic else None,
        "llm_model": rerank.MODEL if rerank.configured(http) else None,
        "vector_store_loaded": semantic,
        "llm_available": rerank.configured(http),
    }


@app.post("/recommend", response_model=RecommendResponse)
def recommend(request: RecommendRequest, http: Request):
    try:
        records = service.recommend(
            **request.model_dump(exclude={"use_llm"}),
            vector_store=app.state.index,
            candidate_limit=24 if request.use_llm else None,
        )
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    status = "off"
    if request.use_llm:
        records, status = rerank.reorder(request.query, records, request.limit, http)
    caps = [n for n in (request.max_duration, service._query_limit(request.query)) if n is not None]
    return {
        "recommended_assessments": records,
        "retrieval": "hybrid" if app.state.index else "catalog",
        "llm_status": status,
        "llm_model": rerank.MODEL if status == "applied" else None,
        "max_duration": min(caps, default=None),
    }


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
