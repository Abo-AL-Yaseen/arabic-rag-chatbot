import logging

from fastapi import APIRouter, Request, HTTPException, Depends

from app.core.security import verify_api_key
from app.api.schemas import IngestRequest, IngestResponse
from app.services.ingestion import ingest_text
from app.api.schemas import (
    HealthResponse,
    QueryRequest,
    QueryResponse
)

from app.services.rag import rag_pipeline
from app.config import settings


router = APIRouter()
logger = logging.getLogger("uvicorn.error")


@router.get("/health")
def health(request: Request) -> HealthResponse:

    client = request.app.state.client

    try:
        exists = client.collection_exists(
            settings.collection_name
        )
    except Exception as exc:
        logger.error("Database health check failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Database unavailable"
        )

    if not exists:
        raise HTTPException(
            status_code=503,
            detail="Collection not found"
        )

    return HealthResponse(status="healthy")


@router.post("/query", dependencies=[Depends(verify_api_key)])
def query(data: QueryRequest, request: Request) -> QueryResponse:

    question = data.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty"
        )

    state = request.app.state

    try:
        answer = rag_pipeline(
            question,
            state.model_e5,
            state.tokenizer,
            state.model,
            state.client
        )

    except Exception as exc:
        logger.error("Query failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Failed to generate answer"
        )

    return QueryResponse(answer=answer)

@router.post("/ingest", dependencies=[Depends(verify_api_key)])
def ingest(data: IngestRequest, request: Request) -> IngestResponse:

    text = data.text.strip()

    if not text:
        raise HTTPException(
            status_code=422,
            detail="Text cannot be empty"
        )

    state = request.app.state

    try:
        chunks_added = ingest_text(
            text,
            state.model_e5,
            state.client
        )

    except Exception as exc:
        logger.error("Ingestion failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Failed to ingest text"
        )

    return IngestResponse(
        status="success",
        chunks_added=chunks_added
    )
