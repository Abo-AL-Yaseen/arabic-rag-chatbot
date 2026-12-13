from fastapi import APIRouter, Request, HTTPException

from app.api.schemas import (
    HealthResponse,
    QueryRequest,
    QueryResponse
)

from app.services.rag import rag_pipeline
from app.config import settings


router = APIRouter()


@router.get("/health")
def health(request: Request) -> HealthResponse:

    client = request.app.state.client

    try:
        exists = client.collection_exists(
            settings.collection_name
        )
    except Exception:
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


@router.post("/query")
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

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Failed to generate answer"
        )

    return QueryResponse(answer=answer)