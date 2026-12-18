import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI

from app.services.models import load_models
from app.services.retrieval import connect_qdrant
from app.api.routes import router

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting Arabic RAG Chatbot")
    model_e5, tokenizer, model = load_models()
    client = connect_qdrant()

    app.state.model_e5 = model_e5
    app.state.tokenizer = tokenizer
    app.state.model = model
    app.state.client = client

    try:
        logger.info("Arabic RAG Chatbot is ready")
        yield
    finally:
        logger.info("Closing the local Qdrant database")
        client.close()


app = FastAPI(
    title="Arabic RAG Chatbot",
    version="1.0.0",
    lifespan=lifespan
)

app.include_router(router)


@app.get("/")
def root():
    return {"message": "Welcome to Arabic RAG Chatbot"}
