from app.config import settings
import uuid
from qdrant_client import models

def chunk_text(text, model_e5):

    chunk_size = settings.chunk_size
    overlap = settings.chunk_overlap

    token_ids = model_e5.tokenizer(
        text,
        add_special_tokens=False,
        truncation=False
    )["input_ids"]

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk overlap")

    if not token_ids:
        return []

    if len(token_ids) <= chunk_size:
        return [text]

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(token_ids), step):

        chunk_ids = token_ids[start:start + chunk_size]

        chunk = model_e5.tokenizer.decode(
            chunk_ids,
            skip_special_tokens=True
        )

        chunks.append(chunk)

        if start + chunk_size >= len(token_ids):
            break

    return chunks

def ingest_text(text, model_e5, client):

    chunks = chunk_text(text, model_e5)

    if not chunks:
        raise ValueError("No valid chunks")

    passages = ["passage: " + chunk for chunk in chunks]

    embeddings = model_e5.encode(
        passages,
        normalize_embeddings=True
    )

    points = []

    for passage, embedding in zip(passages, embeddings):

        point = models.PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding.tolist(),
            payload={"text": passage}
        )

        points.append(point)

    client.upsert(
        collection_name=settings.collection_name,
        points=points,
        wait=True
    )

    return len(points)