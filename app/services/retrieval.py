from qdrant_client import QdrantClient
from app.config import settings, BASE_DIR


def connect_qdrant():
    return QdrantClient(
        path=str(BASE_DIR / settings.qdrant_path)
    )


def retrieve_contexts(question, model_e5, client, top_k):

    question_embedding = model_e5.encode("query: " + question)

    result = client.query_points(
        collection_name=settings.collection_name,
        query=question_embedding.tolist(),
        limit=top_k,
        with_payload=True
    )

    context = []

    for point in result.points:
        text = point.payload["text"].removeprefix("passage: ")
        context.append(text)

    return context