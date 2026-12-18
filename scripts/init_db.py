"""Build the notebook's ARCD index in a new local Qdrant directory."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import load_dataset
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from app.config import BASE_DIR, settings
from app.services.ingestion import chunk_text


def preprocess_context(text):
    text = re.sub(r"[\u064B-\u065F\u0640]", "", text)
    text = re.sub(r"[أإآ]", "ا", text)
    return " ".join(text.split())


def main():
    db_path = (BASE_DIR / settings.qdrant_path).resolve()
    if db_path.exists():
        raise SystemExit(f"Database path already exists: {db_path}")

    dataset = load_dataset(
        "hsseinmz/arcd",
        revision="cc6906b6eda547e4ffc63b8d88ccca7e0515187a",
    )
    contexts = sorted({
        preprocess_context(text)
        for split in ("train", "validation")
        for text in dataset[split]["context"]
    })
    model = SentenceTransformer(settings.embedding_model, device="cpu")
    short_passages = []
    chunk_passages = []
    for context in contexts:
        passage = "passage: " + context
        tokens = model.tokenizer(passage, truncation=False)["input_ids"]
        if len(tokens) <= model.max_seq_length:
            short_passages.append(passage)
        else:
            chunk_passages.extend(
                "passage: " + chunk for chunk in chunk_text(context, model)
            )

    passages = short_passages + chunk_passages
    if not passages:
        raise SystemExit("No ARCD passages were prepared")
    embeddings = model.encode(
        passages, batch_size=16, show_progress_bar=True, normalize_embeddings=True
    )
    points = [
        models.PointStruct(id=index, vector=vector.tolist(), payload={"text": passage})
        for index, (passage, vector) in enumerate(zip(passages, embeddings, strict=True))
    ]

    db_path.parent.mkdir(parents=True, exist_ok=True)
    # Publish the database only after all points have been written and the lock is closed.
    with TemporaryDirectory(dir=db_path.parent) as staging_dir:
        staging_path = Path(staging_dir) / "qdrant_db"
        client = QdrantClient(path=str(staging_path))
        try:
            client.create_collection(
                collection_name=settings.collection_name,
                vectors_config=models.VectorParams(
                    size=embeddings.shape[1], distance=models.Distance.COSINE
                ),
            )
            client.upsert(collection_name=settings.collection_name, points=points, wait=True)
        finally:
            client.close()
        staging_path.rename(db_path)
    print(f"Indexed {len(points)} passages in {settings.collection_name} at {db_path}")


if __name__ == "__main__":
    main()
