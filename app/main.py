from app.services.rag import rag_pipeline
from app.config import settings


if __name__ == "__main__":
    answer = rag_pipeline("ما هي عاصمة الأردن؟")
    print(answer)
    print(settings.embedding_model)
    print(settings.llm_model)
    print(settings.collection_name)
    print(settings.top_k)
    print(type(settings.top_k))
    print(settings.qdrant_path)