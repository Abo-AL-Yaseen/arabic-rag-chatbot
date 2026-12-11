from app.services.models import load_models
from app.services.retrieval import connect_qdrant
from app.services.rag import rag_pipeline


if __name__ == "__main__":

    model_e5, tokenizer, model = load_models()

    client = connect_qdrant()

    try:
        question = "ما هي أعلى قمة جبلية في الأردن؟"

        answer = rag_pipeline(
            question,
            model_e5,
            tokenizer,
            model,
            client
        )

        print("Question:", question)
        print("Answer:", answer)

    finally:
        client.close()