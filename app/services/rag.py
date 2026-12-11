from app.config import settings
from app.services.retrieval import retrieve_contexts
from app.services.generation import build_prompt, generate_answer


def rag_pipeline(question, model_e5, tokenizer, model, client):

    contexts = retrieve_contexts(
        question, model_e5, client, settings.top_k
    )

    prompt = build_prompt(question, contexts, tokenizer)

    answer = generate_answer(prompt, tokenizer, model)

    return answer