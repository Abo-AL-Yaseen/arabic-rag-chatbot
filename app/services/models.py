import logging

from app.config import settings

logger = logging.getLogger("uvicorn.error")


def load_models():
    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer, AutoModelForCausalLM

    logger.info("Loading the multilingual E5 embedding model")
    model_e5 = SentenceTransformer(settings.embedding_model)

    logger.info("Loading the Qwen tokenizer and generation model")
    tokenizer = AutoTokenizer.from_pretrained(
        settings.llm_model
    )

    model = AutoModelForCausalLM.from_pretrained(
        settings.llm_model,
        dtype=torch.float32
    ).to("cpu")

    return model_e5, tokenizer, model
