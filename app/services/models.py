import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer,AutoModelForCausalLM

from app.config import settings


def load_models():

    model_e5 = SentenceTransformer(settings.embedding_model)

    tokenizer = AutoTokenizer.from_pretrained(
        settings.llm_model
    )

    model = AutoModelForCausalLM.from_pretrained(
        settings.llm_model,
        dtype=torch.float32
    ).to("cpu")

    return model_e5, tokenizer, model