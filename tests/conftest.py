import secrets

import numpy as np
import pytest


class WordTokenizer:
    def __call__(self, text, *, add_special_tokens, truncation):
        return {"input_ids": text.split()}

    def decode(self, tokens, *, skip_special_tokens):
        return " ".join(tokens)


class StubEmbeddingModel:
    tokenizer = WordTokenizer()

    def encode(self, text, *, normalize_embeddings=False):
        vector = np.array([1.0, 0.0])
        if isinstance(text, str):
            return vector
        return np.tile(vector, (len(text), 1))


@pytest.fixture
def app_settings(monkeypatch, tmp_path):
    env = {
        "API_KEY": secrets.token_hex(32),
        "EMBEDDING_MODEL": "test-embedding-model",
        "LLM_MODEL": "test-generation-model",
        "QDRANT_PATH": str(tmp_path / "qdrant"),
        "COLLECTION_NAME": "test_collection",
        "TOP_K": "3",
        "CHUNK_SIZE": "4",
        "CHUNK_OVERLAP": "1",
        "MAX_NEW_TOKENS": "10",
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    from app.config import Settings, settings

    for field, value in Settings(_env_file=None):
        monkeypatch.setattr(settings, field, value)
    return settings


@pytest.fixture
def embedding_model():
    return StubEmbeddingModel()
