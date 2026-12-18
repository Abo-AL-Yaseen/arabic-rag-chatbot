from pathlib import Path
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):

    # Models
    embedding_model: str
    llm_model: str

    # Vector Database
    qdrant_path: Path
    collection_name: str

    # Retrieval
    top_k: int = Field(default=3, gt=0)

    # Chunking
    chunk_size: int = Field(default=400, gt=0)
    chunk_overlap: int = Field(default=50, ge=0)

    # Generation
    max_new_tokens: int = Field(default=100, gt=0)
    
    api_key: SecretStr = Field(min_length=32)

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        hide_input_in_errors=True
    )


settings = Settings()
