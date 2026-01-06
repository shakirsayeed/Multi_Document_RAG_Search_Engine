from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    # =========================
    # API KEYS
    # =========================
    groq_api_key: str = Field(..., alias="GROQ_API_KEY")
    tavily_api_key: str = Field(..., alias="TAVILY_API_KEY")

    # =========================
    # VECTOR STORE
    # =========================
    faiss_index_path: Path = Path("data/faiss_index")

    # =========================
    # CHUNKING
    # =========================
    chunk_size: int = Field(800, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(150, alias="CHUNK_OVERLAP")

    # =========================
    # EMBEDDINGS
    # =========================
    embedding_model: str = Field(
        "sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL",
    )
    embedding_device: str = Field("cpu", alias="EMBEDDING_DEVICE")

    # =========================
    # RETRIEVAL
    # =========================
    top_k_results: int = Field(5, alias="TOP_K_RESULTS")

    # =========================
    # RAG
    # =========================
    max_context_chunks: int = Field(6, alias="MAX_CONTEXT_CHUNKS")

    # ✅ Pydantic v2 config
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        case_sensitive=True,
        populate_by_name=True,
        extra="ignore",
    )


settings = Settings()
