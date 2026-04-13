from functools import lru_cache
from dotenv import load_dotenv
from pydantic_settings import BaseSettings

load_dotenv()


class Settings(BaseSettings):
    model: str
    embedding_model: str

    # dev/local/astra
    vector_backend: str = "memory"  # memory | chroma | astra

    # local chroma
    chroma_persist_dir: str = "chroma_textbooks"
    chroma_collection: str = "textbooks"

    # astra
    astra_db_api_endpoint: str | None = None
    astra_db_application_token: str | None = None
    astra_db_keyspace: str | None = None
    astra_db_collection: str = "textbooks"

    # ingest controls
    chunk_size: int = 1200
    chunk_overlap: int = 180
    rebuild_index: bool = True


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    if not s.model:
        raise ValueError("Failed to load AI model. Must be set in ENV")
    if not s.embedding_model:
        raise ValueError("Failed to load embedding model. Must be set in ENV")
    return s


if __name__ == "__main__":
    print(get_settings())