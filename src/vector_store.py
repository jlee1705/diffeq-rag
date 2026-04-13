from __future__ import annotations

from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_astradb import AstraDBVectorStore

from settings import get_settings

settings = get_settings()


def build_embeddings():
    return GoogleGenerativeAIEmbeddings(model=settings.embedding_model)


def build_vector_store(collection_name: str | None = None):
    embeddings = build_embeddings()

    chroma_collection = collection_name or settings.chroma_collection
    astra_collection = collection_name or settings.astra_db_collection

    if settings.vector_backend == "memory":
        return Chroma(
            collection_name=chroma_collection,
            embedding_function=embeddings,
        )

    if settings.vector_backend == "chroma":
        return Chroma(
            persist_directory=settings.chroma_persist_dir,
            collection_name=chroma_collection,
            embedding_function=embeddings,
        )

    if settings.vector_backend == "astra":
        if not settings.astra_db_api_endpoint:
            raise ValueError("Missing ASTRA_DB_API_ENDPOINT")
        if not settings.astra_db_application_token:
            raise ValueError("Missing ASTRA_DB_APPLICATION_TOKEN")

        return AstraDBVectorStore(
            collection_name=astra_collection,
            embedding=embeddings,
            api_endpoint=settings.astra_db_api_endpoint,
            token=settings.astra_db_application_token,
            namespace=settings.astra_db_keyspace,
        )

    raise ValueError(
        f"Unsupported vector backend: {settings.vector_backend}. "
        "Use memory, chroma, or astra."
    )