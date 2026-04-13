from __future__ import annotations

from langchain_core.documents import Document
from langchain_community.document_loaders import PyMuPDFLoader


def load_pdf_book(pdf_path: str, book_key: str, title: str, subject: str) -> list[Document]:
    loader = PyMuPDFLoader(pdf_path)
    docs = loader.load()

    for i, d in enumerate(docs):
        d.metadata["book_key"] = book_key
        d.metadata["book_title"] = title
        d.metadata["subject"] = subject
        d.metadata["source_type"] = "pdf"
        d.metadata["page_num"] = d.metadata.get("page", i + 1)

    return docs