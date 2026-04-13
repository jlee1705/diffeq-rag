from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from collections import deque
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse, urlunparse

import aiohttp
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter

from books import BOOKS
from pdf_loader import load_pdf_book
from settings import get_settings
from vector_store import build_vector_store

settings = get_settings()

MAX_PAGES = 1200
REQUEST_DELAY = 0.5
TIMEOUT = 20
CRAWL_CONCURRENCY = 6
MANIFEST_PATH = Path("indexed_books_manifest.json")

HEADERS = {
    "user-agent": os.getenv("USER_AGENT", "diffeq-rag-bot/0.3")
}


def normalize_url(url: str) -> str:
    url, _ = urldefrag(url)
    p = urlparse(url)
    p = p._replace(query="")
    return urlunparse(p).rstrip("/")


def extract_links(base_url: str, html: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    links: list[str] = []

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href:
            continue
        links.append(normalize_url(urljoin(base_url, href)))

    return links


def is_valid_book_url(url: str, book_prefix_norm: str) -> bool:
    u = normalize_url(url)
    if not u.startswith(book_prefix_norm):
        return False

    bad_substrings = [
        "/Special:",
        "action=",
        "oldid=",
        "printable=yes",
        "diff=",
        "title=Special",
        "/User:",
        "/Talk:",
        "/File:",
        "/Template:",
        "/Category:",
    ]
    return not any(b in u for b in bad_substrings)


async def fetch_html(
    session: aiohttp.ClientSession,
    url: str,
    semaphore: asyncio.Semaphore,
) -> tuple[str, str | None]:
    async with semaphore:
        try:
            async with session.get(url, timeout=TIMEOUT) as resp:
                if resp.status != 200:
                    return url, None
                text = await resp.text()
                await asyncio.sleep(REQUEST_DELAY)
                return url, text
        except Exception:
            return url, None


async def crawl_book_urls_async(start_url: str, book_prefix: str) -> list[str]:
    start_url_norm = normalize_url(start_url)
    book_prefix_norm = normalize_url(book_prefix)

    q = deque([start_url_norm])
    seen: set[str] = set()
    ordered: list[str] = []
    semaphore = asyncio.Semaphore(CRAWL_CONCURRENCY)

    connector = aiohttp.TCPConnector(limit=12, limit_per_host=6)

    async with aiohttp.ClientSession(headers=HEADERS, connector=connector) as session:
        while q and len(ordered) < MAX_PAGES:
            batch: list[str] = []

            while (
                q
                and len(batch) < CRAWL_CONCURRENCY
                and len(ordered) + len(batch) < MAX_PAGES
            ):
                url = normalize_url(q.popleft())

                if not url:
                    continue
                if url in seen:
                    continue

                seen.add(url)

                if url != start_url_norm and not is_valid_book_url(url, book_prefix_norm):
                    continue

                batch.append(url)

            if not batch:
                continue

            results = await asyncio.gather(
                *(fetch_html(session, url, semaphore) for url in batch)
            )

            for url, html in results:
                if not html:
                    continue

                if url not in ordered:
                    ordered.append(url)

                for link in extract_links(url, html):
                    if not link:
                        continue
                    if link in seen:
                        continue

                    if link == start_url_norm or is_valid_book_url(link, book_prefix_norm):
                        q.append(link)

    return ordered


async def load_web_docs_async(urls: list[str], book_key: str, title: str, subject: str):
    from langchain_community.document_loaders import WebBaseLoader

    clean_urls = [u for u in urls if isinstance(u, str) and u.strip()]

    if not clean_urls:
        raise RuntimeError(
            f"No valid URLs found for {book_key}. "
            "Crawler returned an empty URL list, so loading cannot continue."
        )

    loader = WebBaseLoader(
        web_paths=clean_urls,
        requests_kwargs={"headers": HEADERS, "timeout": TIMEOUT},
    )

    docs = await asyncio.to_thread(loader.load)

    for d in docs:
        d.metadata["book_key"] = book_key
        d.metadata["book_title"] = title
        d.metadata["subject"] = subject
        d.metadata["source_type"] = "web"

    return docs


async def load_book_docs(book: dict):
    if book["type"] == "web":
        print(f"\nCrawling: {book['title']}")
        urls = await crawl_book_urls_async(book["start_url"], book["book_prefix"])
        print(f"Found {len(urls)} URLs for {book['key']}")
        return await load_web_docs_async(
            urls,
            book["key"],
            book["title"],
            book["subject"],
        )

    if book["type"] == "pdf":
        print(f"\nLoading PDF: {book['title']}")
        return load_pdf_book(
            pdf_path=book["pdf_path"],
            book_key=book["key"],
            title=book["title"],
            subject=book["subject"],
        )

    raise ValueError(f"Unsupported book type: {book['type']}")


def get_collection_name(book: dict) -> str:
    if book.get("collection_name"):
        return str(book["collection_name"])
    return str(book["key"])


def load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        return {}
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_manifest(manifest: dict) -> None:
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def make_book_signature(book: dict) -> str:
    relevant = {
        "key": book.get("key"),
        "title": book.get("title"),
        "subject": book.get("subject"),
        "type": book.get("type"),
        "start_url": book.get("start_url"),
        "book_prefix": book.get("book_prefix"),
        "pdf_path": book.get("pdf_path"),
        "collection_name": get_collection_name(book),
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "embedding_model": settings.embedding_model,
        "vector_backend": settings.vector_backend,
    }
    return json.dumps(relevant, sort_keys=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Load selected books into vector stores."
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available books and exit.",
    )
    parser.add_argument(
        "--books",
        nargs="+",
        help="Book keys to ingest.",
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        help="Only ingest books with these subjects.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip books already recorded in the local manifest.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-ingestion even if manifest says already indexed.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip confirmation prompt.",
    )
    return parser.parse_args()


def select_books(args) -> list[dict]:
    selected = BOOKS

    if args.books:
        requested = set(args.books)
        selected = [b for b in selected if b["key"] in requested]

        found = {b["key"] for b in selected}
        missing = requested - found
        if missing:
            raise ValueError(f"Unknown book keys: {sorted(missing)}")

    if args.subjects:
        allowed_subjects = {s.lower() for s in args.subjects}
        selected = [
            b for b in selected
            if str(b.get("subject", "")).lower() in allowed_subjects
        ]

    return selected


def confirm_storage_plan(selected_books: list[dict], args) -> None:
    print("\n=== STORAGE PLAN ===")
    print(f"Backend: {settings.vector_backend}")

    if settings.vector_backend == "chroma":
        print(f"Persist directory: {settings.chroma_persist_dir}")
    elif settings.vector_backend == "astra":
        print(f"API endpoint: {settings.astra_db_api_endpoint or '(not set)'}")
        print(f"Keyspace: {settings.astra_db_keyspace or '(not set)'}")
    elif settings.vector_backend == "memory":
        print("Using in-memory vector store (not persisted)")
    else:
        print("Unknown backend")

    print(f"Chunk size: {settings.chunk_size}")
    print(f"Chunk overlap: {settings.chunk_overlap}")
    print(f"Embedding model: {settings.embedding_model}")

    if args.skip_existing:
        print("Skip existing: enabled")
    if args.force:
        print("Force re-ingestion: enabled")
    if getattr(settings, "rebuild_index", False):
        print(f"Rebuild index setting: {settings.rebuild_index}")

    collections = sorted({get_collection_name(b) for b in selected_books})
    print("\nCollections to be used:")
    for collection in collections:
        print(f"  - {collection}")

    print("\nBooks to ingest:")
    for book in selected_books:
        print(
            f"  - key={book['key']}, subject={book.get('subject')}, "
            f"collection={get_collection_name(book)}"
        )

    print("====================\n")

    while True:
        choice = input("Continue? (y/n): ").strip().lower()
        if choice in {"y", "yes"}:
            return
        if choice in {"n", "no"}:
            print("Aborted.")
            raise SystemExit(0)
        print("Please enter 'y' or 'n'.")


async def main_async():
    args = parse_args()

    if args.list:
        print("\nAvailable books:")
        for book in BOOKS:
            print(
                f"  - key={book['key']}, subject={book.get('subject')}, "
                f"collection={get_collection_name(book)}"
            )
        return

    selected_books = select_books(args)

    if not selected_books:
        print("No books selected.")
        return

    if not args.yes:
        confirm_storage_plan(selected_books, args)

    manifest = load_manifest()

    if settings.vector_backend == "chroma" and settings.rebuild_index:
        if os.path.isdir(settings.chroma_persist_dir):
            shutil.rmtree(settings.chroma_persist_dir)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
    )

    total_chunks = 0
    processed_books = 0

    for book in selected_books:
        book_key = book["key"]
        collection_name = get_collection_name(book)
        signature = make_book_signature(book)

        already_indexed = (
            book_key in manifest
            and manifest[book_key].get("signature") == signature
        )

        if args.skip_existing and already_indexed and not args.force:
            print(f"\nSkipping {book_key}: already indexed with same config.")
            continue

        print(f"\nUsing collection: {collection_name}")
        vector_store = build_vector_store(collection_name=collection_name)

        docs = await load_book_docs(book)
        print(f"Loaded {len(docs)} docs for {book_key}")

        chunks = splitter.split_documents(docs)
        print(f"Split into {len(chunks)} chunks for {book_key}")

        texts: list[str] = []
        metadatas: list[dict] = []
        ids: list[str] = []

        for chunk_index, chunk in enumerate(chunks):
            text = (chunk.page_content or "").strip()
            if not text:
                continue

            metadata = dict(chunk.metadata) if chunk.metadata else {}
            metadata["chunk_index"] = chunk_index
            metadata["book_key"] = book["key"]
            metadata["book_title"] = book["title"]
            metadata["subject"] = book["subject"]
            metadata["collection_name"] = collection_name

            source = metadata.get("source", "unknown_source")

            texts.append(text)
            metadatas.append(metadata)
            ids.append(f"{book['key']}::{source}::chunk_{chunk_index}")

        assert len(texts) == len(metadatas) == len(ids), (
            f"Length mismatch for {book['key']}: "
            f"texts={len(texts)}, metadatas={len(metadatas)}, ids={len(ids)}"
        )

        batch_size = 128
        for start in range(0, len(texts), batch_size):
            end = start + batch_size
            vector_store.add_texts(
                texts=texts[start:end],
                metadatas=metadatas[start:end],
                ids=ids[start:end],
            )

        print(
            f"Indexed {len(texts)} chunks for {book_key} "
            f"into collection '{collection_name}'"
        )

        manifest[book_key] = {
            "title": book["title"],
            "collection_name": collection_name,
            "signature": signature,
            "indexed_chunk_count": len(texts),
        }
        save_manifest(manifest)

        total_chunks += len(texts)
        processed_books += 1

    print(
        f"\nDone. Processed {processed_books} books and indexed {total_chunks} chunks."
    )


def main():
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(1)


if __name__ == "__main__":
    main()