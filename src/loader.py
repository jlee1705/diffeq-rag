import os
import time
import hashlib
import shutil
from collections import deque
from urllib.parse import urljoin, urlparse, urlunparse, urldefrag
import httpx
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from tqdm import tqdm
from vectorstore import vs
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

START_URL = "https://math.libretexts.org/Courses/Community_College_of_Denver/MAT_2562_Differential_Equations_with_Linear_Algebra"
BOOK_PREFIX = "https://math.libretexts.org/Courses/Community_College_of_Denver/MAT_2562_Differential_Equations_with_Linear_Algebra"

MAX_PAGES = 1200
REQUEST_DELAY = 0.6
TIMEOUT = 20

PERSIST_DIR = "chroma_diffeq"
COLLECTION = "diffeq_libretexts"

EMBED_MODEL = "gemini-embedding-001"
REBUILD_INDEX = True  # set False to keep existing index

HEADERS = {"user-agent": "diffeq-rag-bot/0.1"}


# ---------- URL utilities ----------
def normalize_url(url: str) -> str:
    url, _frag = urldefrag(url)
    p = urlparse(url)
    p = p._replace(query="")
    return urlunparse(p).rstrip("/")


BOOK_PREFIX_NORM = normalize_url(BOOK_PREFIX)
START_URL_NORM = normalize_url(START_URL)


def is_valid_book_url(url: str) -> bool:
    u = normalize_url(url)
    if not u.startswith(BOOK_PREFIX_NORM):
        return False

    bad_substrings = [  # common junk URLs (not fully tested)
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
    ]
    return not any(b in url for b in bad_substrings)


async def fetch_html_async(url: str) -> str | None:
    async with httpx.AsyncClient(timeout=0.6) as client:
        response = await client.get(url)
        if response.status_code != 200:
            return None
        return response.text


def fetch_html(url: str) -> str | None:
    try:
        print("Attempting to fetch url")
        r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        if r.status_code != 200:
            print("Failed to fetch")
            return None
        return r.text
    except Exception:
        return None


def extract_links(base_url: str, html: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    links: list[str] = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()  # type: ignore
        if not href:
            continue
        abs_url = normalize_url(urljoin(base_url, href))
        links.append(abs_url)
    return links


def crawl_book_urls(start_url: str) -> list[str]:
    q = deque([normalize_url(start_url)])
    seen: set[str] = set()
    ordered: list[str] = []

    while q and len(ordered) < MAX_PAGES:
        url = normalize_url(q.popleft())
        if url in seen:
            continue
        seen.add(url)

        if not is_valid_book_url(url) and url != START_URL_NORM:
            continue

        html = fetch_html(url)
        time.sleep(REQUEST_DELAY)
        if not html:
            continue

        ordered.append(url)

        for link in extract_links(url, html):
            if link not in seen and (is_valid_book_url(link) or link == START_URL_NORM):
                q.append(link)

    return ordered


# ---------- indexing ----------
def stable_id(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def main():
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("Missing GOOGLE_API_KEY in .env")

    print("Crawling URLs...")
    urls = crawl_book_urls(START_URL)
    print(f"Found {len(urls)} URLs")

    if len(urls) == 0:
        raise RuntimeError("Crawler found 0 URLs. Check START_URL / BOOK_PREFIX.")

    print("Loading pages with WebBaseLoader...")
    loader = WebBaseLoader(
        web_paths=urls,
        requests_kwargs={"headers": HEADERS, "timeout": TIMEOUT},
    )

    docs = loader.load()
    print(f"Loaded {len(docs)} documents")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks")

    if REBUILD_INDEX and os.path.isdir(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR)

    ids, texts, metadatas = [], [], []
    for c in chunks:
        src = c.metadata.get("source", "")
        cid = stable_id(src + "\n" + (c.page_content or "")[:300])
        ids.append(cid)
        texts.append(c.page_content or "")
        metadatas.append(c.metadata)

    BATCH = 128
    for i in tqdm(range(0, len(texts), BATCH), desc="Embedding + storing"):
        vs.add_texts(
            texts=texts[i : i + BATCH],
            metadatas=metadatas[i : i + BATCH],
            ids=ids[i : i + BATCH],
        )


if __name__ == "__main__":
    main()
