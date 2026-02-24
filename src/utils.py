
import os
import hashlib
import shutil
from collections import deque
from urllib.parse import urljoin, urlparse, urlunparse, urldefrag
import httpx
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from tqdm import tqdm
import asyncio

from typing import List
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma



def normalize_url(url: str) -> str:
    url, _frag = urldefrag(url)
    p = urlparse(url)
    p = p._replace(query="")
    return urlunparse(p).rstrip("/")

def is_valid_book_url(url: str, flag: str) -> bool:
    u = normalize_url(url)
    if not u.startswith(flag):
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


def extract_links(base_url: str, html: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    links: list[str] = []
    for a in soup.find_all("a", href=True):
        href = a.get("href", "").strip()
        if not href:
            continue
        abs_url = normalize_url(urljoin(base_url, href))
        links.append(abs_url)
    return links