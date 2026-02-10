import re
from typing import List, Tuple

_WS = re.compile(r"\s+")

def normalize(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = _WS.sub(" ", text).strip()
    return text

def split_into_chunks(text: str, chunk_chars: int, overlap: int) -> List[Tuple[int, int, str]]:
    """
    Returns (start_char, end_char, chunk_text).
    """
    text = normalize(text)
    if len(text) <= chunk_chars:
        return [(0, len(text), text)]

    chunks: List[Tuple[int, int, str]] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_chars)
        chunk = text[start:end]
        chunks.append((start, end, chunk))
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks

def extract_headings(md: str) -> List[str]:
    headings = []
    for line in md.splitlines():
        line = line.strip()
        if line.startswith("#"):
            h = line.lstrip("#").strip()
            if h:
                headings.append(normalize(h))
    return headings

def sentences(text: str) -> List[str]:
    text = normalize(text)
    # simple sentence split
    parts = re.split(r"(?<=[.!?])\s+", text)
    parts = [p.strip() for p in parts if p.strip()]
    return parts

