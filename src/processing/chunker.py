"""Timestamp-aware chunking of transcript snippets."""
from typing import List, Dict
from langchain_core.documents import Document
from src.config import CHUNK_SIZE
from src.processing.cleaner import clean_text

MIN_CHUNK_CHARS = 20

def _format_ts(seconds: float) -> str:
    s = int(seconds)
    h = s // 3600
    m = (s % 3600) // 60
    sec = s % 60
    if h > 0:
        return f"{h}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"

def chunk_transcript(snippets: List[Dict], video_id: str) -> List[Document]:
    docs: List[Document] = []
    buffer, buf_start, buf_end, buf_len = [], None, None, 0

    def flush():
        nonlocal buffer, buf_start, buf_end, buf_len
        if not buffer:
            return
        text = clean_text(" ".join(buffer))
        if len(text) >= MIN_CHUNK_CHARS:
            docs.append(Document(
                page_content=text,
                metadata={
                    "video_id": video_id,
                    "start": buf_start,
                    "end": buf_end,
                    "start_ts": _format_ts(buf_start),
                    "end_ts": _format_ts(buf_end),
                },
            ))
        buffer, buf_start, buf_end, buf_len = [], None, None, 0

    for snip in snippets:
        t = (snip.get("text") or "").strip()
        if not t:
            continue
        if buf_start is None:
            buf_start = snip["start"]
        buf_end = snip["start"] + snip.get("duration", 0)
        buffer.append(t)
        buf_len += len(t)
        if buf_len >= CHUNK_SIZE:
            flush()

    flush()
    return docs
