"""Timestamp-aware chunking of transcript snippets."""
from typing import List, Dict
from langchain_core.documents import Document
from src.config import CHUNK_SIZE, CHUNK_OVERLAP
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
    # buffer holds (text, start, end) for each snippet in the current chunk
    buffer, buf_len = [], 0
    fresh = 0  # snippets added since the last flush (excludes carried overlap)

    def flush(keep_overlap=True):
        nonlocal buffer, buf_len, fresh
        if not buffer or fresh == 0:
            return
        fresh = 0
        buf_start = buffer[0][1]
        buf_end = buffer[-1][2]
        text = clean_text(" ".join(t for t, _, _ in buffer))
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
        # Carry the last ~CHUNK_OVERLAP characters into the next chunk so that
        # sentences spanning a chunk boundary stay retrievable.
        tail, tail_len = [], 0
        if keep_overlap and CHUNK_OVERLAP > 0:
            for item in reversed(buffer[1:]):
                if tail_len >= CHUNK_OVERLAP:
                    break
                tail.insert(0, item)
                tail_len += len(item[0])
        buffer, buf_len = tail, tail_len

    for snip in snippets:
        t = (snip.get("text") or "").strip()
        if not t:
            continue
        start = snip["start"]
        end = start + snip.get("duration", 0)
        buffer.append((t, start, end))
        buf_len += len(t)
        fresh += 1
        if buf_len >= CHUNK_SIZE:
            flush()

    # Final chunk (skipped automatically if it would only repeat the overlap)
    flush(keep_overlap=False)
    return docs
