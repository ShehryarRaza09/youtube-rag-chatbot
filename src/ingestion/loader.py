"""Orchestrates: URL -> transcript + metadata -> chunked Documents."""
from typing import List
from langchain_core.documents import Document
from src.ingestion.transcript import fetch_transcript
from src.ingestion.metadata import fetch_video_metadata
from src.processing.chunker import chunk_transcript

def _join_safe(v):
    if isinstance(v, list):
        return ", ".join(str(x) for x in v)
    if isinstance(v, str):
        return v
    return ""

def load_video(url_or_id: str) -> List[Document]:
    data = fetch_transcript(url_or_id)
    video_id = data["video_id"]
    meta = fetch_video_metadata(video_id)

    docs = chunk_transcript(data["snippets"], video_id)

    cats = _join_safe(meta.get("categories"))
    tags = _join_safe(meta.get("tags"))

    for d in docs:
        d.metadata["video_title"] = meta.get("title", "")
        d.metadata["video_channel"] = meta.get("channel", "")
        d.metadata["video_categories"] = cats
        d.metadata["video_tags"] = tags

    header_text = (
        f"Video title: {meta.get('title', '')}. "
        f"Channel / creator: {meta.get('channel', '')}. "
        f"Uploader: {meta.get('uploader', '')}. "
        f"Categories: {cats}. "
        f"Tags: {tags}. "
        f"Description: {meta.get('description', '')}"
    )
    header_doc = Document(
        page_content=header_text,
        metadata={
            "video_id": video_id,
            "start": 0, "end": 0,
            "start_ts": "00:00", "end_ts": "00:00",
            "video_title": meta.get("title", ""),
            "video_channel": meta.get("channel", ""),
            "video_categories": cats,
            "video_tags": tags,
            "is_header": True,
        },
    )
    return [header_doc] + docs
