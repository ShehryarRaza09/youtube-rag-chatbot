"""Local transcript caching."""
import json
from pathlib import Path
from src.config import TRANSCRIPT_DIR

def cache_path(video_id: str) -> Path:
    return TRANSCRIPT_DIR / f"{video_id}.json"

def load_cached(video_id: str):
    p = cache_path(video_id)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None

def save_cache(video_id: str, data: dict) -> None:
    cache_path(video_id).write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
