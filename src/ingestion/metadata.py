"""Fetch YouTube video metadata (title, description, tags, category)."""
import json
import subprocess
import sys
from src.utils.logger import get_logger

log = get_logger(__name__)

def fetch_video_metadata(video_id: str) -> dict:
    url = f"https://www.youtube.com/watch?v={video_id}"
    try:
        result = subprocess.run(
            [sys.executable, "-m", "yt_dlp", "--dump-json", "--no-download", "--no-warnings", url],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(result.stdout)

        def _safe_list(v):
            return v if isinstance(v, list) else []

        def _safe_str(v):
            return v if isinstance(v, str) else ""

        meta = {
            "title": _safe_str(data.get("title")),
            "description": _safe_str(data.get("description"))[:2000],
            "tags": _safe_list(data.get("tags"))[:30],
            "categories": _safe_list(data.get("categories")),
            "channel": _safe_str(data.get("channel")),
            "uploader": _safe_str(data.get("uploader")),
            "duration": data.get("duration") or 0,
        }
        log.info(f"Fetched metadata for {video_id}: {meta['title']}")
        return meta
    except Exception as e:
        log.warning(f"Could not fetch metadata for {video_id}: {e}")
        return {
            "title": "", "description": "", "tags": [],
            "categories": [], "channel": "", "uploader": "", "duration": 0,
        }
