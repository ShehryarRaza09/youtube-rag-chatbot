"""Fetch YouTube transcript with fallback: youtube-transcript-api -> yt-dlp."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

from youtube_transcript_api import YouTubeTranscriptApi
from src.utils.logger import get_logger
from src.utils.cache import load_cached, save_cache

log = get_logger(__name__)

VIDEO_ID_RE = re.compile(
    r"(?:v=|/v/|youtu\.be/|/embed/|/shorts/)([A-Za-z0-9_-]{11})"
)

def extract_video_id(url_or_id: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url_or_id):
        return url_or_id
    m = VIDEO_ID_RE.search(url_or_id)
    if not m:
        raise ValueError(f"Could not extract video ID from: {url_or_id}")
    return m.group(1)

def _fetch_via_api(video_id: str) -> Optional[dict]:
    try:
        api = YouTubeTranscriptApi()
        try:
            fetched = api.fetch(video_id, languages=["en"])
        except Exception:
            tl = api.list(video_id)
            transcript = next(iter(tl))
            fetched = transcript.fetch()
        snippets = [
            {"text": s.text, "start": s.start, "duration": s.duration}
            for s in fetched
        ]
        return {"source": "youtube-transcript-api", "snippets": snippets}
    except Exception as e:
        log.warning(f"youtube-transcript-api failed for {video_id}: {e}")
        return None

def _fetch_via_ytdlp(video_id: str) -> Optional[dict]:
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out_tmpl = str(Path(tmp) / "%(id)s.%(ext)s")
            subprocess.run(
                [
                    sys.executable, "-m", "yt_dlp",
                    "--skip-download",
                    "--write-auto-subs",
                    "--write-subs",
                    "--sub-langs", "en.*",
                    "--sub-format", "vtt",
                    "-o", out_tmpl,
                    f"https://www.youtube.com/watch?v={video_id}",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            vtt_files = list(Path(tmp).glob("*.vtt"))
            if not vtt_files:
                return None
            snippets = _parse_vtt(vtt_files[0].read_text(encoding="utf-8"))
            return {"source": "yt-dlp", "snippets": snippets}
    except Exception as e:
        log.warning(f"yt-dlp failed for {video_id}: {e}")
        return None

def _parse_vtt(content: str) -> list:
    snippets = []
    time_re = re.compile(
        r"(\d{2}):(\d{2}):(\d{2})\.(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})\.(\d{3})"
    )
    lines = content.splitlines()
    i = 0
    while i < len(lines):
        m = time_re.search(lines[i])
        if m:
            h, mn, s, ms = map(int, m.groups()[:4])
            start = h * 3600 + mn * 60 + s + ms / 1000
            h2, m2, s2, ms2 = map(int, m.groups()[4:])
            end = h2 * 3600 + m2 * 60 + s2 + ms2 / 1000
            i += 1
            text_lines = []
            while i < len(lines) and lines[i].strip() and not time_re.search(lines[i]):
                text_lines.append(lines[i].strip())
                i += 1
            text = " ".join(text_lines)
            text = re.sub(r"<[^>]+>", "", text)
            if text:
                snippets.append({"text": text, "start": start, "duration": end - start})
        else:
            i += 1

    deduped = []
    for s in snippets:
        if not deduped or deduped[-1]["text"] != s["text"]:
            deduped.append(s)
    return deduped

def fetch_transcript(url_or_id: str) -> dict:
    video_id = extract_video_id(url_or_id)
    cached = load_cached(video_id)
    if cached:
        log.info(f"Loaded cached transcript for {video_id}")
        return cached

    data = _fetch_via_api(video_id)
    if not data:
        data = _fetch_via_ytdlp(video_id)
    if not data or not data.get("snippets"):
        raise RuntimeError(f"Could not fetch transcript for {video_id}")

    data["video_id"] = video_id
    save_cache(video_id, data)
    log.info(f"Fetched transcript for {video_id} via {data['source']}")
    return data
