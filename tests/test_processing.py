import pytest

from src.ingestion.transcript import extract_video_id, _parse_vtt
from src.processing.chunker import chunk_transcript, _format_ts
from src.processing.cleaner import clean_text
from src.config import CHUNK_SIZE


@pytest.mark.parametrize("url", [
    "dQw4w9WgXcQ",
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s",
    "https://youtu.be/dQw4w9WgXcQ",
    "https://www.youtube.com/embed/dQw4w9WgXcQ",
    "https://www.youtube.com/shorts/dQw4w9WgXcQ",
])
def test_extract_video_id(url):
    assert extract_video_id(url) == "dQw4w9WgXcQ"


def test_extract_video_id_rejects_garbage():
    with pytest.raises(ValueError):
        extract_video_id("https://example.com/not-a-video")


def test_parse_vtt_strips_tags_and_dedupes():
    vtt = """WEBVTT

00:00:01.000 --> 00:00:03.500
<c>hello</c> world

00:00:03.500 --> 00:00:05.000
hello world

00:01:05.000 --> 00:01:07.000
second line
"""
    snips = _parse_vtt(vtt)
    assert [s["text"] for s in snips] == ["hello world", "second line"]
    assert snips[0]["start"] == 1.0
    assert snips[0]["duration"] == pytest.approx(2.5)
    assert snips[1]["start"] == 65.0


def test_clean_text():
    assert clean_text("it&#39;s  [Music]  fine &amp; good") == "it's fine & good"


def test_format_ts():
    assert _format_ts(65) == "01:05"
    assert _format_ts(3725) == "1:02:05"


def _snips(n, words=12):
    return [{"text": f"sentence {i} " + "word " * words, "start": i * 5.0, "duration": 5.0}
            for i in range(n)]


def test_chunks_cover_all_text_in_order_with_timestamps():
    snips = _snips(60)
    docs = chunk_transcript(snips, "vid")
    assert len(docs) > 1
    joined = " ".join(d.page_content for d in docs)
    for i in range(60):
        assert f"sentence {i} " in joined
    starts = [d.metadata["start"] for d in docs]
    assert starts == sorted(starts)
    assert docs[0].metadata["start_ts"] == "00:00"
    assert all(d.metadata["video_id"] == "vid" for d in docs)


def test_chunks_overlap():
    docs = chunk_transcript(_snips(60), "vid")
    # consecutive chunks share at least one snippet (CHUNK_OVERLAP > 0)
    for a, b in zip(docs, docs[1:]):
        assert b.metadata["start"] < a.metadata["end"]


def test_chunk_size_respected():
    docs = chunk_transcript(_snips(60), "vid")
    longest_snippet = max(len(s["text"]) for s in _snips(60))
    for d in docs:
        assert len(d.page_content) < CHUNK_SIZE + longest_snippet + 5


def test_no_duplicate_final_chunk():
    docs = chunk_transcript(_snips(60), "vid")
    contents = [d.page_content for d in docs]
    assert len(contents) == len(set(contents))
