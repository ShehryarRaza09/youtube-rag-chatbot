from src.processing.chunker import chunk_transcript

def test_chunker_basic():
    snippets = [
        {"text": "Hello world.", "start": 0, "duration": 2},
        {"text": "This is a test.", "start": 2, "duration": 2},
    ]
    docs = chunk_transcript(snippets, "vid123")
    assert len(docs) >= 1
    assert docs[0].metadata["video_id"] == "vid123"
    assert "start_ts" in docs[0].metadata
