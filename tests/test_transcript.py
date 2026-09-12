from src.ingestion.transcript import extract_video_id

def test_extract_id_from_url():
    assert extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"

def test_extract_id_from_shorts():
    assert extract_video_id("https://youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

def test_extract_id_raw():
    assert extract_video_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"
