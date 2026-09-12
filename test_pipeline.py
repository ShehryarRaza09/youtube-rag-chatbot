"""End-to-end test of the loading pipeline only. No LLM, no Streamlit."""
import traceback
from src.ingestion.transcript import fetch_transcript, extract_video_id
from src.ingestion.metadata import fetch_video_metadata
from src.ingestion.loader import load_video
from src.vectorstore.faiss_store import build_index
import sys

url = sys.argv[1] if len(sys.argv) > 1 else input("YouTube URL or ID: ").strip()

print("=" * 60)
print("STEP 1: extract_video_id")
print("=" * 60)
try:
    vid = extract_video_id(url)
    print("OK -> " + vid)
except Exception:
    print("FAILED:")
    traceback.print_exc()
    sys.exit(1)

print()
print("=" * 60)
print("STEP 2: fetch_transcript")
print("=" * 60)
try:
    t = fetch_transcript(vid)
    snips = t.get("snippets", [])
    print("OK -> source: " + str(t.get("source")))
    print("     snippets: " + str(len(snips)))
    if snips:
        print("     first snippet: " + repr(snips[0]))
        print("     last snippet:  " + repr(snips[-1]))
        total_chars = sum(len(s.get("text", "")) for s in snips)
        print("     total transcript chars: " + str(total_chars))
except Exception:
    print("FAILED:")
    traceback.print_exc()
    sys.exit(1)

print()
print("=" * 60)
print("STEP 3: fetch_video_metadata")
print("=" * 60)
try:
    m = fetch_video_metadata(vid)
    print("OK -> title: " + repr(m.get("title", "")[:80]))
    print("     channel: " + repr(m.get("channel", "")))
    print("     categories: " + str(m.get("categories")))
    print("     tags count: " + str(len(m.get("tags", []))))
    print("     description length: " + str(len(m.get("description", ""))))
except Exception:
    print("FAILED:")
    traceback.print_exc()
    sys.exit(1)

print()
print("=" * 60)
print("STEP 4: load_video (transcript -> chunks)")
print("=" * 60)
try:
    docs = load_video(vid)
    print("OK -> " + str(len(docs)) + " docs")
    print("     headers: " + str(sum(1 for d in docs if d.metadata.get("is_header"))))
    print("     transcript chunks: " + str(sum(1 for d in docs if not d.metadata.get("is_header"))))
    if docs:
        print("     first doc metadata: " + str(docs[0].metadata))
        print("     first doc content: " + repr(docs[0].page_content[:200]))
    # Check for empty or tiny chunks
    empties = [d for d in docs if len(d.page_content.strip()) < 20]
    print("     chunks under 20 chars: " + str(len(empties)))
except Exception:
    print("FAILED:")
    traceback.print_exc()
    sys.exit(1)

print()
print("=" * 60)
print("STEP 5: build_index (save to disk)")
print("=" * 60)
try:
    store = build_index(docs, vid)
    total = len(list(store.docstore._dict.values()))
    print("OK -> index has " + str(total) + " docs in memory")
    from src.config import VECTORSTORE_DIR
    idx_dir = VECTORSTORE_DIR / vid
    print("     saved to: " + str(idx_dir))
    print("     exists: " + str(idx_dir.exists()))
    if idx_dir.exists():
        for f in idx_dir.iterdir():
            print("       " + f.name + " (" + str(f.stat().st_size) + " bytes)")
except Exception:
    print("FAILED:")
    traceback.print_exc()
    sys.exit(1)

print()
print("=" * 60)
print("ALL STEPS PASSED")
print("=" * 60)
