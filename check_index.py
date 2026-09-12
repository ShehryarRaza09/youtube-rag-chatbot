"""Inspect the most recent FAISS index."""
from src.vectorstore.faiss_store import load_index
from src.config import VECTORSTORE_DIR

subdirs = [p for p in VECTORSTORE_DIR.iterdir() if p.is_dir()]
if not subdirs:
    print(f"No indexes found in {VECTORSTORE_DIR}")
    print("This means build_index() never completed successfully.")
    raise SystemExit(1)

latest = max(subdirs, key=lambda p: p.stat().st_mtime)
vid = latest.name
print(f"Inspecting: {vid}")
print()

store = load_index(vid)
docs = list(store.docstore._dict.values())
print(f"Total docs: {len(docs)}")
print(f"Header docs: {sum(1 for d in docs if d.metadata.get('is_header'))}")
print(f"Transcript docs: {sum(1 for d in docs if not d.metadata.get('is_header'))}")
print()
print("=== First 3 docs ===")
for d in docs[:3]:
    print(f"  is_header={d.metadata.get('is_header')}, ts={d.metadata.get('start_ts')}, len={len(d.page_content)}")
    print(f"  content: {d.page_content[:200]!r}")
    print()
