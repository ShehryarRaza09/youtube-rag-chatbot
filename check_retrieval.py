"""Test retrieval on every indexed video."""
from src.vectorstore.faiss_store import load_index
from src.rag.retriever import get_retriever
from src.config import VECTORSTORE_DIR

queries = [
    "Who are the people?",
    "What genre is this video?",
    "List every named person",
    "What is this video about?",
    "What do they do?",
]

for sub in sorted(VECTORSTORE_DIR.iterdir()):
    if not sub.is_dir():
        continue
    vid = sub.name
    print("\n" + "=" * 60)
    print("VIDEO: " + vid)
    print("=" * 60)

    store = load_index(vid)
    docs = list(store.docstore._dict.values())
    n_headers = sum(1 for d in docs if d.metadata.get("is_header"))
    n_transcript = sum(1 for d in docs if not d.metadata.get("is_header"))
    print("Total docs: " + str(len(docs)))
    print("  headers: " + str(n_headers))
    print("  transcript: " + str(n_transcript))

    found_header = False
    for d in docs:
        if d.metadata.get("is_header"):
            print("  HEADER CONTENT (first 300 chars):")
            print("  " + repr(d.page_content[:300]))
            found_header = True
            break
    if not found_header:
        print("  *** NO HEADER DOC FOUND ***")

    r = get_retriever(store)
    for q in queries:
        docs = r.invoke(q)
        has_header = any(d.metadata.get("is_header") for d in docs)
        print("")
        print("  Q: " + repr(q))
        print("    retrieved: " + str(len(docs)) + " docs | header included: " + str(has_header))
        for d in docs[:2]:
            if d.metadata.get("is_header"):
                tag = "HEADER"
            else:
                tag = "ts=" + str(d.metadata.get("start_ts"))
            print("    [" + tag + "] " + repr(d.page_content[:100]))
