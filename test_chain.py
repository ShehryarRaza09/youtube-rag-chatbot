"""Test the chain WITHOUT Streamlit, with full tracebacks."""
import traceback
from src.vectorstore.faiss_store import load_index
from src.rag.chain import build_chain

print("Loading index...")
store = load_index("6jBaJkwfL1s")
print("  docs: " + str(len(list(store.docstore._dict.values()))))

print("Building chain...")
chain, retriever = build_chain(store)
print("  chain built OK")

questions = [
    "who are the people in this video?",
    "what is this video about?",
    "what did they talk about?",
    "what is the capital of France?",
]

for q in questions:
    print()
    print("=" * 60)
    print("Q: " + q)
    print("=" * 60)
    try:
        out = chain.invoke({"question": q, "history": []})
        print("ANSWER: " + repr((out or "")[:500]))
    except Exception:
        print("CHAIN FAILED:")
        traceback.print_exc()
