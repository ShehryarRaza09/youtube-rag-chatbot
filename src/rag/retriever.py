"""Retriever that ALWAYS prepends the video header doc."""
from langchain_community.vectorstores import FAISS
from src.config import TOP_K, FETCH_K

def get_retriever(store: FAISS):
    base = store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": TOP_K, "fetch_k": FETCH_K, "lambda_mult": 0.4},
    )

    class _WithHeader:
        def invoke(self, query):
            docs = base.invoke(query)
            header = None
            for d in store.docstore._dict.values():
                if d.metadata.get("is_header"):
                    header = d
                    break
            if header is not None and not any(
                d.metadata.get("is_header") for d in docs
            ):
                docs = [header] + docs
            return docs

    return _WithHeader()
