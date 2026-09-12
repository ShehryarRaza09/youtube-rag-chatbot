"""Build / load / save FAISS index."""
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from src.embeddings.embedder import get_embedder
from src.config import VECTORSTORE_DIR

def _index_dir(video_id: str) -> Path:
    return VECTORSTORE_DIR / video_id

def build_index(docs: List[Document], video_id: str) -> FAISS:
    store = FAISS.from_documents(docs, get_embedder())
    store.save_local(str(_index_dir(video_id)))
    return store

def load_index(video_id: str) -> FAISS:
    path = _index_dir(video_id)
    if not path.exists():
        raise FileNotFoundError(f"No FAISS index for {video_id}")
    return FAISS.load_local(
        str(path), get_embedder(), allow_dangerous_deserialization=True
    )

def index_exists(video_id: str) -> bool:
    return _index_dir(video_id).exists()
