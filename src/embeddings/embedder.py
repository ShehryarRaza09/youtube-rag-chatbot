"""HuggingFace sentence-transformer embeddings.

Uses the locally cached model when available (works offline) and downloads it
on first run otherwise.
"""
import os

from langchain_huggingface import HuggingFaceEmbeddings
from src.config import EMBEDDING_MODEL
from src.utils.logger import get_logger

log = get_logger(__name__)

_embedder = None

def _make_embedder() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

def get_embedder() -> HuggingFaceEmbeddings:
    global _embedder
    if _embedder is None:
        # Try the local cache first so no network call is needed once downloaded.
        prev = {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        try:
            _embedder = _make_embedder()
        except Exception:
            log.info(f"Embedding model not cached yet - downloading {EMBEDDING_MODEL}")
            for k, v in prev.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            try:
                import huggingface_hub.constants as hf_constants
                hf_constants.HF_HUB_OFFLINE = False
            except Exception:
                pass
            _embedder = _make_embedder()
    return _embedder
