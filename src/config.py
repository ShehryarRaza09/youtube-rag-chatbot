"""Central configuration for the YouTube RAG Chatbot."""
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
TRANSCRIPT_DIR = DATA_DIR / "transcripts"
VECTORSTORE_DIR = DATA_DIR / "vectorstores"

TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = "openai/gpt-oss-120b"
TEMPERATURE = 0.2

TOP_K = 15
FETCH_K = 60
