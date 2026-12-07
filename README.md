# 🎥 YouTube RAG Chatbot

Ask questions about any YouTube video and get precise answers with timestamps — no more scrubbing through a 1-hour video for a 30-second answer.

---

## ✨ What It Does

- Paste a YouTube URL (any video with captions)
- The bot fetches the transcript **and** metadata (title, channel, tags, description)
- Ask anything: summaries, key points, speaker identification, statistics, timestamps
- Get grounded answers with `[mm:ss]` citations back to the source
- Follow-up questions supported via chat history

---

## 🔗 Pipeline

```
YouTube URL
   │
   ├─► youtube-transcript-api  (fallback: yt-dlp subtitles)  ─► transcript snippets
   └─► yt-dlp metadata (title, channel, tags, description)
                │
                ▼
   Timestamp-aware chunking (400 chars, 60-char overlap) + video "header" doc
                │
                ▼
   all-MiniLM-L6-v2 embeddings ─► FAISS index (data/vectorstores/<video_id>)
                │
                ▼
   Query router:
     • summary questions  → evenly-sampled chunks from the whole video
     • "list every…"      → map-reduce over batches spread across the video
     • follow-ups         → pronouns rewritten using chat history
     • everything else    → MMR retrieval (top 15 of 60)
                │
                ▼
   Groq LLM (openai/gpt-oss-120b) ─► answer with [mm:ss] timestamps
```

---

## 🛠️ Setup

```bash
git clone https://github.com/ShehryarRaza09/youtube-rag-chatbot.git
cd youtube-rag-chatbot

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Groq API key (free at https://console.groq.com/keys):

```
GROQ_API_KEY=your_groq_api_key_here
```

## ▶️ Run

```bash
streamlit run app.py
```

Paste a YouTube URL (or 11-character video ID) in the sidebar, click **Load video**, then chat.
The first run downloads the embedding model (~90 MB); after that it works from the local cache.

## 🧪 Tests

```bash
pytest
```

Unit tests (in `tests/`) cover URL parsing, VTT parsing, chunking and query routing, and need no network or API key.
The root-level scripts are manual end-to-end checks:

| Script | What it checks |
|---|---|
| `python test_pipeline.py <url>` | transcript → metadata → chunks → FAISS index |
| `python test_groq.py` | your Groq API key and model |
| `python test_chain.py` | full question answering on an indexed video |
| `python check_index.py` / `check_retrieval.py` | inspect stored indexes and retrieval results |

## ⚙️ Configuration

Edit `src/config.py`: `CHUNK_SIZE`, `CHUNK_OVERLAP`, `EMBEDDING_MODEL`, `LLM_MODEL`, `TEMPERATURE`, `TOP_K`, `FETCH_K`.

## 📁 Project Structure

```
app.py                  Streamlit UI
src/config.py           Settings
src/ingestion/          Transcript + metadata fetching, document loading
src/processing/         Caption cleanup and timestamp-aware chunking
src/embeddings/         Sentence-transformer embeddings
src/vectorstore/        FAISS build / load
src/rag/                Retriever, prompts and the question-answering chain
src/utils/              Transcript cache and logging
tests/                  Unit tests
```
