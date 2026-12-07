"""RAG chain — with TPM-aware throttling and retry backoff."""
import re
import time
from typing import List
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_groq import ChatGroq

from src.config import GROQ_API_KEY, LLM_MODEL, TEMPERATURE
from src.rag.prompt import RAG_PROMPT, MAP_PROMPT, REDUCE_PROMPT, REWRITE_PROMPT
from src.rag.retriever import get_retriever
from src.utils.logger import get_logger

log = get_logger(__name__)

SUMMARY_PATTERNS = [
    r"\bsummar", r"\boverview\b", r"\b30.?second\b", r"\bbrief\b",
    r"\bwhat (is|are) (this|the) (video|talk|discussion) about\b",
]
LIST_PATTERNS = [
    r"\bevery\b", r"\ball\b", r"\blist\b", r"\bentire\b", r"\bwhole\b",
    r"\bwho (is|are) (the )?(speaker|host|guest|presenter|people|person)\b",
    r"\bwho (is|are) (these|those|in)\b",
    r"\bwhat did (they|these|those) (talk|discuss|say)\b",
    r"\bwhat do (they|these|those) (do|talk|say)\b",
    r"\bwhat (claims|statistics|facts)\b",
    r"\bgenre\b", r"\bcategory\b",
]
OFFTOPIC_PATTERNS = [
    r"\bweather\b", r"\bcapital of\b", r"\bwho won\b",
    r"\btell me a joke\b", r"\bpresident of\b", r"\bstock price\b",
]
PRONOUN_PATTERNS = [
    r"^\s*(what|who|where|when|why|how)\b.{0,30}\b(they|them|their|he|him|his|she|her|it|these|those|this|that)\b",
    r"^\s*(tell me more|more|why|how so|explain)\b",
]

def _match(q, patterns):
    ql = q.lower()
    return any(re.search(p, ql) for p in patterns)

def _is_summary_query(q): return _match(q, SUMMARY_PATTERNS)
def _is_list_query(q):    return _match(q, LIST_PATTERNS)
def _is_offtopic(q):      return _match(q, OFFTOPIC_PATTERNS)
def _needs_history(q):    return _match(q, PRONOUN_PATTERNS)

def _format_docs(docs):
    parts = []
    for d in docs:
        if d.metadata.get("is_header"):
            continue
        ts = d.metadata.get("start_ts", "??:??")
        parts.append("[" + ts + "] " + d.page_content)
    return "\n\n".join(parts)

def _extract_meta(docs):
    for d in docs:
        if d.metadata.get("is_header"):
            return {
                "title": d.metadata.get("video_title", "Unknown"),
                "channel": d.metadata.get("video_channel", "Unknown"),
                "categories": d.metadata.get("video_categories", ""),
                "tags": d.metadata.get("video_tags", ""),
                "description": d.page_content[:1500],
            }
    if docs:
        m = docs[0].metadata
        return {
            "title": m.get("video_title", "Unknown"),
            "channel": m.get("video_channel", "Unknown"),
            "categories": m.get("video_categories", ""),
            "tags": m.get("video_tags", ""),
            "description": "",
        }
    return {"title": "", "channel": "", "categories": "", "tags": "", "description": ""}

def _all_chunks(store):
    docs = [d for d in store.docstore._dict.values() if not d.metadata.get("is_header")]
    def sort_key(d):
        try:
            return float(d.metadata.get("start", 0) or 0)
        except Exception:
            return 0.0
    return sorted(docs, key=sort_key)

def _sample_evenly(docs, n):
    if len(docs) <= n:
        return docs
    step = len(docs) / n
    return [docs[int(i * step)] for i in range(n)]

def _batch_by_chars(docs, max_chars):
    batches, cur, cur_len = [], [], 0
    for d in docs:
        n = len(d.page_content)
        if cur and cur_len + n > max_chars:
            batches.append(cur)
            cur, cur_len = [], 0
        cur.append(d)
        cur_len += n
    if cur:
        batches.append(cur)
    return batches

def _invoke_with_retry(prompt, max_retries=3, base_delay=2.0, **kw):
    """Invoke LLM with retry on 429 rate limits."""
    last_err = None
    for attempt in range(max_retries):
        try:
            return (prompt | _llm_instance | StrOutputParser()).invoke(kw)
        except Exception as e:
            msg = str(e)
            if "429" in msg or "rate_limit" in msg or "RateLimitError" in msg:
                # Extract retry-after time if available
                m = re.search(r"try again in ([0-9.]+)s", msg)
                delay = float(m.group(1)) if m else base_delay * (2 ** attempt)
                delay = min(delay + 1.0, 30.0)  # cap at 30s, add 1s buffer
                log.info(f"Rate limited, waiting {delay:.1f}s (attempt {attempt+1}/{max_retries})")
                time.sleep(delay)
                last_err = e
            else:
                raise
    raise last_err if last_err else RuntimeError("Max retries exceeded")

_llm_instance = None

def build_chain(store, api_key=None):
    """Build the question-answering chain for a loaded video.

    ``api_key`` overrides GROQ_API_KEY from the environment / .env file.
    """
    global _llm_instance
    key = (api_key or GROQ_API_KEY or "").strip()
    if not key:
        raise ValueError("No Groq API key. Enter it in the sidebar or set GROQ_API_KEY in .env "
                         "(free key: https://console.groq.com/keys)")
    _llm_instance = ChatGroq(
        api_key=key,
        model=LLM_MODEL,
        temperature=TEMPERATURE,
        max_tokens=800,  # reduced from 1500 to leave TPM headroom
    )
    retriever = get_retriever(store)
    all_docs = _all_chunks(store)
    header = next((d for d in store.docstore._dict.values()
                   if d.metadata.get("is_header")), None)

    _rewrite_cache = {}

    def _resolve_with_history(question, history):
        if not history or not _needs_history(question):
            return question
        key = question.lower().strip()
        if key in _rewrite_cache:
            return _rewrite_cache[key]
        hist_text = "\n".join(
            ("User: " if m["role"] == "user" else "Assistant: ") + m["content"][:300]
            for m in history[-4:]
        )
        try:
            rewritten = (_invoke_with_retry(REWRITE_PROMPT, history=hist_text, question=question) or "").strip()
            if 3 <= len(rewritten) <= 300:
                _rewrite_cache[key] = rewritten
                return rewritten
        except Exception as e:
            log.warning("rewrite failed: " + str(e)[:100])
        return question

    def _map_reduce(question, meta, docs, max_batches=2):
        # Reduced batch size to 2000 chars (~500 tokens) to stay under TPM.
        # Pick batches spread across the whole video instead of only the first
        # ones, so "list everything" questions don't ignore the later parts.
        batches = _sample_evenly(_batch_by_chars(docs, 2000), max_batches)
        log.info("MAP-REDUCE: " + str(len(batches)) + " batches")
        partials = []
        for i, batch in enumerate(batches, 1):
            try:
                out = _invoke_with_retry(
                    MAP_PROMPT,
                    question=question,
                    context=_format_docs(batch),
                    batch_num=i, total_batches=len(batches),
                )
                if out and out.strip() and "NONE" not in out.strip().upper()[:10]:
                    partials.append(out.strip())
            except Exception as e:
                log.error("batch " + str(i) + " failed: " + str(e)[:150])

        if not partials:
            return "I couldn't find information about that in this video."
        combined = "\n\n".join(partials)
        try:
            return _invoke_with_retry(
                REDUCE_PROMPT,
                question=question,
                partials=combined[:4000],
                title=meta["title"],
                channel=meta["channel"],
            )
        except Exception as e:
            log.error("reduce failed: " + str(e)[:150])
            return combined[:1000]

    def _prepare(inputs):
        raw_q = inputs["question"]
        history = inputs.get("history") or []
        question = _resolve_with_history(raw_q, history)

        is_summary = _is_summary_query(question)
        is_list = _is_list_query(question)
        is_offtopic = _is_offtopic(question)

        log.info("Q: " + repr(raw_q) + " | summary=" + str(is_summary) +
                 " list=" + str(is_list) + " offtopic=" + str(is_offtopic))

        if is_offtopic:
            return "That question doesn't seem related to this video."

        if is_summary:
            sample = _sample_evenly(all_docs, 15)  # 15 instead of 20
            meta = _extract_meta(([header] if header else []) + sample)
            try:
                result = _invoke_with_retry(
                    RAG_PROMPT,
                    question=question, context=_format_docs(sample),
                    title=meta["title"], channel=meta["channel"],
                    categories=meta["categories"], tags=meta["tags"],
                    description=meta["description"],
                )
                if result and result.strip():
                    return result
            except Exception as e:
                log.warning("summary failed: " + str(e)[:150])
            return _map_reduce(question, meta, sample, max_batches=2)

        if is_list:
            meta = _extract_meta(([header] if header else []) + all_docs)
            return _map_reduce(question, meta, all_docs, max_batches=2)

        docs = retriever.invoke(question)
        if header and not any(d.metadata.get("is_header") for d in docs):
            docs = [header] + docs
        meta = _extract_meta(docs)
        try:
            result = _invoke_with_retry(
                RAG_PROMPT,
                question=question, context=_format_docs(docs),
                title=meta["title"], channel=meta["channel"],
                categories=meta["categories"], tags=meta["tags"],
                description=meta["description"],
            )
            if result and result.strip():
                return result
        except Exception as e:
            log.warning("local failed: " + str(e)[:150])
        return _map_reduce(question, meta, docs, max_batches=1)

    return RunnableLambda(_prepare), retriever

def answer(chain, question, history=None):
    return chain.invoke({"question": question, "history": history or []})
