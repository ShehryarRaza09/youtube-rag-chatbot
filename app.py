"""Streamlit UI for the YouTube RAG Chatbot."""
import traceback
import streamlit as st
import streamlit.components.v1 as components

from src.ingestion.loader import load_video
from src.ingestion.transcript import extract_video_id
from src.vectorstore.faiss_store import build_index
from src.rag.chain import build_chain
from src.config import GROQ_API_KEY

st.set_page_config(page_title="YouTube RAG Chatbot", page_icon="YT", layout="wide")
st.title("YouTube RAG Chatbot")
st.caption("Ask questions about any YouTube video.")

defaults = {
    "chain": None, "video_id": None, "video_meta": None,
    "messages": [], "last_loaded_url": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

with st.sidebar:
    st.header("Settings")
    groq_key = st.text_input(
        "Groq API key", value=GROQ_API_KEY, type="password",
        help="Free key from https://console.groq.com/keys - or set GROQ_API_KEY in a .env file")
    if not groq_key:
        st.caption("A Groq API key is needed to answer questions.")
    url = st.text_input("YouTube URL or video ID", key="url_input")
    load_btn = st.button("Load video", type="primary")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("**Suggested questions**")
    st.markdown("- Give me a 30-second summary of this video.")
    st.markdown("- What is the main topic and who is it for?")
    st.markdown("- Who are the people in this video?")
    st.markdown("- What are the key takeaways or action items?")
    st.markdown("- What claims or statistics are made, and where?")
    st.markdown("- What questions does the video leave unanswered?")
    st.markdown("- Summarize the first 5 minutes vs. the last 5 minutes.")
    st.markdown("- What genre or category is this video?")
    st.markdown("- List every named person, tool, or product mentioned.")

def _join(v):
    if isinstance(v, list):
        return ", ".join(str(x) for x in v)
    if isinstance(v, str):
        return v
    return ""

if load_btn and url:
    try:
        vid = extract_video_id(url)
        if st.session_state.last_loaded_url != url:
            st.session_state.messages = []
            st.session_state.chain = None
        with st.spinner("Loading..."):
            docs = load_video(url)
            store = build_index(docs, vid)
            chain, _ = build_chain(store, api_key=groq_key)
            # load_video() already fetched the metadata - reuse it from the header doc
            header = next((d for d in docs if d.metadata.get("is_header")), None)
            hm = header.metadata if header else {}
            meta = {
                "title": hm.get("video_title", ""),
                "channel": hm.get("video_channel", ""),
                "categories": hm.get("video_categories", ""),
                "tags": hm.get("video_tags", ""),
            }
        st.session_state.chain = chain
        st.session_state.video_id = vid
        st.session_state.video_meta = meta
        st.session_state.last_loaded_url = url
        st.success("Loaded: " + meta.get("title", vid))
    except ValueError as e:
        st.error(str(e))
    except Exception:
        st.error("FAILED:\n\n```\n" + traceback.format_exc() + "\n```")

if st.session_state.video_id:
    col_video, col_info = st.columns([2, 1])
    with col_video:
        html = (
            '<div style="position:relative;padding-bottom:56.25%;height:0;overflow:hidden;">'
            '<iframe src="https://www.youtube.com/embed/' + st.session_state.video_id + '"'
            ' style="position:absolute;top:0;left:0;width:100%;height:100%;"'
            ' frameborder="0" allowfullscreen></iframe></div>'
        )
        components.html(html, height=340)
    with col_info:
        m = st.session_state.video_meta or {}
        st.markdown("### " + (m.get("title") or "Unknown"))
        if m.get("channel"):
            st.markdown("**Channel:** " + m["channel"])
        cats = _join(m.get("categories"))
        if cats:
            st.markdown("**Categories:** " + cats)
        tags = _join(m.get("tags"))
        if tags:
            st.markdown("**Tags:** " + tags)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask something about the video..."):
    if not st.session_state.chain:
        st.warning("Load a video first.")
    else:
        history = list(st.session_state.messages)
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    resp = st.session_state.chain.invoke({
                        "question": prompt,
                        "history": history,
                    })
                except Exception:
                    resp = "ERROR:\n\n```\n" + traceback.format_exc() + "\n```"
                st.markdown(resp)
        st.session_state.messages.append({"role": "assistant", "content": resp})
