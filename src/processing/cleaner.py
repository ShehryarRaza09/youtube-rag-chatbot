"""Basic text cleanup for auto-generated captions."""
import re

def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = text.replace("&amp;#39;", "'").replace("&#39;", "'")
    text = text.replace("&quot;", '"').replace("&amp;", "&")
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
