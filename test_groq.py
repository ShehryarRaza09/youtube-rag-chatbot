from src.config import GROQ_API_KEY, LLM_MODEL
print("Model:", LLM_MODEL)
from langchain_groq import ChatGroq
try:
    llm = ChatGroq(api_key=GROQ_API_KEY, model=LLM_MODEL, max_tokens=100)
    out = llm.invoke("Say exactly: OK")
    print("Groq response:", repr(out.content))
except Exception as e:
    print("GROQ FAILED:", type(e).__name__, str(e)[:300])
