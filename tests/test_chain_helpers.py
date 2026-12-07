import pytest

pytest.importorskip("langchain_groq")

from langchain_core.documents import Document

from src.rag.chain import (_batch_by_chars, _is_list_query, _is_offtopic,
                           _is_summary_query, _needs_history, _sample_evenly)


def test_query_routing():
    assert _is_summary_query("Give me a 30-second summary of this video")
    assert _is_list_query("List every named person mentioned")
    assert _is_offtopic("What's the weather today?")
    assert _needs_history("why did they say that?")
    assert not _is_summary_query("What tools does he use?")


def test_sample_evenly_spans_whole_list():
    items = list(range(100))
    picked = _sample_evenly(items, 4)
    assert picked == [0, 25, 50, 75]
    assert _sample_evenly(items[:3], 5) == [0, 1, 2]


def test_batch_by_chars():
    docs = [Document(page_content="x" * 700) for _ in range(6)]
    batches = _batch_by_chars(docs, 2000)
    assert [len(b) for b in batches] == [2, 2, 2]
