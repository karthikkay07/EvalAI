import pytest

from evalai.rag.indexer import _slug, chunk_text, make_chunk_id


def test_chunk_text_overlap_and_coverage():
    text = "abcdefghij" * 30  # 300 chars
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert all(len(c) <= 100 for c in chunks)
    assert chunks[0][-20:] == chunks[1][:20]
    assert chunks[-1].endswith(text[-10:])


def test_chunk_text_normalises_whitespace_and_handles_empty():
    assert chunk_text("  a \n\n b  ") == ["a b"]
    assert chunk_text("") == []


def test_chunk_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, overlap=10)


def test_chunk_ids_are_deterministic_and_content_sensitive():
    a = make_chunk_id("wikipedia", "https://en.wikipedia.org/wiki/BERT", 0, "hello")
    assert a == make_chunk_id("wikipedia", "https://en.wikipedia.org/wiki/BERT", 0, "hello")
    assert a != make_chunk_id("wikipedia", "https://en.wikipedia.org/wiki/BERT", 0, "hello!")
    assert _slug("  Hello, World!! ") == "hello-world"
    assert _slug("!!!") == "unknown"
