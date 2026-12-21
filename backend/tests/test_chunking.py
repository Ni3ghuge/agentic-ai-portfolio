import pytest

from app.rag.chunking import chunk_document, sliding_window, split_sections


def test_sections_split_on_headings():
    text = "# A\nalpha text\n## B\nbeta text"
    assert split_sections(text) == [("A", "alpha text"), ("B", "beta text")]


def test_sliding_window_overlap():
    words = [str(i) for i in range(10)]
    windows = sliding_window(words, size=4, overlap=2)
    assert windows[0] == ["0", "1", "2", "3"]
    assert windows[1][:2] == ["2", "3"]  # overlap carried into the next chunk
    assert windows[-1][-1] == "9"  # nothing lost at the end


def test_chunks_never_cross_sections():
    text = "# Refunds\n" + "word " * 50 + "\n# Shipping\n" + "ship " * 50
    chunks = chunk_document(text, chunk_size=30, overlap=5)
    for chunk in chunks:
        assert not ("word" in chunk.text and "ship" in chunk.text)
    assert {c.heading for c in chunks} == {"Refunds", "Shipping"}


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        sliding_window(["a", "b"], size=5, overlap=5)
