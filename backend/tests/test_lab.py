"""Lab tests that need no models and no API key."""

import numpy as np
import pytest

from app.lab.chunkers import chunk, sentences
from app.lab.data import DOCS, QUESTIONS, agentic_starts, query_variants
from app.lab.experiment import answered, score_ranking
from app.lab.search import LabConfig


def fake_embed(texts: list[str]) -> np.ndarray:
    vectors = np.random.default_rng(0).normal(size=(len(texts), 8))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.mark.parametrize("method", ["fixed", "sentence", "recursive", "heading", "semantic", "agentic"])
def test_no_text_is_lost(method):
    for source, doc in DOCS.items():
        chunks = chunk(source, doc, method, 80, 20, embed=fake_embed, llm_starts=agentic_starts(source))
        words = {w for c in chunks for w in c.text.split()}
        assert {w for s in sentences(doc) for w in s.text.split()} <= words
        if method != "agentic":  # the LLM ignores the size setting on purpose
            assert max(len(c.text.split()) for c in chunks) <= 80


def test_sentence_chunks_never_cut_a_sentence():
    doc = DOCS["store_operations.md"]
    chunks = chunk("s", doc, "sentence", 60, 0)
    assert all(any(s.text in c.text for c in chunks) for s in sentences(doc))


def test_every_question_has_real_evidence_and_saved_llm_output():
    for q in QUESTIONS:
        text = " ".join(s.text for s in sentences(DOCS[q["source"]]))
        assert all(e in text for e in q["evidence"]), q["id"]
        assert len(query_variants(q["q"])["multi"]) == 3


def test_scores():
    texts = ["noise", "has A", "noise", "has B"]
    s = score_ranking(texts, ["A", "B"], top_k=4)
    assert s["recall_at_1"] == 0
    assert s["context_recall"] == 1
    assert s["context_precision"] == pytest.approx((1 / 2 + 2 / 4) / 2)
    assert s["mrr"] == 0.5
    assert score_ranking(texts, ["A", "B"], top_k=2)["context_recall"] == 0.5
    assert score_ranking([], ["A"], top_k=4)["mrr"] == 0


def test_config_rejects_bad_overlap():
    with pytest.raises(ValueError, match="Overlap"):
        LabConfig(chunk_size=50, overlap=50)


def test_declined_answers_are_detected():
    assert not answered("I don\u2019t know based on the provided documents.")
    assert answered("24 months [1]")
