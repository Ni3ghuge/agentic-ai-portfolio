from app.rag.retriever import reciprocal_rank_fusion


def test_doc_in_both_lists_wins():
    vector = ["a", "b", "c"]
    keyword = ["c", "d"]
    fused = reciprocal_rank_fusion([vector, keyword])
    # "c" is 3rd in one list and 1st in the other, so it beats "a" (1st in only one list)
    assert list(fused)[0] == "c"
    assert set(fused) == {"a", "b", "c", "d"}


def test_rrf_formula():
    fused = reciprocal_rank_fusion([["x"]], k=60)
    assert fused["x"] == 1 / 61
