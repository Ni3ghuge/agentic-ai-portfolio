import pytest

from app.eval.metrics import mrr, normalise, recall_at_k, same_result


def test_recall_and_mrr():
    ranks = [1, 2, None, 5]
    assert recall_at_k(ranks, 1) == 0.25
    assert recall_at_k(ranks, 4) == 0.5
    assert mrr(ranks) == pytest.approx((1 + 0.5 + 0 + 0.2) / 4)


def test_same_result_ignores_order_and_extra_columns():
    assert same_result([["Pune", 3], ["Delhi", 2]], [[7, "Delhi", 2.0], [8, "Pune", 3]])


def test_different_results_do_not_match():
    assert not same_result([["Pune", 3]], [["Pune", 4]])
    assert not same_result([["Pune", 3]], [["Pune", 3], ["Delhi", 2]])


def test_normalise_special_characters():
    assert normalise("I don\u2019t  know\u202f48\u00a0Hours") == "i don't know 48 hours"
