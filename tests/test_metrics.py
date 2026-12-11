import math

from jobfit.metrics import (aggregate_judgments, average_precision, cohen_kappa, ndcg_at_k, precision_at_k,
                            reciprocal_rank)


def test_ndcg_perfect_and_reversed():
    qrels = {"a": 2, "b": 1, "c": 0}
    assert ndcg_at_k(["a", "b", "c"], qrels, 3) == 1.0
    worst = ndcg_at_k(["c", "b", "a"], qrels, 3)
    dcg = (2 ** 0 - 1) / math.log2(2) + (2 ** 1 - 1) / math.log2(3) + (2 ** 2 - 1) / math.log2(4)
    idcg = 3 / math.log2(2) + 1 / math.log2(3)
    assert math.isclose(worst, dcg / idcg)


def test_ndcg_counts_unretrieved_relevant_docs_in_ideal():
    assert ndcg_at_k(["x", "y"], {"a": 2}, 2) == 0.0


def test_precision_map_mrr():
    qrels = {"a": 2, "b": 1, "c": 0, "d": 1}
    ranking = ["c", "a", "x", "b"]
    assert precision_at_k(ranking, qrels, 2) == 0.5
    assert precision_at_k(ranking, qrels, 4, threshold=2) == 0.25
    assert reciprocal_rank(ranking, qrels) == 0.5
    assert math.isclose(average_precision(ranking, qrels), (1 / 2 + 2 / 4) / 3)


def test_kappa_and_aggregation():
    assert cohen_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == 1.0
    assert cohen_kappa([0, 0, 2, 2], [2, 2, 0, 0]) < 0
    rows = [
        {"resume_id": "r", "posting_id": "p1", "grade": "2", "rater": "ann"},
        {"resume_id": "r", "posting_id": "p1", "grade": "1", "rater": "bo"},
        {"resume_id": "r", "posting_id": "p2", "grade": "0", "rater": "ann"},
        {"resume_id": "r", "posting_id": "p3", "grade": "", "rater": "ann"},
    ]
    qrels, stats = aggregate_judgments(rows)
    assert qrels == {"r": {"p1": 1.5, "p2": 0.0}}
    assert stats["n_multi_rated"] == 1 and stats["pairs"][0]["n"] == 1
