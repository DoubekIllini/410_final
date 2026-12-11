import math

from jobfit.bm25 import BM25


def test_bm25_matches_hand_computed_score():
    docs = [["python", "flask", "api"], ["java", "spring"], ["python", "python", "pandas", "sql", "excel"]]
    bm = BM25(k1=1.2, b=0.75, k3=8.0).fit(docs)
    scores = bm.scores(["python"])
    n, df = 3, 2
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    avgdl = (3 + 2 + 5) / 3
    qw = (1 * 9.0) / (1 + 8.0)
    expected0 = idf * qw * 1 * 2.2 / (1 + 1.2 * (1 - 0.75 + 0.75 * 3 / avgdl))
    expected2 = idf * qw * 2 * 2.2 / (2 + 1.2 * (1 - 0.75 + 0.75 * 5 / avgdl))
    assert math.isclose(scores[0], expected0, rel_tol=1e-9)
    assert scores[1] == 0
    assert math.isclose(scores[2], expected2, rel_tol=1e-9)


def test_rare_terms_weigh_more_and_unknown_terms_are_ignored():
    docs = [["python", "kubernetes"], ["python", "java"], ["python", "excel"]]
    bm = BM25().fit(docs)
    s = bm.scores(["python", "kubernetes", "nonexistent"])
    assert s[0] > s[1] == s[2] > 0


def test_term_contributions_sum_to_score():
    docs = [["python", "flask", "api", "python"], ["java"]]
    bm = BM25().fit(docs)
    q = ["python", "api", "java", "python"]
    contrib = bm.term_contributions(q, 0)
    assert abs(sum(c for _, c in contrib) - bm.scores(q)[0]) < 1e-9
    assert contrib[0][0] == "python"
