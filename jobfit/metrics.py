"""Ranking metrics: NDCG@k, precision@k, average precision, reciprocal rank, rater agreement."""
from __future__ import annotations

import math
from collections import defaultdict


def dcg(gains: list[float], k: int) -> float:
    return sum((2.0 ** g - 1.0) / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg_at_k(ranked_ids: list[str], qrels: dict[str, float], k: int) -> float:
    """NDCG@k with exponential gain. Unjudged documents count as grade 0.

    The ideal ranking is built from *all* judged grades for the query, so a system is
    penalized for missing relevant documents that it never retrieved.
    """
    gains = [qrels.get(d, 0.0) for d in ranked_ids[:k]]
    ideal = sorted(qrels.values(), reverse=True)
    idcg = dcg(ideal, k)
    return dcg(gains, k) / idcg if idcg > 0 else 0.0


def precision_at_k(ranked_ids: list[str], qrels: dict[str, float], k: int, threshold: float = 1.0) -> float:
    top = ranked_ids[:k]
    if not top:
        return 0.0
    return sum(1 for d in top if qrels.get(d, 0.0) >= threshold) / k


def average_precision(ranked_ids: list[str], qrels: dict[str, float], threshold: float = 1.0) -> float:
    n_rel = sum(1 for g in qrels.values() if g >= threshold)
    if n_rel == 0:
        return 0.0
    hits, total = 0, 0.0
    for i, d in enumerate(ranked_ids, start=1):
        if qrels.get(d, 0.0) >= threshold:
            hits += 1
            total += hits / i
    return total / n_rel


def reciprocal_rank(ranked_ids: list[str], qrels: dict[str, float], threshold: float = 1.0) -> float:
    for i, d in enumerate(ranked_ids, start=1):
        if qrels.get(d, 0.0) >= threshold:
            return 1.0 / i
    return 0.0


def evaluate_run(ranked_ids: list[str], qrels: dict[str, float], ks=(5, 10), threshold: float = 1.0) -> dict:
    out = {}
    for k in ks:
        out[f"NDCG@{k}"] = ndcg_at_k(ranked_ids, qrels, k)
        out[f"P@{k}"] = precision_at_k(ranked_ids, qrels, k, threshold)
    out["MAP"] = average_precision(ranked_ids, qrels, threshold)
    out["MRR"] = reciprocal_rank(ranked_ids, qrels, threshold)
    return out


# --------------------------------------------------------------------------- raters

def cohen_kappa(a: list[int], b: list[int], weights: str | None = "quadratic") -> float:
    """Cohen's kappa between two raters' integer grades (quadratic-weighted by default)."""
    if len(a) != len(b) or not a:
        return float("nan")
    cats = sorted(set(a) | set(b))
    if len(cats) == 1:
        return 1.0
    idx = {c: i for i, c in enumerate(cats)}
    n, m = len(a), len(cats)
    obs = [[0.0] * m for _ in range(m)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1
    ra = [sum(row) for row in obs]
    rb = [sum(obs[i][j] for i in range(m)) for j in range(m)]

    def w(i, j):
        if weights == "quadratic":
            return ((i - j) / (m - 1)) ** 2
        if weights == "linear":
            return abs(i - j) / (m - 1)
        return 0.0 if i == j else 1.0

    po = sum(w(i, j) * obs[i][j] for i in range(m) for j in range(m)) / n
    pe = sum(w(i, j) * ra[i] * rb[j] for i in range(m) for j in range(m)) / (n * n)
    return 1.0 - po / pe if pe > 0 else 1.0


def aggregate_judgments(rows: list[dict]) -> tuple[dict[str, dict[str, float]], dict]:
    """Average several raters' grades into qrels and report inter-rater agreement.

    rows: dicts with resume_id, posting_id, grade, and optionally rater.
    Returns ({resume_id: {posting_id: mean_grade}}, agreement_stats).
    """
    by_item: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    for r in rows:
        if str(r.get("grade", "")).strip() == "":
            continue
        by_item[(r["resume_id"], r["posting_id"])][r.get("rater") or "rater"] = int(float(r["grade"]))

    qrels: dict[str, dict[str, float]] = defaultdict(dict)
    for (rid, pid), grades in by_item.items():
        qrels[rid][pid] = sum(grades.values()) / len(grades)

    raters = sorted({rater for grades in by_item.values() for rater in grades})
    pairs = []
    for i in range(len(raters)):
        for j in range(i + 1, len(raters)):
            a, b = [], []
            for grades in by_item.values():
                if raters[i] in grades and raters[j] in grades:
                    a.append(grades[raters[i]])
                    b.append(grades[raters[j]])
            if a:
                pairs.append({
                    "raters": (raters[i], raters[j]), "n": len(a),
                    "exact_agreement": sum(x == y for x, y in zip(a, b)) / len(a),
                    "weighted_kappa": cohen_kappa(a, b),
                })
    stats = {"raters": raters, "n_items": len(by_item),
             "n_multi_rated": sum(1 for g in by_item.values() if len(g) > 1), "pairs": pairs}
    return dict(qrels), stats
