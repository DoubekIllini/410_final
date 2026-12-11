"""Build the pool of (resume, posting) pairs that human raters will judge.

Rating all ~330 postings for every resume is too much work, so we use standard TREC-style
pooling: for each resume, take the union of the top-N postings from BM25, embeddings and
the hybrid, plus a few random postings (so the pool is not only "things a system liked").
The pool is shuffled per resume so raters cannot tell which system found what.

    python scripts/make_pool.py --depth 15 --random 5     # writes data/judgments/pool.csv

Then raters use the /label page of app.py (python app.py, open http://127.0.0.1:5000/label),
which saves one CSV per rater in data/judgments/<rater>.csv for scripts/evaluate.py.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jobfit.io import load_postings, load_resumes  # noqa: E402
from jobfit.ranker import JobFit  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--postings", default=str(ROOT / "data/postings.jsonl"))
    ap.add_argument("--resumes", default=str(ROOT / "data/resumes"))
    ap.add_argument("--depth", type=int, default=15, help="top-N taken from each system")
    ap.add_argument("--random", type=int, default=5, help="extra random postings per resume")
    ap.add_argument("--seed", type=int, default=410)
    ap.add_argument("--out", default=str(ROOT / "data/judgments/pool.csv"))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    postings = load_postings(args.postings)
    resumes = load_resumes(args.resumes)
    fit = JobFit(postings)

    rows = []
    for rid, text in resumes.items():
        rep = fit.represent(text)
        bm = fit.bm25_scores(rep)
        emb = fit.embedding_scores(rep)
        pool: set[int] = set()
        for scores in (bm, emb, fit.combine(bm, emb, "hybrid")):
            pool.update(int(i) for i in np.argsort(-scores)[: args.depth])
        rest = [i for i in range(len(postings)) if i not in pool]
        pool.update(rng.sample(rest, min(args.random, len(rest))))
        items = sorted(pool)
        rng.shuffle(items)
        for i in items:
            p = postings[i]
            rows.append({"resume_id": rid, "posting_id": p.id, "title": p.title, "company": p.company or ""})
        print(f"{rid:14s} pool size {len(items)}")
    fit.embedder.save()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["resume_id", "posting_id", "title", "company"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} pairs to {out}")


if __name__ == "__main__":
    main()
