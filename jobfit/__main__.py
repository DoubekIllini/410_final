"""Command-line interface.

    python -m jobfit data/resumes/backend_swe.txt
    python -m jobfit my_resume.pdf --postings my_postings.csv --method hybrid --alpha 0.6 -k 5
    python -m jobfit my_resume.pdf --json > results.json
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from .io import load_postings, load_resume
from .ranker import METHODS, JobFit, is_entry_level

DEFAULT_POSTINGS = Path(__file__).resolve().parent.parent / "data" / "postings.jsonl"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m jobfit", description="Rank job postings by fit to a resume.")
    ap.add_argument("resume", help="resume file (.txt, .md, .pdf, .docx)")
    ap.add_argument("--postings", default=str(DEFAULT_POSTINGS),
                    help="postings file (.jsonl/.json/.csv) or folder of .txt files (default: bundled corpus)")
    ap.add_argument("--method", choices=METHODS, default="hybrid")
    ap.add_argument("--alpha", type=float, default=0.5, help="hybrid weight on BM25 (0 = embeddings only, 1 = BM25 only)")
    ap.add_argument("-k", "--top-k", type=int, default=10)
    ap.add_argument("--entry-only", action="store_true", help="hide senior / staff / director roles")
    ap.add_argument("--no-embeddings", action="store_true", help="BM25 only; does not load the neural model")
    ap.add_argument("--json", action="store_true", help="print JSON instead of a readable report")
    args = ap.parse_args(argv)

    postings = load_postings(args.postings)
    resume = load_resume(args.resume)
    fit = JobFit(postings, embedder=None if args.no_embeddings else "auto", alpha=args.alpha)
    method = "bm25" if args.no_embeddings else args.method
    matches = fit.rank(resume, method=method, top_k=args.top_k, keep=is_entry_level if args.entry_only else None)

    if args.json:
        json.dump({"method": method, "alpha": args.alpha, "results": [m.to_dict() for m in matches]},
                  sys.stdout, indent=2)
        print()
        return

    print(f"\nTop {len(matches)} of {len(postings)} postings  (method: {method}"
          + (f", alpha={args.alpha}" if method == "hybrid" else "") + ")\n")
    for m in matches:
        where = " | ".join(x for x in (m.posting.company, m.posting.location) if x)
        print(f"{m.rank:>2}. {m.posting.title}" + (f"  ({where})" if where else ""))
        parts = [f"score {m.score:.3f}", f"keyword {m.bm25_norm:.2f}"]
        if m.embedding_norm is not None:
            parts.append(f"meaning {m.embedding_norm:.2f}")
        if m.skills and m.skills.coverage is not None:
            parts.append(f"skill coverage {m.skills.coverage:.0%}")
        print("    " + " | ".join(parts))
        if m.keywords:
            print("    shared keywords: " + ", ".join(w for w, _ in m.keywords[:8]))
        for p in m.semantic_pairs[:2]:
            tag = "  [different wording]" if p.different_wording else ""
            print("    ~ " + textwrap.shorten(f"\"{p.requirement}\"  <->  \"{p.resume_line}\" ({p.similarity:.2f}){tag}", 150))
        if m.skills:
            def names(items):
                return ", ".join(s.skill.name + ("*" if s.skill.importance == "required" else "") for s in items)
            if m.skills.missing:
                print("    MISSING: " + names(m.skills.missing))
            if m.skills.related:
                print("    related: " + "; ".join(f"{s.skill.name} ({s.note})" for s in m.skills.related))
            if m.skills.have:
                print("    have:    " + names(m.skills.have))
        print()
    print("* = listed as required in the posting")


if __name__ == "__main__":
    main()
