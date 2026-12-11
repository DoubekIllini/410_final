"""Download a few hundred public job postings for the JobFit corpus.

Source: the public LinkedIn Job Postings (2023-24) dataset mirrored on Hugging Face as
`datastax/linkedin_job_listings` (~124k postings). We query it through the Hugging Face
datasets-server REST API, so no extra packages or API keys are needed.

The corpus is deliberately mixed: mostly tech / internship-style roles (the target use
case) plus non-tech "distractor" roles, so that ranking quality is actually measurable.

Usage:
    python scripts/fetch_postings.py                 # writes data/postings.jsonl
    python scripts/fetch_postings.py --per-query 15 --out data/postings.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://datasets-server.huggingface.co/filter"
DATASET = "datastax/linkedin_job_listings"

# (title ILIKE pattern, how many to keep). Patterns are DuckDB ILIKE expressions.
QUERIES: list[tuple[str, int]] = [
    # --- target: tech internships / entry-level tech -------------------------
    ("%software%intern%", 30),
    ("%data%intern%", 15),
    ("%machine learning%", 20),
    ("%data scientist%", 20),
    ("%data analyst%", 20),
    ("%data engineer%", 15),
    ("%backend%", 12),
    ("%back end%", 6),
    ("%frontend%", 10),
    ("%front end%", 8),
    ("%full stack%", 15),
    ("%devops%", 12),
    ("%cloud engineer%", 10),
    ("%security analyst%", 10),
    ("%product manager%", 12),
    ("%ux%designer%", 10),
    ("%qa engineer%", 8),
    ("%business analyst%", 12),
    ("%ios%developer%", 6),
    ("%android%", 6),
    ("%embedded%engineer%", 8),
    # --- distractors: non-tech roles -----------------------------------------
    ("%marketing coordinator%", 10),
    ("%registered nurse%", 8),
    ("%staff accountant%", 8),
    ("%sales representative%", 8),
    ("%mechanical engineer%", 8),
    ("%graphic designer%", 6),
    ("%financial analyst%", 8),
    ("%customer service%", 6),
]

MIN_DESCRIPTION_CHARS = 500


def fetch(where: str, length: int, offset: int = 0) -> dict:
    params = {
        "dataset": DATASET,
        "config": "default",
        "split": "train",
        "where": where,
        "offset": str(offset),
        "length": str(length),
    }
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            if 400 <= exc.code < 500 and exc.code != 429:
                raise RuntimeError(f"bad request for {where!r}: {exc}") from exc
            wait = 2 ** attempt
            print(f"  retry in {wait}s ({exc})", file=sys.stderr)
            time.sleep(wait)
        except Exception as exc:  # network hiccups
            wait = 2 ** attempt
            print(f"  retry in {wait}s ({exc})", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"failed to fetch {where!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/postings.jsonl")
    ap.add_argument("--per-query", type=int, default=None, help="override the per-query count")
    args = ap.parse_args()

    seen_ids: set[str] = set()
    seen_text: set[str] = set()
    postings: list[dict] = []

    for pattern, want in QUERIES:
        want = args.per_query or want
        where = f"\"title\" ILIKE '{pattern}'"
        data = fetch(where, length=min(100, want * 3))
        kept = 0
        for item in data.get("rows", []):
            row = item["row"]
            pid = str(row["job_id"])
            desc = (row.get("description") or "").strip()
            if len(desc) < MIN_DESCRIPTION_CHARS:
                continue
            key = (row.get("title") or "").lower() + "|" + desc[:300].lower()
            if pid in seen_ids or key in seen_text:
                continue
            seen_ids.add(pid)
            seen_text.add(key)
            postings.append({
                "id": pid,
                "title": (row.get("title") or "").strip(),
                "company": (row.get("company_name") or "").strip() or None,
                "location": row.get("location"),
                "experience_level": row.get("formatted_experience_level"),
                "url": row.get("job_posting_url"),
                "skills_desc": row.get("skills_desc"),
                "description": desc,
                "query": pattern,
            })
            kept += 1
            if kept >= want:
                break
        print(f"{pattern:28s} kept {kept:3d}  (matches: {data.get('num_rows_total')})")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for p in postings:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"\nWrote {len(postings)} postings to {out}")


if __name__ == "__main__":
    main()
