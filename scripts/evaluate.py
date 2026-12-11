"""Evaluate BM25 vs embeddings vs hybrid with NDCG@k / P@k / MAP / MRR.

Relevance judgments ("qrels") come from people rating postings for each sample resume
(see scripts/make_pool.py and the /label page in app.py). Ratings are 0 = not relevant,
1 = somewhat relevant, 2 = very relevant; several raters' grades are averaged.

    python scripts/evaluate.py                                  # human ratings in data/judgments/
    python scripts/evaluate.py --qrels silver                   # weak title-based labels (sanity check only)
    python scripts/evaluate.py --qrels data/judgments/alice.csv data/judgments/bob.csv

Writes results/eval_<qrels>.md and .json.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jobfit.io import load_postings, load_resumes  # noqa: E402
from jobfit.metrics import aggregate_judgments, evaluate_run  # noqa: E402
from jobfit.ranker import JobFit  # noqa: E402


def silver_qrels(postings, targets: dict) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    for rid, spec in targets.items():
        if rid.startswith("_"):
            continue
        q = {}
        for p in postings:
            title = " " + re.sub(r"\s+", " ", p.title.lower()) + " "
            if any(pat in title for pat in spec["relevant"]):
                q[p.id] = 2.0
            elif any(pat in title for pat in spec["related"]):
                q[p.id] = 1.0
            else:
                q[p.id] = 0.0
        qrels[rid] = q
    return qrels


def load_judgment_files(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        with path.open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                r.setdefault("rater", path.stem)
                if not r.get("rater"):
                    r["rater"] = path.stem
                rows.append(r)
    return rows


def mean_metrics(per_query: dict[str, dict]) -> dict:
    keys = next(iter(per_query.values())).keys()
    return {k: float(np.mean([m[k] for m in per_query.values()])) for k in keys}


def fmt_table(rows: list[tuple[str, dict]], keys: list[str]) -> str:
    head = "| System | " + " | ".join(keys) + " |"
    sep = "|---|" + "---|" * len(keys)
    best = {k: max(m[k] for _, m in rows) for k in keys}
    lines = [head, sep]
    for name, m in rows:
        cells = [(f"**{m[k]:.3f}**" if abs(m[k] - best[k]) < 1e-9 else f"{m[k]:.3f}") for k in keys]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--postings", default=str(ROOT / "data/postings.jsonl"))
    ap.add_argument("--resumes", default=str(ROOT / "data/resumes"))
    ap.add_argument("--qrels", nargs="*", default=None,
                    help="judgment CSVs (resume_id,posting_id,grade[,rater]) or 'silver'. "
                         "Default: every CSV in data/judgments/ except pool.csv")
    ap.add_argument("--alpha", type=float, default=0.5, help="hybrid weight on BM25")
    ap.add_argument("--k", type=int, nargs="+", default=[5, 10])
    ap.add_argument("--threshold", type=float, default=1.0, help="grade needed to count as relevant for P@k/MAP")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    postings = load_postings(args.postings)
    resumes = load_resumes(args.resumes)
    by_id = {p.id: p for p in postings}

    agreement = None
    if args.qrels == ["silver"]:
        targets = json.loads((Path(args.resumes) / "targets.json").read_text(encoding="utf-8"))
        qrels = silver_qrels(postings, targets)
        label = "silver"
        print("NOTE: silver labels are derived from posting titles; they are a sanity check, "
              "not a substitute for human relevance ratings.\n")
    else:
        paths = [Path(p) for p in args.qrels] if args.qrels else \
            sorted(p for p in (ROOT / "data/judgments").glob("*.csv") if p.name != "pool.csv")
        if not paths:
            sys.exit("No judgment files found in data/judgments/. Collect ratings first "
                     "(python scripts/make_pool.py, then the /label page of app.py), or run with --qrels silver.")
        qrels, agreement = aggregate_judgments(load_judgment_files(paths))
        label = "human"
    qrels = {rid: {pid: g for pid, g in q.items() if pid in by_id} for rid, q in qrels.items() if rid in resumes}
    qrels = {rid: q for rid, q in qrels.items() if q}
    if not qrels:
        sys.exit("No judgments match the resumes/postings given.")

    fit = JobFit(postings)
    ids = [p.id for p in postings]
    runs: dict[str, dict[str, list[str]]] = {}
    alpha_runs: dict[float, dict[str, list[str]]] = {}
    alphas = [round(a, 1) for a in np.linspace(0, 1, 11)]

    def ranking(scores):
        return [ids[i] for i in np.argsort(-scores, kind="stable")]

    for rid in qrels:
        rep = fit.represent(resumes[rid])
        bm = fit.bm25_scores(rep)
        emb_c = fit.embedding_scores(rep, "centroid")
        emb_m = fit.embedding_scores(rep, "maxsim")
        fit.emb_mode = "centroid"
        systems = {
            "BM25": bm,
            "Embeddings (centroid)": emb_c,
            "Embeddings (max-sim)": emb_m,
            f"Hybrid (alpha={args.alpha})": fit.combine(bm, emb_c, "hybrid", args.alpha),
            f"Hybrid max-sim (alpha={args.alpha})": fit.combine(bm, emb_m, "hybrid", args.alpha),
            "Reciprocal-rank fusion": fit.combine(bm, emb_c, "rrf"),
        }
        for name, s in systems.items():
            runs.setdefault(name, {})[rid] = ranking(s)
        for a in alphas:
            alpha_runs.setdefault(a, {})[rid] = ranking(fit.combine(bm, emb_c, "hybrid", a))
    fit.embedder.save()

    keys = [f"NDCG@{k}" for k in args.k] + [f"P@{k}" for k in args.k] + ["MAP", "MRR"]
    results, per_query_all = [], {}
    for name, run in runs.items():
        per_query = {rid: evaluate_run(run[rid], qrels[rid], args.k, args.threshold) for rid in qrels}
        per_query_all[name] = per_query
        results.append((name, mean_metrics(per_query)))
    sweep = []
    for a, run in alpha_runs.items():
        per_query = {rid: evaluate_run(run[rid], qrels[rid], args.k, args.threshold) for rid in qrels}
        sweep.append((f"alpha={a:.1f}" + (" (embeddings only)" if a == 0 else " (BM25 only)" if a == 1 else ""),
                      mean_metrics(per_query)))

    n_judged = sum(len(q) for q in qrels.values())
    n_rel = sum(1 for q in qrels.values() for g in q.values() if g >= args.threshold)
    md = [f"# JobFit evaluation ({label} labels)", "",
          f"- Postings: {len(postings)}  |  Resumes (queries): {len(qrels)}  |  Judged pairs: {n_judged}"
          f"  |  Relevant (grade >= {args.threshold}): {n_rel}",
          "- Metrics are averaged over resumes. Unjudged postings count as not relevant.", ""]
    if label == "silver":
        md += ["> Silver labels come from matching posting titles to each resume's target role. "
               "They only sanity-check the pipeline; report the human-label results.", ""]
    if agreement:
        md += ["## Rater agreement", "",
               f"Raters: {', '.join(agreement['raters'])}. Items rated: {agreement['n_items']} "
               f"({agreement['n_multi_rated']} by more than one rater).", ""]
        for pr in agreement["pairs"]:
            md.append(f"- {pr['raters'][0]} vs {pr['raters'][1]}: n={pr['n']}, exact agreement "
                      f"{pr['exact_agreement']:.2f}, quadratic-weighted kappa {pr['weighted_kappa']:.2f}")
        md.append("")
    md += ["## Systems", "", fmt_table(results, keys), "",
           "## Hybrid weight sweep (score = alpha * BM25 + (1 - alpha) * embeddings)", "",
           fmt_table(sweep, keys), "",
           "## Per-resume NDCG@10", ""]
    names = list(runs)
    md.append("| Resume | " + " | ".join(names) + " |")
    md.append("|---|" + "---|" * len(names))
    for rid in qrels:
        md.append(f"| {rid} | " + " | ".join(f"{per_query_all[n][rid].get('NDCG@10', float('nan')):.3f}" for n in names) + " |")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"eval_{label}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / f"eval_{label}.json").write_text(json.dumps({
        "labels": label, "systems": dict(results), "alpha_sweep": dict(sweep),
        "per_resume": per_query_all, "agreement": agreement}, indent=2), encoding="utf-8")
    print("\n".join(md))
    print(f"\nSaved {out / f'eval_{label}.md'}")


if __name__ == "__main__":
    main()
