"""JobFit web demo.

    python app.py            # then open http://127.0.0.1:5000

Pages
  /                upload or paste a resume, pick the postings, get a ranked list with
                   explanations and missing skills
  /label           relevance-rating tool used to collect human judgments for evaluation
  /api/rank        JSON API: POST {"resume": "...", "method": "hybrid", "alpha": 0.5, "top_k": 10}
"""
from __future__ import annotations

import csv
import re
import threading
import time
from collections import Counter, OrderedDict
from pathlib import Path

from flask import Flask, abort, jsonify, redirect, render_template, request, url_for

from jobfit.embeddings import Embedder
from jobfit.io import load_postings, load_resumes, parse_pasted_postings, postings_from_upload, \
    resume_text_from_bytes
from jobfit.ranker import METHODS, JobFit, is_entry_level
from jobfit.skills import IMPORTANCE_RANK, skill_set
from jobfit.text import clean_text

ROOT = Path(__file__).resolve().parent
CORPUS_PATH = ROOT / "data" / "postings.jsonl"
RESUME_DIR = ROOT / "data" / "resumes"
JUDGMENT_DIR = ROOT / "data" / "judgments"
POOL_PATH = JUDGMENT_DIR / "pool.csv"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

_lock = threading.Lock()
_embedder: Embedder | None = None
_corpus_fit: JobFit | None = None
_custom_fits: "OrderedDict[str, JobFit]" = OrderedDict()   # small LRU for uploaded posting sets


def embedder() -> Embedder:
    global _embedder
    with _lock:
        if _embedder is None:
            _embedder = Embedder()
        return _embedder


def corpus_fit() -> JobFit:
    global _corpus_fit
    with _lock:
        if _corpus_fit is None:
            _corpus_fit = JobFit(load_postings(CORPUS_PATH), embedder=None)
    _corpus_fit.embedder = embedder()
    return _corpus_fit


def custom_fit(postings) -> JobFit:
    key = "|".join(p.id for p in postings)
    with _lock:
        if key in _custom_fits:
            _custom_fits.move_to_end(key)
            return _custom_fits[key]
    fit = JobFit(postings, embedder=embedder())
    with _lock:
        _custom_fits[key] = fit
        while len(_custom_fits) > 4:
            _custom_fits.popitem(last=False)
    return fit


def sample_resumes() -> dict[str, str]:
    return load_resumes(RESUME_DIR) if RESUME_DIR.exists() else {}


def fix_list(matches, limit: int = 8):
    """Skills most often missing across the top matches: 'what to fix before applying'."""
    counts: Counter = Counter()
    importance: dict[str, int] = {}
    for m in matches:
        for s in m.skills.missing:
            if s.skill.importance == "mentioned" and s.skill.source == "keyphrase":
                continue
            counts[s.skill.name] += 1
            importance[s.skill.name] = max(importance.get(s.skill.name, 0), IMPORTANCE_RANK[s.skill.importance])
    ranked = sorted(counts, key=lambda n: (-counts[n] * (1 + importance[n]), n))
    return [(n, counts[n], importance[n]) for n in ranked[:limit]]


# --------------------------------------------------------------------------- ranking UI

@app.get("/")
def index():
    n_corpus = sum(1 for _ in CORPUS_PATH.open(encoding="utf-8")) if CORPUS_PATH.exists() else 0
    return render_template("index.html", samples=sample_resumes(), n_corpus=n_corpus, methods=METHODS)


@app.post("/rank")
def rank():
    t0 = time.time()
    # ---- resume
    resume_text = ""
    upload = request.files.get("resume_file")
    if upload and upload.filename:
        try:
            resume_text = resume_text_from_bytes(upload.filename, upload.read())
        except Exception as exc:  # unreadable PDF etc.
            return render_template("error.html", message=f"Could not read {upload.filename}: {exc}"), 400
    if not resume_text.strip():
        resume_text = request.form.get("resume_text", "")
    if not resume_text.strip() and request.form.get("sample"):
        resume_text = sample_resumes().get(request.form["sample"], "")
    if not resume_text.strip():
        return render_template("error.html", message="Please upload, paste or pick a resume."), 400

    # ---- postings
    source = request.form.get("postings_source", "corpus")
    if source == "upload":
        f = request.files.get("postings_file")
        if not f or not f.filename:
            return render_template("error.html", message="Choose a postings file (.jsonl, .json, .csv or .txt)."), 400
        postings = postings_from_upload(f.filename, f.read())
        fit = custom_fit(postings) if postings else None
    elif source == "paste":
        postings = parse_pasted_postings(request.form.get("postings_text", ""))
        fit = custom_fit(postings) if postings else None
    else:
        fit = corpus_fit()
    if fit is None:
        return render_template("error.html", message="No postings found in what you provided."), 400

    method = request.form.get("method", "hybrid")
    if method not in METHODS:
        method = "hybrid"
    alpha = min(1.0, max(0.0, float(request.form.get("alpha", 0.5) or 0.5)))
    top_k = min(50, max(1, int(request.form.get("top_k", 10) or 10)))
    entry_only = bool(request.form.get("entry_only"))

    matches = fit.rank(resume_text, method=method, alpha=alpha, top_k=top_k,
                       keep=is_entry_level if entry_only else None)
    resume_skills = sorted(skill_set(resume_text), key=str.lower)
    return render_template(
        "results.html", matches=matches, method=method, alpha=alpha, top_k=top_k, entry_only=entry_only,
        n_postings=len(fit.postings), resume_skills=resume_skills, fixes=fix_list(matches),
        elapsed=time.time() - t0, clean_text=clean_text,
    )


@app.post("/api/rank")
def api_rank():
    data = request.get_json(force=True, silent=True) or {}
    resume = data.get("resume", "")
    if not resume.strip():
        return jsonify({"error": "missing 'resume' text"}), 400
    fit = corpus_fit()
    if data.get("postings"):
        from jobfit.io import posting_from_dict
        fit = custom_fit([posting_from_dict(p, f"api{i}") for i, p in enumerate(data["postings"])])
    method = data.get("method", "hybrid")
    if method not in METHODS:
        return jsonify({"error": f"method must be one of {METHODS}"}), 400
    matches = fit.rank(resume, method=method, alpha=data.get("alpha"), top_k=int(data.get("top_k", 10)),
                       keep=is_entry_level if data.get("entry_only") else None)
    return jsonify({"method": method, "results": [m.to_dict() for m in matches]})


# --------------------------------------------------------------------------- labeling UI

def _rater_name(raw: str) -> str:
    name = re.sub(r"[^a-z0-9_-]+", "", (raw or "").strip().lower().replace(" ", "_"))
    if not name or name == "pool":
        abort(400, "Pick a rater name made of letters, digits, - or _ (and not 'pool').")
    return name


def _load_pool() -> dict[str, list[dict]]:
    pool: dict[str, list[dict]] = {}
    if POOL_PATH.exists():
        with POOL_PATH.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                pool.setdefault(row["resume_id"], []).append(row)
    return pool


def _rater_file(rater: str) -> Path:
    return JUDGMENT_DIR / f"{rater}.csv"


def _load_grades(rater: str) -> dict[tuple[str, str], str]:
    path = _rater_file(rater)
    grades = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                grades[(row["resume_id"], row["posting_id"])] = row["grade"]
    return grades


def _save_grade(rater: str, resume_id: str, posting_id: str, grade: str) -> None:
    with _lock:
        grades = _load_grades(rater)
        grades[(resume_id, posting_id)] = grade
        JUDGMENT_DIR.mkdir(parents=True, exist_ok=True)
        with _rater_file(rater).open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["resume_id", "posting_id", "grade", "rater"])
            for (rid, pid), g in sorted(grades.items()):
                w.writerow([rid, pid, g, rater])


@app.get("/label")
def label_home():
    pool = _load_pool()
    rater = request.args.get("rater", "")
    progress = {}
    if rater:
        rater = _rater_name(rater)
        grades = _load_grades(rater)
        progress = {rid: sum((rid, r["posting_id"]) in grades for r in rows) for rid, rows in pool.items()}
    return render_template("label_home.html", pool=pool, rater=rater, progress=progress)


@app.route("/label/<rater>/<resume_id>", methods=["GET", "POST"])
def label_item(rater: str, resume_id: str):
    rater = _rater_name(rater)
    pool = _load_pool()
    if resume_id not in pool:
        abort(404)
    if request.method == "POST":
        grade = request.form.get("grade")
        if grade in ("0", "1", "2"):
            _save_grade(rater, resume_id, request.form["posting_id"], grade)
        return redirect(url_for("label_item", rater=rater, resume_id=resume_id, i=request.form.get("next_i")))

    rows = pool[resume_id]
    grades = _load_grades(rater)
    done = sum((resume_id, r["posting_id"]) in grades for r in rows)
    i = request.args.get("i", type=int)
    if i is None:
        i = next((k for k, r in enumerate(rows) if (resume_id, r["posting_id"]) not in grades), None)
        if i is None:
            return redirect(url_for("label_home", rater=rater))
    i = max(0, min(i, len(rows) - 1))
    row = rows[i]
    postings = {p.id: p for p in corpus_fit().postings}
    posting = postings.get(row["posting_id"])
    if posting is None:
        abort(404, "posting from the pool is not in data/postings.jsonl")
    resume_text = sample_resumes().get(resume_id, "")
    nxt = next((k for k in list(range(i + 1, len(rows))) + list(range(0, i))
                if (resume_id, rows[k]["posting_id"]) not in grades and k != i), None)
    return render_template(
        "label_item.html", rater=rater, resume_id=resume_id, resume_text=resume_text, posting=posting,
        posting_text=clean_text(posting.description), i=i, n=len(rows), done=done,
        current=grades.get((resume_id, row["posting_id"])), next_i=nxt if nxt is not None else "",
    )


@app.errorhandler(400)
@app.errorhandler(404)
def handle_error(err):
    return render_template("error.html", message=getattr(err, "description", str(err))), err.code


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    print("Warming up (loading the model and posting embeddings)...")
    corpus_fit()._ensure_posting_embeddings()
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
