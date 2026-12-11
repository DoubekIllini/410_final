# JobFit: Matching Resumes to Job Postings

CS 410 course project · Evan Doubek (edoub)

You give JobFit a resume and a set of job postings. It **ranks the postings by fit** and explains each match:

- **Why it matches:** shared keywords (BM25) and requirement ↔ resume-line pairs that mean the same thing in different words (sentence embeddings). For example, the posting asks for *"backend service development"* and the resume says *"Built REST APIs in Flask"*.
- **What's missing:** the skills each posting asks for, marked as **have / related / missing** and as **required / preferred / mentioned**.
- **What to fix before applying:** the skills most often missing across your top matches.

## Presentation

**Video (overview + live demo):** https://www.youtube.com/watch?v=f3WRyDeL_p4

## Setup

```bash
pip install -r requirements.txt
```

Python 3.10+. The first run downloads the `all-MiniLM-L6-v2` embedding model (about 90 MB). Embeddings are cached in `.cache/`, so later runs are fast.

## Usage

**Web demo**

```bash
python app.py                 # open http://127.0.0.1:5000
```

Upload a resume (PDF, DOCX or TXT), paste one, or pick a sample. Then rank the built-in corpus of 327 postings, upload your own postings (`.jsonl` / `.json` / `.csv` with `title` and `description` columns), or paste postings separated by `---` lines.

**Command line**

```bash
python -m jobfit data/resumes/backend_swe.txt --entry-only -k 5
python -m jobfit my_resume.pdf --postings my_postings.csv --method bm25
python -m jobfit my_resume.pdf --json > results.json
```

**JSON API:** `POST /api/rank` with `{"resume": "...", "method": "hybrid", "alpha": 0.5, "top_k": 10}`.

## How it works

```
resume ─┬─ tokenize + light stemming ── BM25 (resume = query) ────────── keyword score ─┐
        │                                                                               ├─ min-max normalize
        └─ split into chunks ── MiniLM sentence embeddings ── cosine ── meaning score ──┘   α·BM25 + (1-α)·emb
                                                                                              │
posting ── section tagging (required / preferred / mentioned) ── skill lexicon + keyphrases ── gap report
```

| Module | What it does |
|---|---|
| [jobfit/text.py](jobfit/text.py) | Cleans scraped text, which has lost line breaks ("solutionsRequirements:Bachelor's"), without splitting camelCase names like JavaScript. Also has the tokenizer (keeps `c++`, `node.js`, `c#`), a light stemmer, and chunking for embeddings that drops EEO and benefits boilerplate. |
| [jobfit/bm25.py](jobfit/bm25.py) | Okapi BM25 written from scratch, with query-term saturation (k3), since the "query" is a whole resume. Also gives a per-term score breakdown for explanations. |
| [jobfit/embeddings.py](jobfit/embeddings.py) | Wrapper around sentence-transformers with a disk cache. Documents are scored by the cosine of their mean chunk vectors ("centroid"); a "max-sim" variant is also available. |
| [jobfit/ranker.py](jobfit/ranker.py) | `JobFit.rank()` with four methods: `bm25`, `embedding`, `hybrid` (default, α = 0.5) and `rrf` (reciprocal-rank fusion). Also builds the explanations. |
| [jobfit/skills.py](jobfit/skills.py), [skills_lexicon.py](jobfit/skills_lexicon.py) | Skill extraction. Combines a 164-skill lexicon with aliases (JS → JavaScript, Postgres → PostgreSQL), KeyBERT-style keyphrase extraction with MMR for skills the lexicon doesn't know, and required/preferred detection from section headers and cue phrases. The gap report uses skill families (AWS vs. GCP → *related*) and implications (pandas ⇒ Data Analysis). |
| [jobfit/metrics.py](jobfit/metrics.py) | NDCG@k, P@k, MAP, MRR, and Cohen's weighted kappa for rater agreement. |

## Data

- **Postings:** [data/postings.jsonl](data/postings.jsonl) holds 327 real postings from the public LinkedIn Job Postings 2023–24 dataset (Hugging Face mirror `datastax/linkedin_job_listings`), pulled by [scripts/fetch_postings.py](scripts/fetch_postings.py). The mix is deliberate: mostly tech internships and entry-level roles (software, data, ML, frontend, DevOps, security, PM, UX), plus non-tech roles (nursing, accounting, sales, marketing…) so that ranking has something to separate.
- **Resumes:** [data/resumes/](data/resumes/) holds five fictional sample resumes: backend SWE, data science, frontend, data analyst, marketing.

## Evaluation

BM25, embeddings and the fusion methods are compared with NDCG@5/10, P@5/10, MAP and MRR over the five sample resumes.

**Labels used: silver (title-based).** The proposal planned human relevance ratings. I built the tooling for them (below) but did not have time to collect them, so the results here use weak "silver" labels taken from posting titles. Each resume has a list of target and related job titles in [data/resumes/targets.json](data/resumes/targets.json). A posting whose title matches a target role gets grade 2 (a "Data Scientist" posting for the data-science resume), one matching a related role gets 1, and all others get 0. That gives 1,635 judged pairs (5 resumes × 327 postings), 470 of them relevant.

```bash
python scripts/evaluate.py --qrels silver     # writes results/eval_silver.md and .json
```

Full results, including an α sweep and a per-resume breakdown, are in [results/eval_silver.md](results/eval_silver.md):

| System | NDCG@5 | NDCG@10 | P@5 | P@10 | MAP |
|---|---|---|---|---|---|
| BM25 | 0.780 | 0.765 | 0.920 | 0.920 | 0.693 |
| Embeddings (centroid) | 0.756 | 0.723 | 0.960 | 0.920 | 0.722 |
| Embeddings (max-sim) | 0.644 | 0.603 | 0.840 | 0.780 | 0.611 |
| Hybrid, centroid (α = 0.5, the default) | 0.812 | 0.776 | 0.920 | 0.920 | **0.756** |
| Hybrid, max-sim (α = 0.5) | **0.886** | **0.787** | **1.000** | **0.960** | 0.742 |
| Reciprocal-rank fusion | 0.849 | 0.776 | 0.920 | 0.900 | 0.748 |

What the results show:

- **Combining the two signals beats either one alone.** All three fusion methods score higher than BM25 or embeddings alone on NDCG@5, NDCG@10 and MAP, which supports the project's hypothesis.
- **Max-sim embeddings are weak alone but strong when fused.** Max-sim is the worst single system, yet the hybrid built on it gets the best NDCG and precision. It seems to catch matches that BM25 misses rather than repeat them.
- **The choice of α is not delicate.** In the sweep, every α from 0.3 to 0.7 beats both pure systems on NDCG@5 and MAP.
- **The backend resume is the hardest.** On it, BM25 alone (NDCG@10 0.535) beats the hybrid (0.457). The title-based labels are also noisiest here. A "Machine Learning Engineer" posting gets no credit, while a "Frontend Software Engineer" posting counts as fully relevant because its title contains "software".
- MRR is 1.000 for every system, so all of them put a relevant posting first for every resume.

**Caveats.** These labels only check whether a posting's *title* matches the resume's target role. They can't tell when a posting with a matching title is a poor fit, or when a posting with a different title would suit the resume well. There are also only five resumes. Treat the numbers as evidence about the relative ranking of the systems, not as absolute quality.

**Human ratings (built, not yet collected).** To replace the silver labels with real judgments:

1. **Pool the candidates.** `python scripts/make_pool.py` takes the union of the top 15 postings from each system plus 5 random postings for each resume, which gives 151 pairs in [data/judgments/pool.csv](data/judgments/pool.csv).
2. **Collect ratings.** Each rater opens `http://127.0.0.1:5000/label`, enters a name and grades each pair 0 / 1 / 2. Postings are shown in random order, with no system scores, and the keyboard keys 0/1/2 work. Ratings save to `data/judgments/<name>.csv`.
3. **Evaluate.** `python scripts/evaluate.py` averages the raters' grades, reports their agreement (quadratic-weighted Cohen's kappa) and writes `results/eval_human.md`.

## Tests

```bash
python -m pytest -q
```

The tests cover BM25 against hand-computed scores, the metrics, text repair, skill matching (including words like "Spring 2025" and "excel in" that must not match), the gap report, and every ranking method. They use a fake embedder, so no model download is needed.

## Limitations

- The evaluation uses title-based silver labels over five resumes, not human relevance ratings (see [Evaluation](#evaluation)).
- Skill extraction uses a lexicon plus heuristics. Keyphrases sometimes pick up odd phrases, and skills the lexicon doesn't know are only caught by keyphrases.
- Ranking does not model seniority. The "entry-level only" filter is a title and experience-level heuristic.
- MiniLM similarities are low in absolute terms (≈ 0.3–0.6 even for good matches), so the scores shown in the UI are normalized relative to the other postings.

## Use of AI

I did all of the CS 410-relevant work by hand: the BM25 implementation, the embedding-based ranking and hybrid/RRF fusion, skill extraction and gap analysis, the evaluation design and metrics, and the analysis of results. I used AI (Claude) for minor help with that work, specifically:

- **Text cleanup and tokenization** ([jobfit/text.py](jobfit/text.py)):
  - debugging the repair of scraped postings with lost line breaks ("solutionsRequirements:Bachelor's"), which at first also split camelCase names like JavaScript and PowerPoint
  - working out whether the "�" character should become an apostrophe or a bullet
  - fixing the tokenizer regex so `c++`, `c#` and `node.js` stay single tokens and trailing periods are stripped
  - making the light stemmer consistent (develop / developing / developed, database / databases, running → run)
  - debugging chunking that glued short fragments onto EEO sentences, which was fixed by filtering boilerplate before merging
- **BM25** ([jobfit/bm25.py](jobfit/bm25.py)):
  - explaining why the classic BM25 IDF can go negative for common terms, and choosing the always-positive Lucene variant
  - explaining query-term saturation (k3) when the query is a whole resume
  - speeding up scoring with an inverted index and NumPy indexing
- **Skill extraction** ([jobfit/skills.py](jobfit/skills.py)):
  - debugging false skill matches on ordinary English ("Spring 2025", "excel in", "react quickly", "Go above and beyond", and "C" inside "C++") with regex lookarounds and a sentence-start check
  - filtering junk keyphrases (ID codes like R10041177, words glued together by scraping, US state codes, benefits words)
  - implementing MMR for the KeyBERT-style keyphrase selection
  - fixing the order of the section-header checks so headers like "Nice to have" and "About us" are tagged correctly

I used AI (Claude Code) for the non-course parts of the project: formatting and writing up this README, organizing and sorting the project's files and folders, and similar cleanup.
