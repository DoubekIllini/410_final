"""JobFit ranker: BM25 + sentence embeddings + hybrid fusion, with explanations.

    fit = JobFit(postings)                     # builds the BM25 index
    matches = fit.rank(resume_text, method="hybrid", alpha=0.5, top_k=10)
    for m in matches:
        print(m.rank, m.posting.title, m.score, [s.skill.name for s in m.skills.missing])

Methods
  bm25       Okapi BM25 with the whole resume as the query (exact keyword evidence).
  embedding  Cosine similarity of sentence embeddings. Each document is split into short
             chunks; `emb_mode="centroid"` compares mean chunk vectors, `"maxsim"`
             averages, over the posting's chunks, each chunk's best match in the resume.
  hybrid     alpha * norm(bm25) + (1 - alpha) * norm(embedding), scores normalized per
             query (min-max by default) so the two scales are comparable.
  rrf        Reciprocal-rank fusion of the two rankings (a parameter-light baseline).
"""
from __future__ import annotations

from collections import Counter
import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .bm25 import BM25
from .embeddings import Embedder, normalize_rows
from .skills import _GENERIC as GENERIC_WORDS
from .skills import (SkillReport, extract_posting_skills, gap_report, posting_requirement_chunks,
                     resume_chunks)
from .text import chunk_text, light_stem, tokenize, tokenize_with_surface

METHODS = ("bm25", "embedding", "hybrid", "rrf")


@dataclass
class Posting:
    id: str
    title: str
    description: str
    company: str | None = None
    location: str | None = None
    url: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        parts = [self.title, self.description]
        skills = self.extra.get("skills_desc")
        if skills:
            parts.append("Skills:\n" + skills)
        return "\n".join(p for p in parts if p)

    def to_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "company": self.company, "location": self.location,
                "url": self.url, "description": self.description, **self.extra}


@dataclass
class ResumeRepr:
    text: str
    tokens: list[str]
    surface: dict[str, str]
    chunks: list[str] | None = None
    chunk_vecs: np.ndarray | None = None
    centroid: np.ndarray | None = None


@dataclass
class SemanticPair:
    requirement: str
    resume_line: str
    similarity: float
    different_wording: bool


@dataclass
class Match:
    rank: int
    index: int
    posting: Posting
    score: float
    bm25: float
    bm25_norm: float
    embedding: float | None
    embedding_norm: float | None
    keywords: list[tuple[str, float]] = field(default_factory=list)
    semantic_pairs: list[SemanticPair] = field(default_factory=list)
    skills: SkillReport | None = None

    def to_dict(self) -> dict:
        d = {
            "rank": self.rank, "score": round(self.score, 4), "bm25": round(self.bm25, 3),
            "bm25_norm": round(self.bm25_norm, 3),
            "embedding": None if self.embedding is None else round(self.embedding, 4),
            "embedding_norm": None if self.embedding_norm is None else round(self.embedding_norm, 3),
            "posting": {k: v for k, v in self.posting.to_dict().items() if k != "description"},
            "keywords": [w for w, _ in self.keywords],
            "semantic_matches": [
                {"requirement": p.requirement, "resume": p.resume_line, "similarity": round(p.similarity, 3),
                 "different_wording": p.different_wording} for p in self.semantic_pairs],
        }
        if self.skills is not None:
            d["skills"] = {
                status: [{"skill": s.skill.name, "importance": s.skill.importance, "source": s.skill.source,
                          "note": s.note} for s in self.skills.by_status(status)]
                for status in ("have", "related", "missing")
            }
            d["skill_coverage"] = None if self.skills.coverage is None else round(self.skills.coverage, 3)
        return d


_SENIOR_RE = re.compile(r"\b(senior|sr\.?|staff|principal|director|head of|vp|vice president|chief|lead)\b", re.I)


def is_entry_level(p: Posting) -> bool:
    """Heuristic filter for students: drops senior / staff / director-level postings."""
    level = (p.extra.get("experience_level") or "").lower()
    if level in ("mid-senior level", "director", "executive"):
        return False
    return not _SENIOR_RE.search(p.title)


def _content_words(text: str) -> set[str]:
    """Stemmed words minus generic job-ad vocabulary ("experience", "skills", ...)."""
    return {light_stem(w) for w in tokenize(text, stem=False) if w not in GENERIC_WORDS}


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-12:
        return np.zeros_like(x, dtype=float)
    return (x - lo) / (hi - lo)


def zscore(x: np.ndarray) -> np.ndarray:
    sd = float(np.std(x))
    if sd < 1e-12:
        return np.zeros_like(x, dtype=float)
    return (x - float(np.mean(x))) / sd


def ranks_of(scores: np.ndarray) -> np.ndarray:
    """1-based rank of each item when sorted by descending score."""
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


class JobFit:
    def __init__(self, postings: list[Posting], embedder: Embedder | None | str = "auto",
                 k1: float = 1.2, b: float = 0.75, alpha: float = 0.5, emb_mode: str = "centroid",
                 norm: str = "minmax", max_chunks: int = 80):
        if not postings:
            raise ValueError("need at least one posting")
        self.postings = postings
        self.alpha = alpha
        self.emb_mode = emb_mode
        self.norm = norm
        self.max_chunks = max_chunks
        self.embedder = Embedder() if embedder == "auto" else embedder
        self.bm25 = BM25(k1=k1, b=b).fit([tokenize(p.text) for p in postings])
        self._chunk_vecs: list[np.ndarray] | None = None
        self._centroids: np.ndarray | None = None
        self._req_cache: dict[int, tuple[list[str], np.ndarray]] = {}
        self._skill_cache: dict[int, list] = {}

    # ------------------------------------------------------------------ embeddings
    @property
    def has_embeddings(self) -> bool:
        return self.embedder is not None

    def _ensure_posting_embeddings(self) -> None:
        if self._centroids is not None or self.embedder is None:
            return
        all_chunks, spans = [], []
        for p in self.postings:
            chunks = chunk_text(p.text, drop_boilerplate=True)[: self.max_chunks] or [p.title]
            spans.append((len(all_chunks), len(all_chunks) + len(chunks)))
            all_chunks.extend(chunks)
        vecs = self.embedder.encode(all_chunks)
        self._chunk_vecs = [vecs[s:e] for s, e in spans]
        self._centroids = normalize_rows(np.stack([v.mean(axis=0) for v in self._chunk_vecs]))
        self.embedder.save()

    def represent(self, resume_text: str) -> ResumeRepr:
        pairs = tokenize_with_surface(resume_text)
        surface_counts: dict[str, Counter] = {}
        for stem, surf in pairs:
            surface_counts.setdefault(stem, Counter())[surf] += 1
        rep = ResumeRepr(text=resume_text, tokens=[s for s, _ in pairs],
                         surface={s: c.most_common(1)[0][0] for s, c in surface_counts.items()})
        if self.embedder is not None:
            rep.chunks = resume_chunks(resume_text) or [resume_text[:500]]
            rep.chunk_vecs = self.embedder.encode(rep.chunks)
            rep.centroid = normalize_rows(rep.chunk_vecs.mean(axis=0, keepdims=True))[0]
        return rep

    # ------------------------------------------------------------------ scoring
    def bm25_scores(self, rep: ResumeRepr) -> np.ndarray:
        return self.bm25.scores(rep.tokens)

    def embedding_scores(self, rep: ResumeRepr, mode: str | None = None) -> np.ndarray:
        if self.embedder is None:
            raise RuntimeError("embedding scores need an embedder (sentence-transformers)")
        self._ensure_posting_embeddings()
        mode = mode or self.emb_mode
        if mode == "centroid":
            return self._centroids @ rep.centroid
        if mode == "maxsim":
            return np.array([float((pv @ rep.chunk_vecs.T).max(axis=1).mean()) for pv in self._chunk_vecs])
        if mode == "mixed":
            return 0.5 * self.embedding_scores(rep, "centroid") + 0.5 * self.embedding_scores(rep, "maxsim")
        raise ValueError(f"unknown emb_mode {mode!r}")

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        return zscore(x) if self.norm == "zscore" else minmax(x)

    def combine(self, bm25: np.ndarray, emb: np.ndarray | None, method: str, alpha: float | None = None) -> np.ndarray:
        alpha = self.alpha if alpha is None else alpha
        if method == "bm25":
            return bm25
        if emb is None:
            raise RuntimeError(f"method {method!r} needs embeddings")
        if method == "embedding":
            return emb
        if method == "hybrid":
            return alpha * self._normalize(bm25) + (1 - alpha) * self._normalize(emb)
        if method == "rrf":
            k = 60
            return 1.0 / (k + ranks_of(bm25)) + 1.0 / (k + ranks_of(emb))
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")

    def scores(self, resume_text: str, method: str = "hybrid", alpha: float | None = None) -> np.ndarray:
        rep = self.represent(resume_text)
        bm = self.bm25_scores(rep)
        emb = self.embedding_scores(rep) if method != "bm25" else None
        return self.combine(bm, emb, method, alpha)

    # ------------------------------------------------------------------ ranking
    def rank(self, resume_text: str, method: str = "hybrid", alpha: float | None = None, top_k: int | None = 10,
             explain: bool = True, keep: Callable[[Posting], bool] | None = None) -> list[Match]:
        """Rank all postings for a resume. `keep` optionally filters postings (applied before top_k)."""
        if method != "bm25" and self.embedder is None:
            method = "bm25"
        rep = self.represent(resume_text)
        bm = self.bm25_scores(rep)
        emb = self.embedding_scores(rep) if self.embedder is not None else None
        final = self.combine(bm, emb, method, alpha)
        bm_n = minmax(bm)
        emb_n = minmax(emb) if emb is not None else None
        order = np.argsort(-final, kind="stable")
        if keep is not None:
            order = np.array([i for i in order if keep(self.postings[i])], dtype=int)
        if top_k:
            order = order[:top_k]
        matches = []
        for r, i in enumerate(order, start=1):
            m = Match(rank=r, index=int(i), posting=self.postings[i], score=float(final[i]),
                      bm25=float(bm[i]), bm25_norm=float(bm_n[i]),
                      embedding=None if emb is None else float(emb[i]),
                      embedding_norm=None if emb_n is None else float(emb_n[i]))
            if explain:
                self.explain(rep, m)
            matches.append(m)
        if self.embedder is not None:
            self.embedder.save()
        return matches

    # ------------------------------------------------------------------ explanations
    def posting_skills(self, i: int):
        if i not in self._skill_cache:
            p = self.postings[i]
            # The title is left out so it is not mistaken for a skill keyphrase.
            body = p.description + ("\nSkills:\n" + p.extra["skills_desc"] if p.extra.get("skills_desc") else "")
            self._skill_cache[i] = extract_posting_skills(body, embedder=self.embedder)
        return self._skill_cache[i]

    def _requirement_vectors(self, i: int) -> tuple[list[str], np.ndarray]:
        if i not in self._req_cache:
            chunks = posting_requirement_chunks(self.postings[i].text)[:60]
            vecs = self.embedder.encode(chunks) if chunks else np.zeros((0, 1))
            self._req_cache[i] = (chunks, vecs)
        return self._req_cache[i]

    def explain(self, rep: ResumeRepr, m: Match, n_keywords: int = 10, n_pairs: int = 3,
                pair_threshold: float = 0.30) -> Match:
        contrib = self.bm25.term_contributions(rep.tokens, m.index)[:n_keywords]
        m.keywords = [(rep.surface.get(t, t), s) for t, s in contrib]

        if self.embedder is not None and rep.chunk_vecs is not None:
            chunks, vecs = self._requirement_vectors(m.index)
            if len(chunks):
                sims = vecs @ rep.chunk_vecs.T
                best = sims.argmax(axis=1)
                best_sim = sims.max(axis=1)
                used_resume = set()
                for j in np.argsort(-best_sim):
                    if best_sim[j] < pair_threshold or len(m.semantic_pairs) >= n_pairs:
                        break
                    r = int(best[j])
                    if r in used_resume:
                        continue
                    used_resume.add(r)
                    a, b = _content_words(chunks[j]), _content_words(rep.chunks[r])
                    overlap = len(a & b) / max(1, min(len(a), len(b)))
                    m.semantic_pairs.append(SemanticPair(chunks[j], rep.chunks[r], float(best_sim[j]), overlap < 0.25))

        m.skills = gap_report(self.posting_skills(m.index), rep.text, rep.chunks, rep.chunk_vecs, self.embedder)
        return m
