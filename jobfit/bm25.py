"""Okapi BM25, implemented from scratch.

    score(D, Q) = sum_{t in Q}  IDF(t) * tf(t,D)*(k1+1) / (tf(t,D) + k1*(1 - b + b*|D|/avgdl))
                                       * qtf(t)*(k3+1) / (qtf(t) + k3)

IDF(t) = ln(1 + (N - df + 0.5) / (df + 0.5))  (the always-positive Lucene variant).

Because the "query" here is an entire resume (hundreds of terms), the query-term-frequency
factor with saturation k3 is kept: a skill mentioned 4 times on a resume should count more
than one mentioned once, but not 4x more.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np


@dataclass
class BM25:
    k1: float = 1.2
    b: float = 0.75
    k3: float = 8.0
    doc_freqs: list[Counter] = field(default_factory=list, repr=False)
    doc_len: np.ndarray = field(default=None, repr=False)
    df: Counter = field(default_factory=Counter, repr=False)
    idf: dict[str, float] = field(default_factory=dict, repr=False)
    avgdl: float = 0.0
    n_docs: int = 0

    def fit(self, docs: list[list[str]]) -> "BM25":
        self.doc_freqs = [Counter(d) for d in docs]
        self.doc_len = np.array([len(d) for d in docs], dtype=float)
        self.n_docs = len(docs)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0
        self.df = Counter()
        for counts in self.doc_freqs:
            self.df.update(counts.keys())
        self.idf = {
            t: math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for t, df in self.df.items()
        }
        # Inverted index: term -> (doc indices, term frequencies). Makes scoring a long
        # query against a few hundred docs fast without a dense term-doc matrix.
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for i, counts in enumerate(self.doc_freqs):
            for t, tf in counts.items():
                ids, tfs = postings.setdefault(t, ([], []))
                ids.append(i)
                tfs.append(tf)
        self._index = {t: (np.array(ids), np.array(tfs, dtype=float)) for t, (ids, tfs) in postings.items()}
        self._norm = self.k1 * (1.0 - self.b + self.b * self.doc_len / max(self.avgdl, 1e-9))
        return self

    def _query_weights(self, query: list[str]) -> dict[str, float]:
        qtf = Counter(query)
        return {t: (q * (self.k3 + 1.0)) / (q + self.k3) for t, q in qtf.items() if t in self.idf}

    def scores(self, query: list[str]) -> np.ndarray:
        """BM25 score of every document for this query."""
        out = np.zeros(self.n_docs)
        for t, qw in self._query_weights(query).items():
            ids, tfs = self._index[t]
            out[ids] += self.idf[t] * qw * tfs * (self.k1 + 1.0) / (tfs + self._norm[ids])
        return out

    def term_contributions(self, query: list[str], doc_index: int) -> list[tuple[str, float]]:
        """Per-term breakdown of one document's score, largest first (for explanations)."""
        counts = self.doc_freqs[doc_index]
        norm = self._norm[doc_index]
        contrib = []
        for t, qw in self._query_weights(query).items():
            tf = counts.get(t, 0)
            if tf:
                s = self.idf[t] * qw * tf * (self.k1 + 1.0) / (tf + norm)
                contrib.append((t, float(s)))
        contrib.sort(key=lambda x: -x[1])
        return contrib
