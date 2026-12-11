import numpy as np
import pytest

from jobfit.io import parse_pasted_postings
from jobfit.ranker import JobFit, Posting, is_entry_level, minmax

POSTINGS = [
    Posting("be", "Backend Engineer Intern", "Requirements:\n- Python and Flask\n- PostgreSQL\n- Docker is a plus"),
    Posting("fe", "Frontend Developer", "Requirements:\n- React and TypeScript\n- CSS"),
    Posting("rn", "Registered Nurse", "Provide patient care. BLS certification required."),
]
RESUME = "Built REST APIs in Python with Flask and PostgreSQL. Containerized services with Docker."


def test_bm25_only_ranking_and_explanations():
    fit = JobFit(POSTINGS, embedder=None)
    matches = fit.rank(RESUME, method="hybrid", top_k=3)  # falls back to BM25 without an embedder
    assert [m.posting.id for m in matches][0] == "be"
    top = matches[0]
    assert "flask" in [w for w, _ in top.keywords]
    assert {s.skill.name for s in top.skills.have} >= {"Python", "Flask", "PostgreSQL", "Docker"}
    assert top.to_dict()["rank"] == 1


@pytest.mark.parametrize("method", ["embedding", "hybrid", "rrf"])
def test_all_methods_with_fake_embedder(fake_embedder, method):
    fit = JobFit(POSTINGS, embedder=fake_embedder)
    matches = fit.rank(RESUME, method=method, top_k=None)
    assert len(matches) == 3
    assert matches[0].posting.id == "be"
    assert matches[-1].posting.id == "rn"


def test_hybrid_alpha_extremes_equal_single_methods(fake_embedder):
    fit = JobFit(POSTINGS, embedder=fake_embedder)
    rep = fit.represent(RESUME)
    bm, emb = fit.bm25_scores(rep), fit.embedding_scores(rep)
    assert np.allclose(fit.combine(bm, emb, "hybrid", 1.0), minmax(bm))
    assert np.allclose(fit.combine(bm, emb, "hybrid", 0.0), minmax(emb))


def test_keep_filter_and_entry_level():
    postings = POSTINGS + [Posting("sr", "Senior Staff Backend Engineer", "Python Flask PostgreSQL Docker")]
    fit = JobFit(postings, embedder=None)
    ids = [m.posting.id for m in fit.rank(RESUME, top_k=None, explain=False, keep=is_entry_level)]
    assert "sr" not in ids and "be" in ids


def test_parse_pasted_postings():
    ps = parse_pasted_postings("Backend Intern\nPython please\n---\nChef\nCook food\n")
    assert [p.title for p in ps] == ["Backend Intern", "Chef"]
    assert ps[0].description == "Python please"
