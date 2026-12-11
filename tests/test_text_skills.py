from jobfit.skills import extract_posting_skills, find_skills, gap_report, skill_set, tag_lines
from jobfit.text import chunk_text, clean_text, light_stem, tokenize


def test_clean_text_repairs_run_together_postings():
    t = clean_text("solutionsRequirements:Bachelor\ufffds degree in CS. Experience with JavaScript and PowerPoint")
    assert "solutions\nRequirements:\nBachelor's" in t
    assert "JavaScript" in t and "PowerPoint" in t


def test_tokenize_keeps_tech_tokens_and_stems_consistently():
    toks = tokenize("Built REST APIs with Node.js, C++ and C#; developing databases")
    assert "node.js" in toks and "c++" in toks and "c#" in toks
    assert light_stem("developing") == light_stem("developed") == light_stem("develop")
    assert light_stem("databases") == light_stem("database")


def test_lexicon_aliases_and_ambiguous_words():
    assert skill_set("Proficient in JS, Postgres and k8s; RESTful services") >= {
        "JavaScript", "PostgreSQL", "Kubernetes", "REST APIs"}
    # English words that are also skill names must not match out of context.
    assert skill_set("Spring 2025 internship. You will excel in a fast-paced role and react quickly.") == set()
    assert "Go" not in skill_set("Go above and beyond for customers.")
    assert "Go" in skill_set("Languages: Python, Go, Java")
    assert "C" not in skill_set("We use C++ daily")
    assert [h.name for h in find_skills("regression testing")] == ["Manual QA"]


def test_sections_mark_required_and_preferred():
    text = "About us:\nWe like Python.\nRequirements:\n- Java experience\nNice to have:\n- Kubernetes"
    imps = {l.text: l.importance for l in tag_lines(text)}
    assert imps["We like Python."] == "mentioned"
    assert imps["Java experience"] == "required"
    assert imps["Kubernetes"] == "preferred"
    skills = {s.name: s.importance for s in extract_posting_skills(text)}
    assert skills == {"Java": "required", "Kubernetes": "preferred", "Python": "mentioned"}


def test_gap_report_have_related_implied_missing():
    posting = "Requirements:\n- Backend service development\n- AWS\n- Data analysis\n- Kafka"
    resume = "Built REST APIs in Flask. Deployed on Google Cloud. pandas, SQL."
    report = gap_report(extract_posting_skills(posting), resume)
    status = {i.skill.name: (i.status, i.note) for i in report.items}
    assert status["Backend Development"][0] == "have" and "Flask" in status["Backend Development"][1]
    assert status["AWS"] == ("related", "you list Google Cloud")
    assert status["Data Analysis"][0] == "have"
    assert status["Kafka"][0] == "missing"
    assert 0 < report.coverage < 1


def test_chunking_merges_fragments_and_drops_boilerplate():
    text = "Skills:\nPython\n\nWe are an equal opportunity employer regardless of race or religion."
    chunks = chunk_text(text, drop_boilerplate=True)
    assert all("equal opportunity" not in c for c in chunks)
    assert any("Python" in c for c in chunks)
