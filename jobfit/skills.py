"""Skill extraction from postings and resume-vs-posting skill-gap analysis.

Two complementary extractors:
  1. Lexicon matching (high precision): ~160 canonical skills with aliases, so "JS",
     "Postgres" and "RESTful services" map to JavaScript / PostgreSQL / REST APIs.
  2. Keyphrase extraction (recall for skills the lexicon does not know, e.g.
     "financial reporting", "root cause analysis"): KeyBERT-style. Candidate 1-3-gram
     phrases are taken from the posting's requirement lines, embedded, scored by cosine
     similarity to the requirements as a whole, and picked with MMR for diversity.

Every posting line is tagged as required / preferred / mentioned using section headers
("Requirements:", "Nice to have:", ...) and line cues ("a plus", "must have", ...), so the
gap report can say which missing skills actually matter.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .skills_lexicon import IMPLIED_BY, LEXICON
from .text import BOILERPLATE_RE, STOPWORDS, chunk_text, split_lines, tokenize

IMPORTANCE_RANK = {"required": 3, "preferred": 2, "mentioned": 1}


# =========================================================================== lexicon

@dataclass(frozen=True)
class SkillHit:
    name: str
    group: str
    start: int
    end: int
    surface: str


@lru_cache(maxsize=1)
def _matchers():
    alias_to_entry: dict[str, dict] = {}
    cs_alias_to_entry: dict[str, dict] = {}
    for entry in LEXICON:
        for a in entry["aliases"]:
            alias_to_entry.setdefault(a, entry)
        for a in entry["case_sensitive_aliases"]:
            cs_alias_to_entry.setdefault(a, entry)

    def build(aliases, flags):
        alts = "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
        return re.compile(rf"(?<![A-Za-z0-9+#])(?:{alts})(?![A-Za-z0-9+#&]|-[A-Za-z])", flags)

    ci = build(alias_to_entry, re.IGNORECASE)
    cs = build(cs_alias_to_entry, 0)
    groups = {e["name"]: (e["group"], e["loose_group"]) for e in LEXICON}
    return ci, alias_to_entry, cs, cs_alias_to_entry, groups


def _at_sentence_start(text: str, start: int, end: int) -> bool:
    """True if a match begins a sentence and is not followed by list punctuation.

    Used for case-sensitive aliases that are also English words: "Go above and beyond",
    "Excel in a fast-paced role" are skipped, while "Go, Python, Java" is kept.
    """
    before = text[:start].rstrip(" \t\"'(")
    if before and before[-1] not in ".!?:\n•":
        return False
    after = text[end:].lstrip(" \t")
    return not (after == "" or after[0] in ",/;)|\n")


def find_skills(text: str) -> list[SkillHit]:
    """All lexicon skill mentions in `text` (non-overlapping, longest match wins)."""
    ci, ci_map, cs, cs_map, groups = _matchers()
    hits: list[SkillHit] = []
    for m in ci.finditer(text):
        e = ci_map[m.group(0).lower()]
        hits.append(SkillHit(e["name"], e["group"], m.start(), m.end(), m.group(0)))
    for m in cs.finditer(text):
        if _at_sentence_start(text, m.start(), m.end()):
            continue
        e = cs_map[m.group(0)]
        hits.append(SkillHit(e["name"], e["group"], m.start(), m.end(), m.group(0)))
    hits.sort(key=lambda h: (h.start, -(h.end - h.start)))
    result, last_end = [], -1
    for h in hits:
        if h.start >= last_end:
            result.append(h)
            last_end = h.end
    return result


def skill_set(text: str) -> set[str]:
    return {h.name for h in find_skills(text)}


def skill_group(name: str) -> tuple[str, bool]:
    return _matchers()[4].get(name, ("", True))


# =========================================================================== sections

_PREF_HDR = re.compile(r"prefer|nice[- ]to[- ]have|bonus (points|skills|if)|\bplus(es)?\b|desired|desirable|additional (skills|qualifications)", re.I)
_REQ_HDR = re.compile(
    r"requir|qualification|must[- ]haves?|what you('ll| will)? (need|bring|have)|what we('re| are) looking for|"
    r"who you are|you (have|bring|should have|will need)|\bskills\b|experience|competenc|education|about you|"
    r"ideal candidate|knowledge|technical|tech stack|our stack|tools", re.I)
_RESP_HDR = re.compile(r"responsibilit|what you('ll| will) do|duties|day[- ]to[- ]day|the role|your role|job description|"
                       r"overview|summary|in this role|position|the job|what you'll be doing|impact", re.I)
_OTHER_HDR = re.compile(r"benefit|perks|about (us|the company|the team|[A-Z])|compensation|salary|pay|why|location|"
                        r"equal|who we are|our (company|mission|culture)|schedule|travel", re.I)

_PREF_CUE = re.compile(r"\bprefer|\ba plus\b|\bis a plus|\bplus\b|nice[- ]to[- ]have|\bbonus\b|\bdesired\b|\bideally\b|"
                       r"\bfamiliarity\b|\bexposure to\b", re.I)
_REQ_CUE = re.compile(r"\brequired\b|\bmust\b|proficien|experience (with|in|using|building|developing)|knowledge of|"
                      r"strong (understanding|background|knowledge|skills)|expertise|skilled in|"
                      r"\bdegree in\b|\byears? of\b|working knowledge|solid understanding", re.I)


def _header_kind(line: str) -> str | None:
    words = line.rstrip(":").split()
    if not words or len(words) > 8:
        return None
    looks_like_header = line.endswith((":", "?")) or (line.istitle() and len(words) <= 5) or line.isupper()
    if not looks_like_header:
        return None
    if _PREF_HDR.search(line):
        return "preferred"
    if _OTHER_HDR.search(line):
        return "other"
    if _RESP_HDR.search(line):
        return "responsibilities"
    if _REQ_HDR.search(line):
        return "required"
    return "other" if line.endswith((":", "?")) else None


@dataclass
class TaggedLine:
    text: str
    section: str        # required | preferred | responsibilities | other | none
    importance: str     # required | preferred | mentioned


def tag_lines(text: str) -> list[TaggedLine]:
    """Split a posting into lines and tag each with how important its content is."""
    out: list[TaggedLine] = []
    section = "none"
    for line in split_lines(text):
        kind = _header_kind(line)
        if kind is not None:
            section = kind
            continue
        if BOILERPLATE_RE.search(line):
            imp = "mentioned"
        elif section == "preferred":
            imp = "preferred"
        elif section == "required":
            imp = "preferred" if _PREF_CUE.search(line) else "required"
        elif section == "other":
            imp = "mentioned"
        else:  # responsibilities / no header: rely on cues in the line itself
            if _PREF_CUE.search(line):
                imp = "preferred"
            elif _REQ_CUE.search(line):
                imp = "required"
            else:
                imp = "mentioned"
        out.append(TaggedLine(line, section, imp))
    return out


def requirement_lines(text: str) -> list[TaggedLine]:
    lines = tag_lines(text)
    req = [l for l in lines if l.importance in ("required", "preferred")]
    return req or lines


# =========================================================================== keyphrases

_GENERIC = frozenset("""
ability able abilities above accordance accuracy across activities additional advanced also applicable
applicant applicants apply area areas around attention attitude background bachelor bachelor's bachelors
basic benefits best candidate candidates capabilities capability capable career certain challenges
closely collaborate collaborative collaboratively college combination communicate communication company
comparable comprehensive computer concepts consider core current customer customers daily day deadlines
degree demonstrate demonstrated detail detail-oriented develop developing different diploma diverse
driven duties dynamic eager education effective effectively eg employee employees ensure entry environment
environments equivalent established etc every excellent exceptional excited experience experienced
experiences expert expertise exposure familiar familiarity fast fast-paced field focus following
functional general global goal goals good grade graduate great ground growth hands-on help high highly
ideal ideally including independently individual individuals industry information interest interested
internship interpersonal job junior key knowledge knowledgeable large learn learning least level like
looking major manage management manner master's masters may meet member members minimum motivated
multiple must need needed needs new office one opportunities opportunity oral organization organizational
organized orientation oriented others paced part passion passionate people perform performance plus
position positive practical practices preferred previous prior priorities problem problems process
processes professional proficiency proficient program programs project projects proven quality
quickly related relevant required requirement requirements responsibilities responsibility results role
school self self-motivated self-starter senior set similar skill skills solid solve solving someone
specific stakeholders standards start strong student students success successful support supporting
systems take talented task tasks team teams thinking time tools track understanding university use
used using various verbal well willing willingness within work working works world written year years
designer developer engineer analyst manager intern interns scientist specialist coordinator consultant
representative assistant associate director administrator architect lead technician officer tech stack
fundamentals principles portfolio record mindset ethic setting settings track basics concept
development developers designs engineering engineer engineers programming software
technology technologies technical analysis analytical data business product products service services
solutions solution application applications platform platforms system build building implement
""".split())

_VERBS = frozenset("""
create creating build develop design designing collaborate collaborating showcase showcasing ensure
ensuring maintain maintaining manage write implement implementing drive deliver delivering partner own
provide providing participate assist communicate communicating translate conduct identify identifying
analyze analyzing review reviewing test troubleshoot document coordinate prepare monitor monitoring research
contribute contributing join apply demonstrate understand grow improve improving optimize define plan
execute establish leverage leveraging utilize utilizing deploy perform performing lead leading oversee
make making guarantee enable enabling support supporting solve solving bring help helping keep architect
architecting serve serving shape shaping set work activate purchase
""".split())

# "-ing" words that are fine at the start of a keyphrase ("marketing analytics", "pricing models").
_ING_OK = frozenset("""
marketing accounting manufacturing engineering banking clustering modeling modelling computing networking
pricing billing printing staffing nursing programming scheduling forecasting budgeting auditing recruiting
underwriting
""".split())

_US_STATES = frozenset("""
AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK
OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC US USA
""".split())

_BENEFIT_WORDS = frozenset("""
paid bonus coverage holidays holiday vacation insurance medical dental vision pto salary wage wages pay
description job jobs client clients compensation commission
""".split())

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9+#./'-]*[A-Za-z0-9+#]|[A-Za-z]")


def _looks_like_named_term(word: str) -> bool:
    """Single-word keyphrases are kept only when they look like a named tool/standard."""
    return (len(word) >= 2 and word.isupper() and word.isalpha()) or \
           (any(c.isupper() for c in word[1:]) and any(c.islower() for c in word)) or \
           any(c.isdigit() for c in word[1:])


def keyphrase_candidates(lines: list[str]) -> dict[str, int]:
    """1-3-gram candidate phrases (original casing) with their frequencies."""
    known = {a for e in LEXICON for a in e["aliases"]}
    cands: dict[str, int] = {}
    for line in lines:
        # Blank out lexicon skills first so they do not leak partial phrases ("Adobe Creative").
        for hit in reversed(find_skills(line)):
            line = line[:hit.start] + " , " + line[hit.end:]
        for segment in re.split(r"[,;:()\[\]|/]|\band\b|\bor\b|\s-\s|\.\s", line):
            words = _WORD_RE.findall(segment)
            for n in (1, 2, 3):
                for i in range(len(words) - n + 1):
                    gram = words[i:i + n]
                    low = [w.lower() for w in gram]
                    if any(w in STOPWORDS for w in low):
                        continue
                    if low[0] in _GENERIC or low[-1] in _GENERIC:
                        continue
                    if all(w in _GENERIC for w in low):
                        continue
                    if n == 1 and not _looks_like_named_term(gram[0]):
                        continue
                    if any(("." in w or "'" in w or w.endswith("-level")) for w in low):
                        continue
                    if low[0] in _VERBS or low[-1] in _VERBS or low[0].endswith("ly"):
                        continue
                    if n > 1 and low[0].endswith("ing") and low[0] not in _ING_OK:
                        continue
                    if any(w in _US_STATES for w in gram) or any(w in _BENEFIT_WORDS for w in low):
                        continue
                    # ID codes (R10041177, W2) and words glued by scraping ("teamsA").
                    if any(sum(c.isdigit() for c in w) >= 3 or re.fullmatch(r"[A-Z]\d", w)
                           or re.search(r"[a-z]{2}[A-Z]$", w) for w in gram):
                        continue
                    # Three-word phrases are mostly sentence fragments unless they name things.
                    if n == 3 and sum(any(c.isupper() for c in w) for w in gram) < 2:
                        continue
                    phrase = " ".join(gram)
                    pl = phrase.lower()
                    if pl in known or any(w in known for w in low) or len(pl) < 3:
                        continue
                    if find_skills(phrase):
                        continue
                    cands[phrase] = cands.get(phrase, 0) + 1
    return cands


def extract_keyphrases(lines: list[str], embedder, top_n: int = 6, diversity: float = 0.5,
                       min_score: float = 0.35) -> list[tuple[str, float]]:
    """KeyBERT-style keyphrases: relevance to the requirements, de-duplicated with MMR."""
    cands = keyphrase_candidates(lines)
    if not cands or embedder is None:
        return []
    # Merge case variants ("Data Governance" / "data governance").
    merged: dict[str, tuple[str, int]] = {}
    for phrase, freq in cands.items():
        key = phrase.lower()
        best, f = merged.get(key, (phrase, 0))
        merged[key] = (best, f + freq)
    phrases = [p for p, _ in merged.values()]
    freqs = np.array([f for _, f in merged.values()], dtype=float)

    doc_vec = embedder.encode(["\n".join(lines)[:2000]])[0]
    cand_vecs = embedder.encode(phrases)
    relevance = cand_vecs @ doc_vec
    # Mild boost for phrases repeated in the posting, and for multi-word phrases.
    lengths = np.array([len(p.split()) for p in phrases], dtype=float)
    score = relevance * (1.0 + 0.15 * np.log1p(freqs - 1)) * (1.0 + 0.05 * (lengths - 1))

    order = list(np.argsort(-score))
    selected: list[int] = []
    while order and len(selected) < top_n:
        if not selected:
            best = order[0]
        else:
            sims_to_sel = cand_vecs[order] @ cand_vecs[selected].T
            mmr = (1 - diversity) * score[order] - diversity * sims_to_sel.max(axis=1)
            best = order[int(np.argmax(mmr))]
        order.remove(best)
        if score[best] < min_score:
            break
        # Skip phrases that are sub/super-strings of one already chosen.
        pl = phrases[best].lower()
        if any(pl in phrases[s].lower() or phrases[s].lower() in pl for s in selected):
            continue
        selected.append(best)
    return [(phrases[i], float(score[i])) for i in selected]


# =========================================================================== gap report

@dataclass
class PostingSkill:
    name: str
    importance: str             # required | preferred | mentioned
    source: str                 # lexicon | keyphrase
    evidence: str               # the posting line it came from
    group: str = ""
    count: int = 1


@dataclass
class SkillStatus:
    skill: PostingSkill
    status: str                 # have | related | missing
    note: str = ""              # e.g. "you list GCP", or the closest resume line


@dataclass
class SkillReport:
    items: list[SkillStatus] = field(default_factory=list)

    def by_status(self, status: str) -> list[SkillStatus]:
        return [i for i in self.items if i.status == status]

    @property
    def have(self):
        return self.by_status("have")

    @property
    def related(self):
        return self.by_status("related")

    @property
    def missing(self):
        return self.by_status("missing")

    @property
    def coverage(self) -> float | None:
        """Importance-weighted share of the posting's skills the resume covers."""
        weights = {"required": 2.0, "preferred": 1.0, "mentioned": 0.5}
        credit = {"have": 1.0, "related": 0.5, "missing": 0.0}
        total = sum(weights[i.skill.importance] for i in self.items)
        if not total:
            return None
        return sum(weights[i.skill.importance] * credit[i.status] for i in self.items) / total


def extract_posting_skills(text: str, embedder=None, max_keyphrases: int = 6) -> list[PostingSkill]:
    lines = tag_lines(text)
    found: dict[str, PostingSkill] = {}
    for line in lines:
        for hit in find_skills(line.text):
            cur = found.get(hit.name)
            if cur is None:
                found[hit.name] = PostingSkill(hit.name, line.importance, "lexicon", line.text, hit.group)
            else:
                cur.count += 1
                if IMPORTANCE_RANK[line.importance] > IMPORTANCE_RANK[cur.importance]:
                    cur.importance, cur.evidence = line.importance, line.text
    skills = list(found.values())

    if embedder is not None and max_keyphrases:
        req = [l for l in lines if l.importance in ("required", "preferred")]
        source_lines = req or [l for l in lines if l.section != "other" and not BOILERPLATE_RE.search(l.text)] or lines
        for phrase, _ in extract_keyphrases([l.text for l in source_lines], embedder, top_n=max_keyphrases):
            line = next((l for l in source_lines if phrase in l.text), source_lines[0])
            skills.append(PostingSkill(phrase, line.importance, "keyphrase", line.text))

    skills.sort(key=lambda s: (-IMPORTANCE_RANK[s.importance], s.source != "lexicon", -s.count, s.name.lower()))
    return skills


def gap_report(posting_skills: list[PostingSkill], resume_text: str, resume_chunks: list[str] | None = None,
               resume_vecs: np.ndarray | None = None, embedder=None,
               related_threshold: float = 0.45) -> SkillReport:
    """Classify each posting skill as have / related / missing for this resume.

    * have    - the skill (or one of its aliases) appears in the resume, or is implied by a
                more specific one (pandas => Data Analysis, Flask => Backend Development); for keyphrases,
                all of the phrase's content words appear in the resume.
    * related - the resume has a sibling skill from the same family (AWS vs GCP,
                PostgreSQL vs MySQL), or a resume line is semantically close to the
                phrase (cosine >= related_threshold).
    * missing - neither.
    """
    resume_hits = find_skills(resume_text)
    resume_skills = {h.name for h in resume_hits}
    resume_by_group: dict[str, list[str]] = {}
    for h in resume_hits:
        group, loose = skill_group(h.name)
        if not loose:
            resume_by_group.setdefault(group, [])
            if h.name not in resume_by_group[group]:
                resume_by_group[group].append(h.name)
    resume_tokens = set(tokenize(resume_text))

    sem_sims = None
    if embedder is not None and resume_vecs is not None and len(resume_vecs):
        phrase_vecs = embedder.encode([s.name for s in posting_skills]) if posting_skills else None
        if phrase_vecs is not None:
            sem_sims = phrase_vecs @ resume_vecs.T

    report = SkillReport()
    for idx, skill in enumerate(posting_skills):
        status, note = "missing", ""
        if skill.source == "lexicon":
            group, loose = skill_group(skill.name)
            implied = sorted(IMPLIED_BY.get(skill.name, set()) & resume_skills)
            if skill.name in resume_skills:
                status = "have"
            elif implied:
                status, note = "have", "implied by " + ", ".join(implied[:3])
            elif not loose and resume_by_group.get(group):
                status, note = "related", "you list " + ", ".join(resume_by_group[group][:3])
        else:
            words = set(tokenize(skill.name))
            if words and words <= resume_tokens:
                status = "have"
        if status == "missing" and sem_sims is not None and skill.source == "keyphrase":
            j = int(np.argmax(sem_sims[idx]))
            if sem_sims[idx, j] >= related_threshold:
                status, note = "related", f"closest resume line: “{_shorten(resume_chunks[j])}”"
        report.items.append(SkillStatus(skill, status, note))
    return report


def _shorten(s: str, n: int = 90) -> str:
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def resume_chunks(text: str) -> list[str]:
    return chunk_text(text, max_words=40, min_words=3)


def posting_requirement_chunks(text: str) -> list[str]:
    req = requirement_lines(text)
    return chunk_text("\n".join(l.text for l in req), max_words=50, min_words=4, drop_boilerplate=True)


__all__ = [
    "SkillHit", "find_skills", "skill_set", "tag_lines", "requirement_lines", "extract_keyphrases",
    "PostingSkill", "SkillStatus", "SkillReport", "extract_posting_skills", "gap_report",
    "resume_chunks", "posting_requirement_chunks", "IMPORTANCE_RANK",
]
