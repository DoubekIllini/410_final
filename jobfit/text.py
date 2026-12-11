"""Text cleanup, tokenization (for BM25) and chunking (for embeddings)."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from .skills_lexicon import protected_words

# A standard English stopword list (SMART-lite) plus a few resume/job filler words.
STOPWORDS = frozenset("""
a about above after again against all also am an and any are aren't as at be because been
before being below between both but by can can't cannot could couldn't did didn't do does
doesn't doing don't down during each etc few for from further get got had hadn't has hasn't
have haven't having he he'd he'll he's her here here's hers herself him himself his how how's
i i'd i'll i'm i've if in into is isn't it it's its itself just let's may me might more most
must mustn't my myself no nor not of off on once only or other ought our ours ourselves out
over own per same shall shan't she she'd she'll she's should shouldn't so some such than that
that's the their theirs them themselves then there there's these they they'd they'll they're
they've this those through to too under until up upon us very via was wasn't we we'd we'll
we're we've were weren't what what's when when's where where's which while who who's whom why
why's will with within without won't would wouldn't you you'd you'll you're you've your yours
yourself yourselves e.g i.e
""".split())

# Tokens: letters/digits with internal ".", "+", "#" allowed (node.js, c++, c#, asp.net).
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#]*(?:\.[a-z0-9+#]+)*")
_CAMEL_RE = re.compile(r"[A-Za-z]*(?:[a-z][A-Z]|[A-Z]{2}[a-z])[A-Za-z]*")


@lru_cache(maxsize=1)
def _protected() -> frozenset[str]:
    return frozenset(protected_words())


def _split_camel_word(match: re.Match) -> str:
    word = match.group(0)
    if word.lower() in _protected():
        return word
    # Split at lower->Upper boundaries where the lowercase run is >= 3 chars long,
    # e.g. "solutionsRequirements" -> "solutions\nRequirements", but not "iPhone".
    word = re.sub(r"(?<=[a-z]{3})(?=[A-Z][a-z])", "\n", word)
    # "OpenCVExperience" -> "OpenCV\nExperience", "HRBenefits" -> "HR\nBenefits"
    return re.sub(r"(?<=[A-Z]{2})(?=[A-Z][a-z]{3,})", "\n", word)


def clean_text(text: str) -> str:
    """Normalize unicode and repair postings whose line breaks were lost when scraped.

    Scraped postings often look like "...solutionsRequirements:Bachelor's degree..." or
    "requirementsManage, clean, and transform data". We re-insert line breaks at those
    joins (while keeping genuine camelCase words like JavaScript / PowerPoint intact),
    and turn mojibake bullets ("�") into real bullets.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Mojibake: between letters it was an apostrophe; elsewhere usually a bullet.
    text = re.sub(r"(?<=[A-Za-z])�(?=[a-z])", "'", text)
    text = re.sub(r"\s*�\s*", "\n• ", text)
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    # "Requirements:Bachelor's" -> "Requirements:\nBachelor's"
    text = re.sub(r"(?<=[A-Za-z]):(?=[A-Z])", ":\n", text)
    # "...end of sentence.Next sentence" / "Why join us?Be at..." / "(In-Person)Company" -> newline
    text = re.sub(r"(?<=[a-z]{2})([.?!])(?=[A-Z][a-z])", "\\1\n", text)
    text = re.sub(r"\)(?=[A-Z][a-z])", ")\n", text)
    text = _CAMEL_RE.sub(_split_camel_word, text)
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------- tokens

def light_stem(word: str) -> str:
    """A small, predictable suffix stripper (plural / -ing / -ed / trailing e).

    It is deliberately conservative: anything containing digits or symbols (c++, node.js,
    python3) is left alone, as are short words. It only needs to be *consistent* so that
    "develop / developing / developed" and "database / databases" collide for BM25.
    """
    if len(word) <= 3 or not word.isalpha():
        return word
    if word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    for suffix in ("ing", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            stem = word[: -len(suffix)]
            if any(v in stem for v in "aeiouy"):
                word = stem
                if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "lsz":
                    word = word[:-1]  # running -> run, planning -> plan
            break
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    return word


def tokenize(text: str, stem: bool = True, keep_stopwords: bool = False) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    out = []
    for tok in tokens:
        tok = tok.strip(".")
        if not tok or (not keep_stopwords and tok in STOPWORDS):
            continue
        if tok.isdigit():
            continue
        out.append(light_stem(tok) if stem else tok)
    return out


def tokenize_with_surface(text: str) -> list[tuple[str, str]]:
    """(stem, surface form) pairs, used to explain BM25 matches with readable words."""
    pairs = []
    for tok in _TOKEN_RE.findall(text.lower()):
        tok = tok.strip(".")
        if tok and tok not in STOPWORDS and not tok.isdigit():
            pairs.append((light_stem(tok), tok))
    return pairs


# --------------------------------------------------------------------------- chunks

_BULLET_RE = re.compile(r"^\s*(?:[•●▪◦‣⁃·*\-–—>]+|\d+[.)])\s+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9\"(])")

BOILERPLATE_RE = re.compile(
    r"equal (employment )?opportunity|regardless of (race|age|sex)|without regard to|"
    r"reasonable accommodation|e-verify|affirmative action|protected veteran|"
    r"sexual orientation|gender identity|national origin|drug[- ]free|background check|"
    r"privacy (policy|notice)|applicants with disabilities|pay transparency|"
    r"click (here|apply)|apply now|benefits include|401\(?k\)?|paid time off|dental",
    re.IGNORECASE,
)


def split_lines(text: str) -> list[str]:
    """Split cleaned text into logical lines (paragraphs / bullets), bullets stripped."""
    lines = []
    for raw in clean_text(text).split("\n"):
        line = _BULLET_RE.sub("", raw).strip()
        if line:
            lines.append(line)
    return lines


def chunk_text(text: str, max_words: int = 60, min_words: int = 4,
               drop_boilerplate: bool = False) -> list[str]:
    """Split a resume or posting into short, self-contained chunks for embedding.

    Lines are split into sentences; very short fragments are merged into their
    neighbour; very long sentences are windowed. Optionally drops legal boilerplate
    (EEO statements, benefits) that would otherwise dilute a posting's embedding.
    """
    pieces: list[str] = []
    for line in split_lines(text):
        for sent in _SENT_SPLIT_RE.split(line):
            sent = sent.strip()
            if not sent:
                continue
            words = sent.split()
            if len(words) > max_words:
                step = max_words - 10
                for i in range(0, len(words), step):
                    pieces.append(" ".join(words[i:i + max_words]))
                    if i + max_words >= len(words):
                        break
            else:
                pieces.append(sent)

    if drop_boilerplate:
        # Filter before merging so a short fragment is never glued onto an EEO sentence.
        pieces = [p for p in pieces if not BOILERPLATE_RE.search(p)] or pieces

    chunks: list[str] = []
    buffer = ""
    for piece in pieces:
        candidate = f"{buffer} {piece}".strip() if buffer else piece
        if len(candidate.split()) < min_words:
            buffer = candidate
            continue
        chunks.append(candidate)
        buffer = ""
    if buffer:
        if chunks and len(chunks[-1].split()) + len(buffer.split()) <= max_words:
            chunks[-1] = f"{chunks[-1]} {buffer}"
        else:
            chunks.append(buffer)

    return chunks
