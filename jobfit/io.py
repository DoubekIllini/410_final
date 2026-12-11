"""Loading resumes (txt / md / pdf / docx) and postings (jsonl / json / csv / folder / pasted text)."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

from .ranker import Posting

_TITLE_KEYS = ("title", "position_title", "job_title", "position")
_DESC_KEYS = ("description", "job_description", "text", "body")
_COMPANY_KEYS = ("company", "company_name", "employer")


def _first(d: dict, keys) -> str | None:
    for k in keys:
        v = d.get(k)
        if v not in (None, ""):
            return str(v)
    return None


def posting_from_dict(d: dict, fallback_id: str) -> Posting:
    title = _first(d, _TITLE_KEYS) or "Untitled posting"
    desc = _first(d, _DESC_KEYS) or ""
    known = set(_TITLE_KEYS + _DESC_KEYS + _COMPANY_KEYS + ("id", "job_id", "location", "url"))
    return Posting(
        id=str(d.get("id") or d.get("job_id") or fallback_id),
        title=re.sub(r"\s*\ufffd\s*", " - ", title).strip(),
        description=desc,
        company=_first(d, _COMPANY_KEYS),
        location=d.get("location"),
        url=d.get("url"),
        extra={k: v for k, v in d.items() if k not in known and v not in (None, "")},
    )


def load_postings(path: str | Path) -> list[Posting]:
    path = Path(path)
    if path.is_dir():
        out = []
        for f in sorted(path.iterdir()):
            if f.suffix.lower() in (".txt", ".md"):
                text = f.read_text(encoding="utf-8", errors="replace")
                lines = text.strip().splitlines()
                title = lines[0].strip("# ").strip() if lines else f.stem
                out.append(Posting(id=f.stem, title=title, description="\n".join(lines[1:])))
        return out
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open(encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
    elif suffix == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
    elif suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
    else:
        raise ValueError(f"unsupported postings file: {path} (use .jsonl, .json, .csv or a folder of .txt)")
    return [posting_from_dict(r, f"p{i}") for i, r in enumerate(rows)]


def parse_pasted_postings(text: str) -> list[Posting]:
    """Postings pasted into one box, separated by a line of --- (or ===).

    The first non-empty line of each block is used as the title.
    """
    blocks = re.split(r"^\s*(?:-{3,}|={3,})\s*$", text, flags=re.MULTILINE)
    out = []
    for block in blocks:
        lines = [l for l in block.strip().splitlines()]
        if not lines or not "".join(lines).strip():
            continue
        title = lines[0].strip("# ").strip()
        desc = "\n".join(lines[1:]).strip() or title
        pid = "pasted-" + hashlib.sha1(block.encode("utf-8")).hexdigest()[:8]
        out.append(Posting(id=pid, title=title[:120], description=desc))
    return out


def postings_from_upload(filename: str, data: bytes) -> list[Posting]:
    suffix = Path(filename).suffix.lower()
    text = data.decode("utf-8", errors="replace")
    if suffix == ".jsonl":
        rows = [json.loads(l) for l in text.splitlines() if l.strip()]
    elif suffix == ".json":
        rows = json.loads(text)
    elif suffix == ".csv":
        rows = list(csv.DictReader(io.StringIO(text)))
    else:
        return parse_pasted_postings(text)
    return [posting_from_dict(r, f"u{i}") for i, r in enumerate(rows)]


# --------------------------------------------------------------------------- resumes

def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _docx_text(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        xml = z.read("word/document.xml").decode("utf-8", errors="replace")
    xml = re.sub(r"</w:p>", "\n", xml)
    xml = re.sub(r"<w:tab/>", "\t", xml)
    text = re.sub(r"<[^>]+>", "", xml)
    import html
    return html.unescape(text)


def resume_text_from_bytes(filename: str, data: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return _pdf_text(data)
    if suffix == ".docx":
        return _docx_text(data)
    return data.decode("utf-8", errors="replace")


def load_resume(path: str | Path) -> str:
    path = Path(path)
    return resume_text_from_bytes(path.name, path.read_bytes())


def load_resumes(folder: str | Path) -> dict[str, str]:
    """All resumes in a folder, keyed by file stem."""
    out = {}
    for f in sorted(Path(folder).iterdir()):
        if f.suffix.lower() in (".txt", ".md", ".pdf", ".docx"):
            out[f.stem] = load_resume(f)
    return out
