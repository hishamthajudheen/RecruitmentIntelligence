"""
Resume Parser — converts resumes in any format into structured Candidate profiles.

Supported input formats:
  - PDF      (PyMuPDF primary, pdfplumber fallback, column-aware)
  - TXT/MD   (plain text, encoding-tolerant)
  - JSON     (pre-structured resume objects, e.g. JSON Resume schema)
  - CSV      (bulk datasets, flexible column names)
  - HTML     (LinkedIn exports, web resumes)
  - DOCX     (Word documents via python-docx)

Format adaptation strategy:
  1. Detect format from file extension / content signature
  2. Apply format-specific text extraction and pre-cleaning
  3. Normalise the raw text (encoding, layout noise, encoding artifacts)
  4. LLM extraction with explicit string-only schema
  5. Defensive post-processing (_flatten_list) guards Pydantic from dicts
"""

from __future__ import annotations

import json
import re
import unicodedata
import uuid
from pathlib import Path
from typing import Optional

import pymupdf as fitz  # PyMuPDF (fitz alias deprecated in 1.24+)
import pdfplumber

from models import Candidate
from utils import get_openai_client, get_logger

logger = get_logger(__name__)


def _openai():
    return get_openai_client()


# ---------------------------------------------------------------------------
# Format-specific text extraction
# ---------------------------------------------------------------------------

def _extract_pdf(path: Path) -> str:
    """Extract text from PDF. Tries PyMuPDF (column-aware) then pdfplumber."""
    try:
        doc = fitz.open(str(path))
        pages = []
        for page in doc:
            # "text" mode preserves reading order better than raw dict extraction
            pages.append(page.get_text("text"))
        doc.close()
        text = "\n".join(pages)
        if text.strip():
            return text
    except Exception as e:
        logger.warning("PyMuPDF failed for %s: %s — trying pdfplumber", path.name, e)

    with pdfplumber.open(str(path)) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def _extract_txt(path: Path) -> str:
    """Read plain text, trying common encodings."""
    for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            return path.read_text(encoding=enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def _extract_html(path: Path) -> str:
    """Strip HTML tags and decode entities."""
    try:
        from html.parser import HTMLParser

        class _Stripper(HTMLParser):
            def __init__(self):
                super().__init__()
                self._parts: list[str] = []
                self._skip_tags = {"script", "style", "head"}
                self._current_skip = False

            def handle_starttag(self, tag, attrs):
                if tag.lower() in self._skip_tags:
                    self._current_skip = True

            def handle_endtag(self, tag):
                if tag.lower() in self._skip_tags:
                    self._current_skip = False

            def handle_data(self, data):
                if not self._current_skip and data.strip():
                    self._parts.append(data.strip())

            def get_text(self) -> str:
                return "\n".join(self._parts)

        raw = _extract_txt(path)
        stripper = _Stripper()
        stripper.feed(raw)
        return stripper.get_text()
    except Exception as e:
        logger.warning("HTML extraction failed for %s: %s — falling back to raw text", path.name, e)
        return _extract_txt(path)


def _extract_docx(path: Path) -> str:
    """Extract text from a DOCX file using python-docx."""
    try:
        import docx  # python-docx
        doc = docx.Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except ImportError:
        logger.warning("python-docx not installed — install it with: pip install python-docx")
        raise ValueError("DOCX support requires python-docx. Run: pip install python-docx")
    except Exception as e:
        raise ValueError(f"Failed to read DOCX {path.name}: {e}") from e


def _extract_json(path: Path) -> str:
    """
    Convert a JSON resume object to readable text.
    Handles JSON Resume schema (https://jsonresume.org/) and flat dicts.
    """
    data = json.loads(_extract_txt(path))
    if isinstance(data, list):
        # List of resumes — take the first
        data = data[0] if data else {}
    return _json_resume_to_text(data)


def _json_resume_to_text(data: dict) -> str:
    """Flatten a JSON resume dict into a readable text block."""
    parts: list[str] = []

    def _add(label: str, value) -> None:
        if isinstance(value, str) and value.strip():
            parts.append(f"{label}: {value.strip()}")
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, str):
                    parts.append(f"{label}: {item}")
                elif isinstance(item, dict):
                    parts.append(f"{label}: {' | '.join(str(v) for v in item.values() if v)}")

    # JSON Resume standard fields
    basics = data.get("basics", data)
    _add("Name", basics.get("name", ""))
    _add("Email", basics.get("email", ""))
    _add("Location", basics.get("location", {}).get("city", "") if isinstance(basics.get("location"), dict) else basics.get("location", ""))
    _add("Summary", basics.get("summary", ""))

    for work in data.get("work", []):
        line = f"{work.get('position', '')} at {work.get('company', work.get('name', ''))} ({work.get('startDate', '')}–{work.get('endDate', 'Present')}): {work.get('summary', '')}"
        parts.append(f"Experience: {line.strip()}")
        for h in work.get("highlights", []):
            parts.append(f"  - {h}")

    for edu in data.get("education", []):
        line = f"{edu.get('studyType', '')} {edu.get('area', '')} at {edu.get('institution', '')} ({edu.get('endDate', '')})"
        parts.append(f"Education: {line.strip()}")

    skills_raw = data.get("skills", [])
    skill_names = []
    for s in skills_raw:
        if isinstance(s, str):
            skill_names.append(s)
        elif isinstance(s, dict):
            skill_names.append(s.get("name", ""))
            skill_names.extend(s.get("keywords", []))
    if skill_names:
        parts.append(f"Skills: {', '.join(filter(None, skill_names))}")

    for cert in data.get("certificates", data.get("certifications", [])):
        if isinstance(cert, str):
            parts.append(f"Certification: {cert}")
        elif isinstance(cert, dict):
            parts.append(f"Certification: {cert.get('name', '')} ({cert.get('date', '')})")

    for proj in data.get("projects", []):
        if isinstance(proj, str):
            parts.append(f"Project: {proj}")
        elif isinstance(proj, dict):
            desc = proj.get("description", proj.get("summary", ""))
            parts.append(f"Project: {proj.get('name', '')} — {desc}")

    # Fallback: any remaining string values at the top level not yet handled
    handled = {"basics", "work", "education", "skills", "certificates", "certifications", "projects"}
    for k, v in data.items():
        if k not in handled:
            _add(k.capitalize(), v)

    return "\n".join(parts)


def extract_text_from_file(path: Path) -> str:
    """Dispatch to the correct extractor based on file extension."""
    suffix = path.suffix.lower()
    dispatch = {
        ".pdf":  _extract_pdf,
        ".txt":  _extract_txt,
        ".md":   _extract_txt,
        ".html": _extract_html,
        ".htm":  _extract_html,
        ".docx": _extract_docx,
        ".json": _extract_json,
    }
    extractor = dispatch.get(suffix)
    if extractor is None:
        raise ValueError(
            f"Unsupported file type: '{suffix}'. "
            f"Supported: {', '.join(sorted(dispatch))}"
        )
    text = extractor(path)
    if not text.strip():
        raise ValueError(f"No text could be extracted from {path.name}")
    return text


# ---------------------------------------------------------------------------
# Pre-processing: format-agnostic noise removal applied before the LLM call
# ---------------------------------------------------------------------------

# Encoding artifact patterns commonly produced by PDF/HTML extraction
_ENCODING_ARTIFACTS = [
    (re.compile(r"\xef\xbc\u200b"), ""),         # Garbled fullwidth colon (ï¼​)
    (re.compile(r"\xe2\x80\x93"), "\u2013"),     # â€" → en-dash
    (re.compile(r"\xe2\x80\x99"), "\u2019"),     # â€™ → curly apostrophe
    (re.compile(r"\xe2\x80\x9c|\xe2\x80\x9d"), '"'),  # â€œ/â€ → straight quote
    (re.compile(r"Insta\s+ling"), "Installing"),  # OCR split word
    (re.compile(r"PowerShel\b"), "PowerShell"),   # OCR cut-off
    (re.compile(r"O fice\b"), "Office"),          # OCR space in word
    (re.compile(r"\ufffd"), ""),                  # Unicode replacement character
]

# Noise-only lines (headers/footers/page-numbers that add no signal)
_NOISE_LINE_PATTERN = re.compile(
    r"^\s*(page\s+\d+|confidential|curriculum vitae|resume|cv|\d{1,3})\s*$",
    re.IGNORECASE,
)


def _fix_encoding_artifacts(text: str) -> str:
    for pattern, replacement in _ENCODING_ARTIFACTS:
        text = pattern.sub(replacement, text)
    return text


def _remove_noise_lines(text: str) -> str:
    lines = text.splitlines()
    return "\n".join(l for l in lines if not _NOISE_LINE_PATTERN.match(l))


def _normalise_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]{2,}", " ", text)   # Multiple spaces/tabs → one
    text = re.sub(r"\n{3,}", "\n\n", text)   # 3+ blank lines → 2
    return text.strip()


def preprocess_resume_text(text: str) -> str:
    """
    Apply all format-agnostic pre-processing steps before LLM extraction.
    Safe to call on any format — each step is idempotent.
    """
    # 1. Unicode normalisation (handles accented chars, ligatures, etc.)
    text = unicodedata.normalize("NFKC", text)
    # 2. Fix common encoding artifacts from PDF/HTML extraction
    text = _fix_encoding_artifacts(text)
    # 3. Remove boilerplate noise lines
    text = _remove_noise_lines(text)
    # 4. Normalise whitespace
    text = _normalise_whitespace(text)
    return text


# ---------------------------------------------------------------------------
# LLM-based structured extraction
# ---------------------------------------------------------------------------

_EXTRACTION_SYSTEM = """You are a precise, format-agnostic resume parser.
Your job is to extract structured information from ANY resume format — including PDFs with
columns or tables, LinkedIn exports, academic CVs, functional resumes, plain text, DOCX,
HTML, and minimalist single-page resumes.

Return ONLY valid JSON with exactly these keys:

  name                — string: candidate's full name
  email               — string: candidate's email address
  skills              — list of strings: each item is ONE skill name (e.g. ["Python", "SQL", "Docker"])
  education           — list of strings: each item is ONE degree/qualification as a single sentence
                        (e.g. ["B.Sc. Computer Science, MIT, 2020"])
  experience          — list of strings: each item is ONE role as a single sentence summarising
                        title, employer, dates, and key contribution
                        (e.g. ["Senior Engineer at Acme Corp 2018–2022 — led cloud migration team"])
  projects            — list of strings: each item is ONE project as a single sentence
  certifications      — list of strings: each item is ONE certification as a single sentence
  industry            — string: primary industry (e.g. "Information Technology", "Finance")
  location            — string: the candidate's location, resolved in this priority order:
                          1. Explicit city or state written anywhere on the resume
                             (e.g. "Mumbai", "New York", "California", "TX").
                          2. City/state of the most recent college or university, using your
                             knowledge of where institutions are located
                             (e.g. "IIT Bombay" → "Mumbai", "MIT" → "Cambridge",
                              "Stanford University" → "Stanford", "UT Austin" → "Austin",
                              "Georgia Tech" → "Atlanta", "NIT Trichy" → "Tiruchirappalli").
                             Only use this if the institution has a single well-known campus.
                          3. Empty string if nothing can be determined with confidence.
                        IMPORTANT — do NOT infer location from employer/company names.
                        Companies like Google, Amazon, TCS, Infosys, Wipro, Accenture, Deloitte,
                        JP Morgan, etc. have offices in dozens of cities worldwide; using their
                        HQ would produce wrong results for most candidates. Skip company-based
                        inference entirely.
                        Return ONLY the city or state name — never include country.
                        Prefer city over state when both are available.
  years_of_experience — integer: total years of professional work experience.
                        Computation rules:
                          • Sum all non-overlapping paid roles (full-time or contract).
                          • Do NOT count internships, education, or side projects unless the
                            resume explicitly labels them as professional experience.
                          • If exact dates are present, compute the sum precisely.
                          • If only a summary clue exists (e.g. "10+ years experience",
                            "over a decade in finance"), use that number directly.
                          • If the candidate is clearly a fresher / student with no work history,
                            return 0.
                          • If roles are listed but no dates at all are present, estimate from
                            the number of roles and typical tenure (e.g. 3 roles, no dates → ~3).
                          • NEVER return null or omit this field — always return an integer ≥ 0.

RULES:
- Every element in every list MUST be a plain string — NEVER an object, dict, or nested list.
- If a section is absent or unclear, return an empty string or empty list.
- Infer skills from bullet points, project descriptions, and tool mentions even if no
  explicit "Skills" section exists.
- For functional/skills-based resumes without clear dates, still produce experience strings
  describing the role as best you can.
- Ignore page numbers, headers, footers, and decorative lines."""

_EXTRACTION_USER = "Resume text:\n\n{text}\n\nReturn only the JSON object."


def _flatten_list(items: list) -> list[str]:
    """
    Coerce every element to a plain string.
    Handles: str (pass-through), dict (smart join), list (recurse), anything else (str()).
    """
    result: list[str] = []
    for item in items:
        if isinstance(item, str):
            s = item.strip()
            if s:
                result.append(s)
        elif isinstance(item, dict):
            # Prefer high-signal keys first
            priority_keys = ("title", "position", "name", "institution", "company",
                             "summary", "description", "area", "degree")
            parts: list[str] = []
            # High-priority values first
            for k in priority_keys:
                v = item.get(k)
                if isinstance(v, str) and v.strip():
                    parts.append(v.strip())
            # Then all remaining string/list values
            for k, v in item.items():
                if k in priority_keys:
                    continue
                if isinstance(v, str) and v.strip():
                    parts.append(v.strip())
                elif isinstance(v, list):
                    parts.extend(str(x).strip() for x in v if x and str(x).strip())
            if parts:
                result.append(" — ".join(parts))
        elif isinstance(item, list):
            # Nested list — recurse
            result.extend(_flatten_list(item))
        else:
            s = str(item).strip()
            if s:
                result.append(s)
    return result


def parse_resume_with_llm(resume_text: str) -> dict:
    """Call GPT-4o-mini to extract structured fields from pre-processed resume text."""
    response = _openai().chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": _EXTRACTION_SYSTEM},
            {"role": "user", "content": _EXTRACTION_USER.format(text=resume_text[:7000])},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content or "{}"
    data = json.loads(content)

    # Defensive post-processing: guarantee all list fields are list[str]
    for field in ("skills", "education", "experience", "projects", "certifications"):
        raw = data.get(field)
        if raw is None:
            data[field] = []
        elif isinstance(raw, list):
            data[field] = _flatten_list(raw)
        elif isinstance(raw, str):
            # LLM returned a single string instead of a list
            data[field] = [raw] if raw.strip() else []
        else:
            data[field] = []

    # Guarantee string scalar fields
    for field in ("name", "email", "industry", "location"):
        if not isinstance(data.get(field), str):
            data[field] = str(data.get(field, "") or "")

    # Guarantee years_of_experience is a non-negative integer — never None.
    # The LLM is instructed to always return an integer; this handles any
    # edge case where it returns null/null-like despite the instruction.
    raw_yoe = data.get("years_of_experience")
    if raw_yoe is None or str(raw_yoe).strip().lower() in ("null", "none", "unknown", ""):
        data["years_of_experience"] = 0
    else:
        try:
            data["years_of_experience"] = max(0, int(float(str(raw_yoe))))
        except (ValueError, TypeError):
            data["years_of_experience"] = 0

    return data


def _build_candidate(fields: dict, resume_text: str) -> Candidate:
    """Construct a Candidate from extracted LLM fields. Single source of truth."""
    return Candidate(
        candidate_id=str(uuid.uuid4()),
        name=fields.get("name", "").strip(),
        email=fields.get("email", "").strip().lower(),
        skills=fields.get("skills", []),
        education=fields.get("education", []),
        experience=fields.get("experience", []),
        projects=fields.get("projects", []),
        certifications=fields.get("certifications", []),
        industry=fields.get("industry", "").strip(),
        location=fields.get("location", "").strip(),
        years_of_experience=fields.get("years_of_experience"),  # always int >= 0
        resume_text=resume_text,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_resume_from_text(resume_text: str, source_name: str = "") -> Candidate:
    """Parse raw resume text (any format) directly — no file required."""
    cleaned = preprocess_resume_text(resume_text)
    fields = parse_resume_with_llm(cleaned)
    candidate = _build_candidate(fields, cleaned)
    logger.info("Parsed text resume → candidate %s (%s)", candidate.candidate_id[:8], candidate.name or "unnamed")
    return candidate


def parse_resume_file(path: Path) -> Candidate:
    """
    Parse a single resume file into a Candidate.
    Supports: PDF, TXT, MD, HTML, DOCX, JSON.
    """
    logger.info("Parsing file: %s", path.name)
    raw_text = extract_text_from_file(path)
    cleaned = preprocess_resume_text(raw_text)
    fields = parse_resume_with_llm(cleaned)
    candidate = _build_candidate(fields, cleaned)
    logger.info("Parsed %s → candidate %s (%s)", path.name, candidate.candidate_id[:8], candidate.name or "unnamed")
    return candidate


def parse_resumes_from_directory(directory: Path) -> tuple[list[Candidate], list[str]]:
    """
    Parse all resume files found recursively under `directory`.
    Processes PDF, TXT, MD, HTML, DOCX, JSON files.

    Returns (candidates, failed_filenames).
    """
    extensions = {".pdf", ".txt", ".md", ".html", ".htm", ".docx", ".json"}
    files = [f for f in directory.rglob("*") if f.suffix.lower() in extensions]
    logger.info("Found %d resume files in %s", len(files), directory)

    candidates: list[Candidate] = []
    failed: list[str] = []
    for f in files:
        try:
            c = parse_resume_file(f)
            candidates.append(c)
        except Exception as e:
            logger.error("Failed to parse %s: %s", f.name, e)
            failed.append(f.name)

    if failed:
        logger.warning("%d file(s) failed to parse: %s", len(failed), ", ".join(failed))
    return candidates, failed


def _read_csv_resilient(csv_path: Path):
    """
    Open a CSV into a DataFrame, tolerating:
      - gzip compression (magic bytes 1f 8b)
      - latin-1 / cp1252 / utf-8-sig encodings
      - UTF-8 with a BOM
    Returns a pandas DataFrame.
    """
    import gzip
    import pandas as pd

    # Detect gzip magic bytes
    with open(csv_path, "rb") as fh:
        magic = fh.read(2)
    is_gzip = magic == b"\x1f\x8b"
    compression = "gzip" if is_gzip else None

    # Try encodings in preference order
    for encoding in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
        try:
            df = pd.read_csv(
                csv_path,
                dtype=str,
                encoding=encoding,
                compression=compression,
            ).fillna("")
            logger.info(
                "CSV loaded with encoding=%s compression=%s: %d rows",
                encoding, compression or "none", len(df),
            )
            return df
        except (UnicodeDecodeError, Exception):
            continue

    raise ValueError(
        f"Could not read {csv_path.name} — tried utf-8, latin-1, cp1252 "
        f"(gzip={'yes' if is_gzip else 'no'}). Check the file is a valid CSV."
    )


def parse_resumes_from_csv(csv_path: Path) -> list[Candidate]:
    """
    Bulk-ingest resumes from a CSV file.
    Flexible column detection: tries 'resume_text', 'Resume', 'text', 'content'.
    Falls back to concatenating all string columns if none match.
    Handles gzip-compressed CSVs and non-UTF-8 encodings automatically.
    """
    import pandas as pd

    df = _read_csv_resilient(csv_path)
    logger.info("CSV columns: %s", list(df.columns))

    # Detect the resume text column (case-insensitive)
    text_col: Optional[str] = None
    for candidate_col in ("resume_text", "Resume", "resume", "text", "content", "cv", "cv_text"):
        matches = [c for c in df.columns if c.lower() == candidate_col.lower()]
        if matches:
            text_col = matches[0]
            break

    # Fallback: concatenate all columns that look like long text
    if text_col is None:
        logger.warning("No known resume text column found in CSV — concatenating all string columns")

    candidates: list[Candidate] = []
    for idx, row in df.iterrows():
        if text_col:
            resume_text = str(row[text_col])
        else:
            resume_text = " ".join(str(v) for v in row.values if isinstance(v, str) and len(str(v)) > 30)

        if not resume_text.strip():
            continue

        try:
            cleaned = preprocess_resume_text(resume_text)
            fields = parse_resume_with_llm(cleaned)

            # Prefer explicit CSV columns over LLM inference for name/email/industry/location
            for field, col_names in {
                "name": ["name", "full_name", "candidate_name"],
                "email": ["email", "email_address"],
                "industry": ["industry", "sector"],
                "location": ["location", "city", "state", "country"],
            }.items():
                if not fields.get(field):
                    for col in col_names:
                        matches = [c for c in df.columns if c.lower() == col]
                        if matches and str(row[matches[0]]).strip():
                            fields[field] = str(row[matches[0]]).strip()
                            break

            candidates.append(_build_candidate(fields, cleaned))
        except Exception as e:
            logger.error("Failed to parse CSV row %d: %s", idx, e)

    logger.info("CSV ingest complete: %d candidates", len(candidates))
    return candidates
