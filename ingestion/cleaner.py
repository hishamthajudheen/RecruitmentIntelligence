"""
Data Cleaning — normalizes raw resume text for embedding and retrieval quality.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

from utils import get_logger

logger = get_logger(__name__)

# Common noise patterns in parsed PDF text
_NOISE_PATTERNS = [
    r"\s{3,}",           # Excess whitespace
    r"[^\x00-\x7F]+",   # Non-ASCII characters (optional — see normalize_unicode first)
    r"(?m)^\s*\n",       # Blank lines
    r"\uf0b7|\uf0a7|\uf0d8",  # Bullet point artifacts
]

# Known skill aliases for standardization
_SKILL_ALIASES: dict[str, str] = {
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python3": "Python",
    "ml": "Machine Learning",
    "ai": "Artificial Intelligence",
    "dl": "Deep Learning",
    "nlp": "Natural Language Processing",
    "react.js": "React",
    "reactjs": "React",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "mongo": "MongoDB",
    "mongodb": "MongoDB",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
}


def normalize_unicode(text: str) -> str:
    """Convert unicode characters to closest ASCII equivalent."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def remove_noise(text: str) -> str:
    """Remove common OCR / PDF extraction noise."""
    text = re.sub(r"[ \t]{2,}", " ", text)           # Multiple spaces/tabs → single space
    text = re.sub(r"\n{3,}", "\n\n", text)            # More than 2 blank lines → 2
    text = re.sub(r"[^\w\s@.,()\-/]", " ", text)     # Remove non-standard punctuation
    return text.strip()


def normalize_text(text: str) -> str:
    """Full normalization pipeline."""
    text = normalize_unicode(text)
    text = remove_noise(text)
    return text


def standardize_skills(skills: list[str]) -> list[str]:
    """Standardize skill names using a curated alias map."""
    result: list[str] = []
    seen: set[str] = set()
    for skill in skills:
        normalized = _SKILL_ALIASES.get(skill.lower().strip(), skill.strip())
        key = normalized.lower()
        if key not in seen:
            seen.add(key)
            result.append(normalized)
    return result


def remove_duplicate_candidates(candidates: list) -> tuple[list, int]:
    """
    Deduplicate candidates by email; keep first occurrence.
    Empty/missing emails are never used as a dedup key — each such
    candidate gets a unique candidate_id key instead.

    Returns (unique_candidates, num_dropped).
    """
    seen_keys: set[str] = set()
    unique: list = []
    for c in candidates:
        email = c.email.lower().strip() if c.email else ""
        # Only use email as dedup key when it is actually present
        key = email if email else f"__id__{c.candidate_id}"
        if key not in seen_keys:
            seen_keys.add(key)
            unique.append(c)
    dropped = len(candidates) - len(unique)
    return unique, dropped


def clean_candidate(candidate) -> object:
    """Apply all cleaning operations to a Candidate object."""
    candidate.resume_text = normalize_text(candidate.resume_text)
    candidate.skills = standardize_skills(candidate.skills)
    candidate.name = candidate.name.strip()
    candidate.email = candidate.email.strip().lower()
    return candidate


def clean_candidates(candidates: list) -> tuple[list, int]:
    """
    Clean a list of Candidate objects and remove true duplicates.
    Returns (cleaned_candidates, num_duplicates_dropped).
    """
    cleaned = [clean_candidate(c) for c in candidates]
    return remove_duplicate_candidates(cleaned)
