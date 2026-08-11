"""
Persistent candidate storage for warm-starting the pipeline across application restarts.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from models import Candidate
from utils import get_logger

logger = get_logger(__name__)

_STORE_PATH = Path("./data/candidates.db")


def _connect() -> sqlite3.Connection:
    _STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(_STORE_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS candidates (
            candidate_id TEXT PRIMARY KEY,
            payload_json TEXT NOT NULL
        )
        """
    )
    return conn


def load_candidates() -> list[Candidate]:
    """Load persisted candidates from SQLite."""
    if not _STORE_PATH.exists():
        return []

    with _connect() as conn:
        rows = conn.execute(
            "SELECT payload_json FROM candidates ORDER BY rowid"
        ).fetchall()

    candidates: list[Candidate] = []
    for (payload_json,) in rows:
        try:
            candidates.append(Candidate.model_validate(json.loads(payload_json)))
        except Exception as exc:
            logger.warning("Skipping invalid persisted candidate: %s", exc)
    logger.info("Loaded %d persisted candidates from %s", len(candidates), _STORE_PATH)
    return candidates


def save_candidates(candidates: list[Candidate]) -> None:
    """Persist the full candidate set to SQLite."""
    payloads = [
        (candidate.candidate_id, json.dumps(candidate.model_dump(), ensure_ascii=False))
        for candidate in candidates
    ]

    with _connect() as conn:
        conn.execute("DELETE FROM candidates")
        conn.executemany(
            "INSERT INTO candidates (candidate_id, payload_json) VALUES (?, ?)",
            payloads,
        )
        conn.commit()

    logger.info("Persisted %d candidates to %s", len(candidates), _STORE_PATH)


def get_store_path() -> Path:
    """Return the SQLite database path for external inspection."""
    return _STORE_PATH
