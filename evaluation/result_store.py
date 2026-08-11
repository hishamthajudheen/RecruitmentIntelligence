"""
Evaluation Result Store — persists and loads DeepEval run results as JSON.

Results are stored under ``data/eval_results/`` so they survive application
restarts and can be browsed from the Evaluation Dashboard page.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from utils import get_logger

logger = get_logger(__name__)

_RESULTS_DIR = Path("data/eval_results")


def _ensure_dir() -> Path:
    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return _RESULTS_DIR


def save_eval_result(result: dict[str, Any]) -> Path:
    """
    Persist an evaluation result dict to a timestamped JSON file.

    A ``run_id`` and ``timestamp`` are injected automatically if absent.
    Returns the path of the written file.
    """
    _ensure_dir()
    now = datetime.now(timezone.utc)
    result.setdefault("run_id", now.strftime("%Y%m%dT%H%M%SZ"))
    result.setdefault("timestamp", now.isoformat())

    filename = _RESULTS_DIR / f"eval_{result['run_id']}.json"
    filename.write_text(json.dumps(result, indent=2, default=str))
    logger.info("Evaluation result saved → %s", filename)
    return filename


def load_all_results() -> list[dict[str, Any]]:
    """
    Load all stored evaluation results, sorted newest-first.

    Returns an empty list if the directory does not exist or contains no files.
    """
    directory = _RESULTS_DIR
    if not directory.exists():
        return []

    results: list[dict[str, Any]] = []
    for filepath in sorted(directory.glob("eval_*.json"), reverse=True):
        try:
            data = json.loads(filepath.read_text())
            results.append(data)
        except Exception as exc:
            logger.warning("Could not load eval result %s: %s", filepath.name, exc)

    return results


def load_latest_result() -> dict[str, Any] | None:
    """Return the most recently written evaluation result, or None."""
    all_results = load_all_results()
    return all_results[0] if all_results else None


def delete_result(run_id: str) -> bool:
    """
    Delete a single result file by run_id.

    Returns True if the file was found and deleted, False otherwise.
    """
    filepath = _RESULTS_DIR / f"eval_{run_id}.json"
    if filepath.exists():
        filepath.unlink()
        logger.info("Deleted eval result: %s", filepath.name)
        return True
    return False
